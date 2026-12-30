//! HyperUnreal v1.0.0 — Stage 4: Data Efficiency & Final Packaged Output Size Optimizer.
//!
//! Reuses `stackC`'s `BalTrit64` + Shannon entropy scanner (`ptz_parallel_rans`) and `PTZ2`
//! high-ratio archival compressor (`ptz_archive`) with IoStore + Oodle Kraken INI optimization.
//! Zero external crates, zero `.unwrap()`/`.expect()` outside `#[cfg(test)]`, `fan_out = 3`:
//! `crate::ecstatica_core`, `crate::ptz_archive`, `crate::ptz_parallel_rans`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ecstatica_core::ParallelPool;
use crate::hyper_unreal_compat::{merge_ini_section_managed, write_text_checked};
use crate::ptz_archive::{ptz_compress_inputs, ptz_verify_archive, PtzLevel};
use crate::ptz_parallel_rans::{scan_file_entropy_class, EntropyClass};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Clone, Debug, Default)]
pub struct BloatItem {
    pub rel_path: String,
    pub bytes: u64,
    pub class_label: String,
    pub est_savings_pct: f32,
    pub tip: String,
}

#[derive(Clone, Debug, Default)]
pub struct UePackageAuditReport {
    pub root: String,
    pub total_files: usize,
    pub total_bytes: u64,
    pub pak_ucas_bytes: u64,
    pub uasset_bytes: u64,
    pub pdb_bytes: u64,
    pub audio_wav_bytes: u64,
    pub texture_src_bytes: u64,
    pub bin_bytes: u64,
    pub compressible_lzx_bytes: u64,
    pub hot_xpress8k_bytes: u64,
    pub skip_compressed_bytes: u64,
    pub est_recoverable_bytes: u64,
    pub top_items: Vec<BloatItem>,
}

fn mb(b: u64) -> f64 {
    (b as f64) / (1024.0 * 1024.0)
}

pub fn audit_ue_package_dir(root: &Path) -> Result<UePackageAuditReport, String> {
    if !root.is_dir() {
        return Err(format!("Directory not found: {}", root.display()));
    }
    let mut rep = UePackageAuditReport {
        root: root.to_string_lossy().to_string(),
        ..Default::default()
    };
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                let nm = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if nm == ".git" || nm == "node_modules" {
                    continue;
                }
                stack.push(p);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(meta) = ent.metadata() else {
                continue;
            };
            let sz = meta.len();
            rep.total_files += 1;
            rep.total_bytes += sz;
            let ext = p
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            match ext.as_str() {
                "pak" | "ucas" | "utoc" => rep.pak_ucas_bytes += sz,
                "uasset" | "umap" | "uexp" => rep.uasset_bytes += sz,
                "pdb" | "dbg" => rep.pdb_bytes += sz,
                "wav" | "aiff" | "pcm" => rep.audio_wav_bytes += sz,
                "png" | "tga" | "bmp" | "exr" | "hdr" => rep.texture_src_bytes += sz,
                "exe" | "dll" => rep.bin_bytes += sz,
                _ => {}
            }

            let mut tip = String::new();
            let mut class_label = "small".to_string();
            let mut est_pct = 0.0f32;
            if sz >= 4096 {
                if let Some(sc) = scan_file_entropy_class(&p) {
                    est_pct = sc.est_savings_pct;
                    let saved = ((sz as f64) * (est_pct as f64) / 100.0) as u64;
                    match sc.class {
                        EntropyClass::CompressibleLzx => {
                            rep.compressible_lzx_bytes += sz;
                            rep.est_recoverable_bytes += saved;
                            class_label = "LZX-high".to_string();
                        }
                        EntropyClass::HotAssetXpress8k => {
                            rep.hot_xpress8k_bytes += sz;
                            rep.est_recoverable_bytes += saved;
                            class_label = "XPRESS8K".to_string();
                        }
                        EntropyClass::SkipAlreadyCompressed => {
                            rep.skip_compressed_bytes += sz;
                            class_label = "already-packed".to_string();
                        }
                    }
                }
            }
            if ext == "pdb" {
                tip = "Strip .pdb from Shipping distribution (keep privately for crash symbolication)".to_string();
            } else if ext == "wav" {
                tip = "Re-encode/stream as Opus/Vorbis/ADPCM via UE5 Sound Compression".to_string();
            } else if matches!(ext.as_str(), "png" | "tga" | "bmp" | "exr") {
                tip = "Cook to BC7/BC6H + cap MaxTextureSize + enable r.VirtualTextures=1".to_string();
            } else if class_label == "LZX-high" && sz >= 65_536 {
                tip = "High savings with Oodle Kraken / WOF LZX / PTZ2".to_string();
            }
            let rel = p
                .strip_prefix(root)
                .map(|r| r.to_string_lossy().to_string())
                .unwrap_or_else(|_| p.to_string_lossy().to_string());
            if !tip.is_empty() || sz >= 65_536 {
                rep.top_items.push(BloatItem {
                    rel_path: rel,
                    bytes: sz,
                    class_label,
                    est_savings_pct: est_pct,
                    tip,
                });
            }
        }
    }
    rep.top_items.sort_by_key(|t| std::cmp::Reverse(t.bytes));
    rep.top_items.truncate(12);
    Ok(rep)
}

pub fn format_pkg_audit(r: &UePackageAuditReport) -> String {
    let mut s = String::with_capacity(768);
    let _ = writeln!(s, "=== HyperUnreal Packaged/Project Size & Entropy Audit ===");
    let _ = writeln!(
        s,
        "Root             : {} ({} files, {:.2} MiB)",
        r.root, r.total_files, mb(r.total_bytes)
    );
    let _ = writeln!(
        s,
        "Breakdown        : pak/ucas={:.2} MiB | uasset={:.2} MiB | pdb={:.2} MiB | wav={:.2} MiB | tex={:.2} MiB | bin={:.2} MiB",
        mb(r.pak_ucas_bytes),
        mb(r.uasset_bytes),
        mb(r.pdb_bytes),
        mb(r.audio_wav_bytes),
        mb(r.texture_src_bytes),
        mb(r.bin_bytes)
    );
    let _ = writeln!(
        s,
        "Entropy Classes  : LZX={:.2} MiB | XPRESS8K={:.2} MiB | packed={:.2} MiB | est_save={:.2} MiB",
        mb(r.compressible_lzx_bytes),
        mb(r.hot_xpress8k_bytes),
        mb(r.skip_compressed_bytes),
        mb(r.est_recoverable_bytes)
    );
    for it in &r.top_items {
        let suffix = if it.tip.is_empty() {
            String::new()
        } else {
            format!("-- {}", it.tip)
        };
        let _ = writeln!(
            s,
            "  {:.2} MiB [{} ~{:.0}%] {} {}",
            mb(it.bytes),
            it.class_label,
            it.est_savings_pct,
            it.rel_path,
            suffix
        );
    }
    s
}

/// Applies IoStore + Oodle Kraken + Shared Material Shader Code settings to project INIs.
pub fn apply_pkg_size_config(project_dir: &Path, gold_shipping: bool) -> Result<String, String> {
    let cfg_dir = project_dir.join("Config");
    fs::create_dir_all(&cfg_dir).map_err(|e| format!("create Config: {e}"))?;
    let game_ini = cfg_dir.join("DefaultGame.ini");
    let bak = PathBuf::from(format!("{}.pre_hyper_unreal.bak", game_ini.display()));
    if game_ini.is_file() && !bak.exists() {
        let _ = fs::copy(&game_ini, &bak);
    }
    let existing = if game_ini.is_file() {
        fs::read_to_string(&game_ini).unwrap_or_default()
    } else {
        String::new()
    };
    let dist_lvl = if gold_shipping { 8 } else { 6 }; // 6=Optimal2, 8=Optimal4
    let kvs = vec![
        "bUseIoStore=True".to_string(),
        "bCompressed=True".to_string(),
        "PakFileCompressionFormats=Oodle".to_string(),
        "PackageCompressionFormat=Oodle".to_string(),
        "PackageAdditionalCompressionOptions=-compressionblocksize=256KB".to_string(),
        format!("PackageCompressionLevel_Distribution={dist_lvl}"),
        "bShareMaterialShaderCode=True".to_string(),
        "bSharedMaterialNativeLibraries=True".to_string(),
        "bDeterministicShaderCodeOrder=True".to_string(),
        "bCookAll=False".to_string(),
        "bIncludeDebugFiles=False".to_string(),
    ];
    let out = merge_ini_section_managed(
        &existing,
        "[/Script/UnrealEd.ProjectPackagingSettings]",
        "pkg",
        &kvs,
    );

    write_text_checked(&game_ini, &out)?;
    Ok(game_ini.to_string_lossy().to_string())
}

#[derive(Clone, Debug, Default)]
pub struct CompactDevReport {
    pub scanned: usize,
    pub selected_lzx: usize,
    pub selected_xpress: usize,
    pub skipped_packed: usize,
    pub compacted: usize,
    pub applied: bool,
    pub est_savings_mb: f64,
}

pub fn compact_dev_workspace(root: &Path, apply: bool) -> Result<CompactDevReport, String> {
    if !root.is_dir() {
        return Err(format!("Directory not found: {}", root.display()));
    }
    let mut rep = CompactDevReport {
        applied: apply,
        ..Default::default()
    };
    let mut est_save = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let p = ent.path();
            if ft.is_dir() {
                let nm = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if nm == ".git" || nm == "node_modules" {
                    continue;
                }
                stack.push(p);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(meta) = ent.metadata() else {
                continue;
            };
            if meta.len() < 16_384 {
                continue;
            }
            rep.scanned += 1;
            let Some(sc) = scan_file_entropy_class(&p) else {
                continue;
            };
            match sc.class {
                EntropyClass::CompressibleLzx => {
                    rep.selected_lzx += 1;
                    est_save += ((meta.len() as f64) * (sc.est_savings_pct as f64) / 100.0) as u64;
                    if apply && run_compact_exe(&p, "lzx") {
                        rep.compacted += 1;
                    }
                }
                EntropyClass::HotAssetXpress8k => {
                    rep.selected_xpress += 1;
                    est_save += ((meta.len() as f64) * (sc.est_savings_pct as f64) / 100.0) as u64;
                    if apply && run_compact_exe(&p, "xpress8k") {
                        rep.compacted += 1;
                    }
                }
                EntropyClass::SkipAlreadyCompressed => rep.skipped_packed += 1,
            }
        }
    }
    rep.est_savings_mb = mb(est_save);
    Ok(rep)
}

fn run_compact_exe(path: &Path, algo: &str) -> bool {
    let mut cmd = Command::new("compact.exe");
    cmd.arg("/c")
        .arg(format!("/exe:{algo}"))
        .arg(path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

#[derive(Clone, Debug)]
pub struct PtzPackSummary {
    pub out_path: String,
    pub files: usize,
    pub raw_bytes: usize,
    pub archive_bytes: usize,
    pub ratio: f64,
    pub saved_pct: f64,
    pub verified_ok: bool,
}

pub fn pack_release_ptz(input_dir: &Path, out_ptz: &Path, max_ratio: bool) -> Result<PtzPackSummary, String> {
    if !input_dir.exists() {
        return Err(format!("Input not found: {}", input_dir.display()));
    }
    let level = if max_ratio { PtzLevel::Max } else { PtzLevel::Balanced };
    let pool = ParallelPool::new(None);
    let rep = ptz_compress_inputs(
        &[input_dir.to_path_buf()],
        out_ptz,
        level,
        "HyperUnreal UE5 Release Archive",
        &pool,
    )?;
    let ver = ptz_verify_archive(out_ptz, &pool)?;
    Ok(PtzPackSummary {
        out_path: out_ptz.to_string_lossy().to_string(),
        files: rep.file_count,
        raw_bytes: rep.total_raw_bytes,
        archive_bytes: rep.archive_bytes,
        ratio: rep.ratio,
        saved_pct: rep.saved_pct,
        verified_ok: ver.seal_ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkg_audit_optimize_compact_and_ptz_pack_work() {
        let base = std::env::temp_dir().join(format!("hu_pkg_ut_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).expect("mkdir");
        // Compressible synthetic asset + .pdb warning target
        let txt = "UNREAL_SHADER_CACHE_ENTRY_0123456789ABCDEF\n".repeat(1200);
        fs::write(base.join("shaders.ush"), &txt).expect("write ush");
        fs::write(base.join("Game.pdb"), vec![0x42u8; 32_768]).expect("write pdb");

        let aud = audit_ue_package_dir(&base).expect("audit");
        assert_eq!(aud.total_files, 2);
        assert_eq!(aud.pdb_bytes, 32_768);
        assert!(aud.est_recoverable_bytes > 0);

        let ini = apply_pkg_size_config(&base, true).expect("opt pkg");
        let ini_txt = fs::read_to_string(&ini).expect("read ini");
        assert!(ini_txt.contains("PackageAdditionalCompressionOptions=-compressionblocksize=256KB"));
        assert!(ini_txt.contains("PackageCompressionLevel_Distribution=8"));
        assert!(ini_txt.contains("PackageCompressionFormat=Oodle"));
        assert!(ini_txt.contains("bUseIoStore=True"));

        let cmp = compact_dev_workspace(&base, false).expect("dry-run compact");
        assert!(!cmp.applied);
        assert!(cmp.selected_lzx >= 1);

        let ptz = std::env::temp_dir().join(format!("hu_pkg_ut_{}.ptz", std::process::id()));
        let pk = pack_release_ptz(&base, &ptz, false).expect("pack ptz");
        assert!(pk.verified_ok);
        assert!(pk.archive_bytes < pk.raw_bytes);

        let _ = fs::remove_file(&ptz);
        let _ = fs::remove_dir_all(&base);
    }
}
