//! HyperRWKV — Automatic Second RWKV-7 Download, Deep-Calc `BT7M0007` Reformatting & Vault Init.
//!
//! Downloads a fresh copy of `rwkv7-g1l-2.9b-Q4_K_M.gguf` from HuggingFace via `curl.exe`,
//! reformats it into Deep Calc's exact `BT7M0007` (`rwkv7_3b_bt7.bin` + `rwkv7_3b_ck_pred1b.bin`),
//! cleans up temporary download/intermediate files, and initializes an isolated vault under
//! `%LOCALAPPDATA%\HyperWinRWKV\` without touching Deep Calc's own files.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use stackc::ecstatica_core::ParallelPool;
use stackc_lm::deep_latent_think::{lt_bridge_path, lt_load_or_init_bridge, lt_save_bridge};
use stackc_lm::deep_lm4_256m::{load_or_seed_lm4, save_lm4_checkpoint};
use stackc_lm::deep_rwkv7_bt2r_runner::build_rwkv7_bt7m_from_gguf_path;
use stackc_lm::deep_rwkv7_stage2_opt::build_rwkv7_stage2_artifacts;
use stackc_lm::deep_rwkv7_train::{rwkv_tr_load_or_init_lora, rwkv_tr_lora_path, rwkv_tr_save_lora};

use crate::hyper_rwkv_memory::{
    load_chat_memory, rwkv_chats_dir, rwkv_memory_path, rwkv_vault_dir, save_chat_memory,
};
use crate::hyper_rwkv_profile::ensure_user_flow_profile_initialized;

pub const RWKV7_G1L_GGUF_URL: &str =
    "https://huggingface.co/shoumenchougou/RWKV7-G1l-2.9B-GGUF/resolve/main/rwkv7-g1l-2.9b-Q4_K_M.gguf";
pub const RWKV7_G1L_EXPECTED_BYTES: u64 = 1_919_047_616;
const MIN_BT7_BYTES: u64 = 900 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
pub struct ProvisionOptions {
    pub from_gguf: Option<PathBuf>,
    pub copy_bt7_from: Option<PathBuf>,
    pub force_rebuild: bool,
}

#[derive(Clone, Debug)]
pub struct ProvisionReport {
    pub bt7_path: PathBuf,
    pub bt7_mb: f64,
    pub downloaded: bool,
    pub formatted_from_gguf: bool,
    pub elapsed_s: f64,
    pub summary: String,
}

pub fn rwkv_bt7_path(root: &Path) -> PathBuf {
    root.join("target").join("deep_lm_models").join("rwkv7_3b_bt7.bin")
}

pub fn rwkv_bt6_path(root: &Path) -> PathBuf {
    root.join("target").join("deep_lm_models").join("rwkv7_3b_bt6.bin")
}

fn has_magic(path: &Path, magic: &[u8; 8]) -> bool {
    let Ok(mut f) = File::open(path) else { return false; };
    let mut buf = [0u8; 8];
    f.read_exact(&mut buf).is_ok() && &buf == magic
}

/// Returns `true` when an isolated, intact `BT7M0007` (or `BT7M0006`) checkpoint is ready.
pub fn rwkv_model_ready(root: &Path) -> bool {
    let p7 = rwkv_bt7_path(root);
    if let Ok(m) = fs::metadata(&p7) {
        if m.is_file() && m.len() >= MIN_BT7_BYTES && has_magic(&p7, b"BT7M0007") {
            return true;
        }
    }
    let p6 = rwkv_bt6_path(root);
    if let Ok(m) = fs::metadata(&p6) {
        if m.is_file() && m.len() >= MIN_BT7_BYTES && has_magic(&p6, b"BT7M0006") {
            return true;
        }
    }
    false
}

/// Ensures isolated directories, LM4 cluster, SharedLatentBridge, LoRA, and 2 GiB Extended Memory
/// exist without overwriting any already-learned weights or chats.
pub fn init_isolated_rwkv_vault(root: &Path) -> Result<(), String> {
    fs::create_dir_all(rwkv_chats_dir(root)).map_err(|e| format!("mkdir chats: {}", e))?;
    fs::create_dir_all(root.join("target").join("deep_lm_models"))
        .map_err(|e| format!("mkdir models: {}", e))?;
    fs::create_dir_all(rwkv_vault_dir(root)).map_err(|e| format!("mkdir vault: {}", e))?;

    let lm4_ckpt = rwkv_vault_dir(root).join("lm4_cluster_ckpt.bin");
    if !lm4_ckpt.is_file() {
        let lm4 = load_or_seed_lm4(root);
        let _ = save_lm4_checkpoint(root, &lm4, "hyper_rwkv_init");
    }
    if !lt_bridge_path(root).is_file() {
        let br = lt_load_or_init_bridge(root);
        lt_save_bridge(root, &br)?;
    }
    if !rwkv_tr_lora_path(root).is_file() {
        let lora = rwkv_tr_load_or_init_lora(root);
        rwkv_tr_save_lora(root, &lora)?;
    }
    if !rwkv_memory_path(root).is_file() {
        let mut mem = load_chat_memory(root);
        save_chat_memory(root, &mut mem)?;
    }
    let _ = ensure_user_flow_profile_initialized(root)?;
    Ok(())
}

use crate::hyper_rwkv_common::{configure_hidden_command, find_curl_exe};

fn download_gguf_with_progress(
    url: &str,
    dst: &Path,
    expected_bytes: u64,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<(), String> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir tmp: {}", e))?;
    }
    let curl = find_curl_exe();
    on_progress(0.02, "Downloading RWKV-7 2.9B GGUF from HuggingFace...");
    let mut cmd = Command::new(&curl);
    configure_hidden_command(&mut cmd, false);
    let mut child = cmd
        .args(["-L", "-f", "--retry", "3", "-C", "-", "-s", "-S", "-o"])
        .arg(dst)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl spawn failed: {}", e))?;

    loop {
        if let Ok(Some(st)) = child.try_wait() {
            if st.success() {
                break;
            }
            let mut err_s = String::new();
            if let Some(mut se) = child.stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            return Err(format!("GGUF download failed ({}): {}", st, err_s.trim()));
        }
        let cur = fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
        let frac = (cur as f64 / expected_bytes.max(1) as f64).clamp(0.0, 1.0) as f32;
        on_progress(
            0.02 + 0.53 * frac,
            &format!(
                "Downloading RWKV-7 2.9B GGUF... {:.0} / {:.0} MB ({:.0}%)",
                cur as f64 / 1_048_576.0,
                expected_bytes as f64 / 1_048_576.0,
                frac * 100.0
            ),
        );
        thread::sleep(Duration::from_millis(400));
    }

    let got = fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
    if got < 500 * 1024 * 1024 {
        return Err(format!("Downloaded GGUF looks incomplete ({} bytes)", got));
    }
    let mut f = File::open(dst).map_err(|e| format!("open downloaded gguf: {}", e))?;
    let mut m4 = [0u8; 4];
    f.read_exact(&mut m4).map_err(|e| format!("read gguf magic: {}", e))?;
    if &m4 != b"GGUF" {
        return Err("Downloaded file does not have a valid GGUF header".to_string());
    }
    Ok(())
}

/// Downloads/copies a second RWKV-7 3B model, reformats it to Deep Calc's exact `BT7M0007`
/// format, cleans temp artifacts, and seeds the isolated vault.
pub fn provision_second_rwkv(
    root: &Path,
    opts: &ProvisionOptions,
    on_progress: &mut dyn FnMut(f32, &str),
) -> Result<ProvisionReport, String> {
    let t0 = Instant::now();
    init_isolated_rwkv_vault(root)?;

    if rwkv_model_ready(root) && !opts.force_rebuild {
        let bp = if rwkv_bt7_path(root).is_file() { rwkv_bt7_path(root) } else { rwkv_bt6_path(root) };
        let mb = fs::metadata(&bp).map(|m| m.len()).unwrap_or(0) as f64 / 1_048_576.0;
        on_progress(1.0, &format!("RWKV-7 BT7 ready ({:.0} MB).", mb));
        return Ok(ProvisionReport {
            bt7_path: bp,
            bt7_mb: mb,
            downloaded: false,
            formatted_from_gguf: false,
            elapsed_s: t0.elapsed().as_secs_f64(),
            summary: format!("ALREADY_READY | {:.1} MB | isolated vault initialized", mb),
        });
    }

    let bt7_dst = rwkv_bt7_path(root);
    let mut downloaded = false;
    let mut formatted_from_gguf = false;

    if let Some(ref src_bt7) = opts.copy_bt7_from {
        if !has_magic(src_bt7, b"BT7M0007") {
            return Err(format!("Source file is not a valid BT7M0007 checkpoint: {}", src_bt7.display()));
        }
        on_progress(0.25, "Copying pre-formatted BT7M0007 checkpoint...");
        if let Some(p) = bt7_dst.parent() {
            fs::create_dir_all(p).map_err(|e| format!("mkdir models: {}", e))?;
        }
        fs::copy(src_bt7, &bt7_dst).map_err(|e| format!("copy bt7: {}", e))?;
    } else {
        let tmp_dir = root.join("tmp");
        let tmp_gguf = tmp_dir.join("rwkv7-g1l-2.9b-Q4_K_M.gguf");
        let gguf_path = if let Some(ref local) = opts.from_gguf {
            if !local.is_file() {
                return Err(format!("Local GGUF not found: {}", local.display()));
            }
            on_progress(0.55, "Using local RWKV-7 GGUF source...");
            local.clone()
        } else {
            download_gguf_with_progress(RWKV7_G1L_GGUF_URL, &tmp_gguf, RWKV7_G1L_EXPECTED_BYTES, on_progress)?;
            downloaded = true;
            tmp_gguf.clone()
        };

        let pool = ParallelPool::new(None);
        on_progress(0.58, "Reformatting GGUF -> Deep Calc BT7M0006 (WHT-64 + G64-I4/I3)...");
        let _r6 = build_rwkv7_bt7m_from_gguf_path(&gguf_path, root, &pool)?;
        on_progress(0.84, "Upgrading BT7M0006 -> BT7M0007 (AWQ G64-I3 + c_k 1-bit pre-gate)...");
        let _r7 = build_rwkv7_stage2_artifacts(root, &pool)?;
        formatted_from_gguf = true;

        if downloaded {
            on_progress(0.95, "Cleaning up temporary GGUF download...");
            let _ = fs::remove_file(&tmp_gguf);
            let _ = fs::remove_dir(&tmp_dir);
        }
        // Remove intermediate BT6 once BT7 is confirmed valid.
        if has_magic(&bt7_dst, b"BT7M0007") {
            let _ = fs::remove_file(rwkv_bt6_path(root));
        }
    }

    if !rwkv_model_ready(root) {
        return Err("Provisioning completed but BT7M0007 checkpoint failed validation".to_string());
    }
    init_isolated_rwkv_vault(root)?;
    let bt7_mb = fs::metadata(&bt7_dst).map(|m| m.len()).unwrap_or(0) as f64 / 1_048_576.0;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let summary = format!(
        "READY | BT7M0007 {:.1} MB | downloaded={} | reformatted={} | {:.1}s",
        bt7_mb, downloaded, formatted_from_gguf, elapsed_s
    );
    on_progress(1.0, &summary);
    Ok(ProvisionReport {
        bt7_path: bt7_dst,
        bt7_mb,
        downloaded,
        formatted_from_gguf,
        elapsed_s,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vault_init_and_ready_check_reject_invalid_magic() {
        let dir = std::env::temp_dir().join(format!("hrwkv_setup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        assert!(!rwkv_model_ready(&dir));
        init_isolated_rwkv_vault(&dir).expect("init vault");
        assert!(rwkv_chats_dir(&dir).is_dir());
        assert!(lt_bridge_path(&dir).is_file());
        assert!(rwkv_tr_lora_path(&dir).is_file());
        assert!(rwkv_memory_path(&dir).is_file());
        assert!(crate::hyper_rwkv_profile::user_flow_profile_path(&dir).is_file());
        assert!(!rwkv_model_ready(&dir));

        let fake = rwkv_bt7_path(&dir);
        fs::write(&fake, b"BADMAGIC12345678").expect("write fake");
        assert!(!rwkv_model_ready(&dir));
        let _ = fs::remove_dir_all(&dir);
    }
}
