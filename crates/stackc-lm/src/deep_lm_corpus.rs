//! Curated 4 GiB Training Corpus Vault, 2 MB/s Unified Internet Seeker,
//! and Qwen->RWKV Curriculum Operator (`target/deep_lm_vault/`).
//!
//! Pure Rust `std` only (`fan_out = 5`, `cycles = 0`, zero unchecked unwrap):
//! - Hard storage cap of `4.0 GiB` (`LM_VAULT_MAX_BYTES`) across `corpus/` and `checkpoints/`.
//! - Unified WinHTTP web curation capped at `2 MB/s` (`2,000,000 B/s`, `LM_NET_MAX_BPS`).
//! - Qwen guides RWKV distillation into deduplicated SHA-256 training shards when online/GPU is up.
//! - Degrades seamlessly to 100% offline local codebase & solver curation with durable `.bak` resume.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use crate::deep_ai_router::{prepare_vram_for_route, select_ai_route, AiRouteTier};
use crate::deep_alpha_evolve_tools::{
    probe_desktop_ai, query_desktop_ai_opt, query_rwkv_assist_brief_hw,
};
use stackc::deep_io::{
    append_progress_log_entry, now_secs, read_text_lossy, read_text_with_backup, sanitize_field,
    write_durable_with_backup,
};
use crate::deep_lm_curriculum::{export_learning_materials_handbook, CURATED_LEARNING_PACKS};
use crate::deep_lm_fleet_opt::sample_rlvr_training_samples;
use crate::deep_net::{unified_fetch_oeis_snippet, unified_fetch_rich_knowledge};
use crate::deep_rag;
pub use crate::deep_rag::{normalize_volatile_corpus_text, retrieve_vault_rag_baltrit64, RagShardHit};
use stackc::ptz_codecs::{
    ptz_crans_decode, ptz_crans_encode, ptz_lz2_decode, ptz_lz2_encode, ptz_o1rans_decode,
    ptz_o1rans_encode,
};
use stackc::sae;

pub const LM_VAULT_REL: &str = "target/deep_lm_vault";
pub const LM_VAULT_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024; // 4.0 GiB
pub const LM_VAULT_RECURATE_HIGH_WATER: u64 = (LM_VAULT_MAX_BYTES * 92) / 100;
pub const LM_VAULT_MAX_SHARDS: usize = 32_768;
pub const LM_NET_MAX_BPS: u64 = crate::deep_net::UNIFIED_NET_MAX_BYTES_PER_SEC; // 2 MB/s = 2.00 MB/s

pub const DOMAINS: [&str; 4] = ["qwen_reason", "rwkv_reason", "sc_mgmt", "harness_evo"];

#[derive(Clone, Debug)]
pub struct CorpusShardMeta {
    pub sha16: String,
    pub simhash: u64,
    pub trit_sig: BalTrit64,
    pub domain: String,
    pub source: String,
    pub bytes: u64,
    pub quality_score: f64,
    pub created_ts: u64,
    pub last_used_step: u64,
    pub use_count: u64,
    pub anchor: bool,
    pub pack_off: u64,
    pub pack_clen: u32,
    pub pack_rlen: u32,
}

#[derive(Clone, Debug, Default)]
pub struct CorpusVaultState {
    pub version: usize,
    pub updated_ts: u64,
    pub total_bytes: u64,
    pub net_bytes_fetched: u64,
    pub curations_run: usize,
    pub evictions_total: usize,
    pub qwen_directives_run: usize,
    pub rwkv_samples_synth: usize,
    pub last_net_ok: bool,
    pub shard_cursor: usize,
    pub power_tmp_cleaned: usize,
    pub last_qwen_focus: String,
    pub used_backup: bool,
    pub shards: Vec<CorpusShardMeta>,
}

#[derive(Clone, Debug)]
pub struct TrainingSample {
    pub text: String,
    pub domain_id: usize,
    pub quality: f32,
    pub target_class: usize,
}

#[derive(Clone, Debug, Default)]
pub struct CurationReport {
    pub vault_bytes: u64,
    pub shard_count: usize,
    pub added_shards: usize,
    pub evicted_shards: usize,
    pub net_attempted: bool,
    pub net_online: bool,
    pub net_bytes_cycle: u64,
    pub qwen_guided: bool,
    pub rwkv_distilled: bool,
    pub tmp_cleaned: usize,
    pub qwen_focus: String,
    pub suggested_alpha: Option<f32>,
    pub suggested_sparsity: Option<f32>,
    pub compact_line: String,
}

pub fn vault_dir(ws: &Path) -> PathBuf {
    ws.join("target").join("deep_lm_vault")
}

pub fn corpus_dir(ws: &Path) -> PathBuf {
    vault_dir(ws).join("corpus")
}

pub fn vault_vpk_path(ws: &Path) -> PathBuf {
    corpus_dir(ws).join("vault_corpus.vpk")
}

fn encode_vpk_best(raw: &[u8]) -> (&'static [u8; 4], Vec<u8>) {
    let mut best_magic: &'static [u8; 4] = b"VRW1";
    let mut best_body: Vec<u8> = raw.to_vec();
    let thresh = raw.len().saturating_sub(1);

    let lz2 = ptz_lz2_encode(raw, 2);
    if lz2.len() < thresh && lz2.len() < best_body.len() {
        best_magic = b"VLZ1";
        best_body = lz2;
    }
    if let Some(o1r) = ptz_o1rans_encode(raw) {
        if o1r.len() < thresh && o1r.len() < best_body.len() {
            best_magic = b"VO1R";
            best_body = o1r;
        }
    }
    let cr = ptz_crans_encode(raw);
    if cr.len() < thresh && cr.len() < best_body.len() {
        best_magic = b"VCR1";
        best_body = cr;
    }
    (best_magic, best_body)
}

fn append_vpk_payload(ws: &Path, payload: &str) -> Result<(u64, u32, u32), String> {
    let corp = corpus_dir(ws);
    fs::create_dir_all(&corp).map_err(|e| format!("vpk_mkdir: {}", e))?;
    let raw = payload.as_bytes();
    let (magic, body) = encode_vpk_best(raw);
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(vault_vpk_path(ws))
        .map_err(|e| format!("vpk_open: {}", e))?;
    let off = f.metadata().map(|m| m.len()).map_err(|e| format!("vpk_meta: {}", e))?;
    f.write_all(magic).map_err(|e| format!("vpk_magic: {}", e))?;
    f.write_all(&body).map_err(|e| format!("vpk_body: {}", e))?;
    Ok((off, body.len() as u32, raw.len() as u32))
}

fn read_shard_text_any(ws: &Path, meta: &CorpusShardMeta) -> Option<String> {
    if meta.pack_clen > 0 {
        let mut f = File::open(vault_vpk_path(ws)).ok()?;
        f.seek(SeekFrom::Start(meta.pack_off)).ok()?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).ok()?;
        let clen = meta.pack_clen as usize;
        if clen > 4 * 1024 * 1024 {
            return None;
        }
        let mut data = vec![0u8; clen];
        f.read_exact(&mut data).ok()?;
        let max_out = (meta.pack_rlen as usize).saturating_add(64);
        let raw = if &magic == b"VLZ1" {
            ptz_lz2_decode(&data, max_out).ok()?
        } else if &magic == b"VO1R" {
            ptz_o1rans_decode(&data, max_out).ok()?
        } else if &magic == b"VCR1" {
            ptz_crans_decode(&data, max_out).ok()?
        } else if &magic == b"VRW1" {
            data
        } else {
            return None;
        };
        return Some(String::from_utf8_lossy(&raw).into_owned());
    }
    let path = corpus_dir(ws).join(format!("shard_{}.txt", meta.sha16));
    read_text_lossy(&path)
}

/// Atomically compacts all active shards (legacy `.txt` + existing `.vpk`) into one best-of-3
/// (`PTZ-LZ2` / `O1RANS` / `CRANS`) packed `corpus/vault_corpus.vpk` archive and removes redundant
/// or orphaned `shard_*.txt` files.
pub fn compact_vault_corpus_to_vpk(ws: &Path) -> Result<(usize, u64, u64), String> {
    let mut st = load_vault_state(ws);
    let corp = corpus_dir(ws);
    fs::create_dir_all(&corp).map_err(|e| format!("vpk_compact_mkdir: {}", e))?;
    let vpk = vault_vpk_path(ws);
    let tmp = corp.join("vault_corpus.vpk.tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp)
        .map_err(|e| format!("vpk_tmp_open: {}", e))?;
    let mut cur_off = 0u64;
    let mut raw_tot = 0u64;
    let mut comp_tot = 0u64;
    let mut packed_cnt = 0usize;
    let mut migrated_ids: Vec<String> = Vec::new();
    for sh in &mut st.shards {
        let Some(txt) = read_shard_text_any(ws, sh) else {
            continue;
        };
        let raw = txt.as_bytes();
        let (magic, body) = encode_vpk_best(raw);
        out.write_all(magic).map_err(|e| format!("vpk_tmp_magic: {}", e))?;
        out.write_all(&body).map_err(|e| format!("vpk_tmp_body: {}", e))?;
        let was_txt = sh.pack_clen == 0;
        sh.pack_off = cur_off;
        sh.pack_clen = body.len() as u32;
        sh.pack_rlen = raw.len() as u32;
        sh.bytes = 4u64 + body.len() as u64;
        cur_off += 4u64 + body.len() as u64;
        raw_tot += raw.len() as u64;
        comp_tot += 4u64 + body.len() as u64;
        packed_cnt += 1;
        if was_txt {
            migrated_ids.push(sh.sha16.clone());
        }
    }
    out.flush().map_err(|e| format!("vpk_flush: {}", e))?;
    drop(out);
    if packed_cnt == 0 {
        let _ = fs::remove_file(&tmp);
        return Ok((0, 0, 0));
    }
    if vpk.is_file() {
        let bak = corp.join("vault_corpus.vpk.bak");
        let _ = fs::remove_file(&bak);
        if fs::rename(&vpk, &bak).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err("vpk_backup_rename failed".into());
        }
        if let Err(e) = fs::rename(&tmp, &vpk) {
            let _ = fs::rename(&bak, &vpk);
            return Err(format!("vpk_rename: {}", e));
        }
        let _ = fs::remove_file(&bak);
    } else {
        fs::rename(&tmp, &vpk).map_err(|e| format!("vpk_rename: {}", e))?;
    }
    save_vault_state(ws, &mut st)?;
    for id in migrated_ids {
        let _ = fs::remove_file(corp.join(format!("shard_{}.txt", id)));
    }
    // Remove any orphaned loose shard_*.txt not referenced as active loose shard (pack_clen == 0).
    let active_loose: HashSet<String> = st
        .shards
        .iter()
        .filter(|s| s.pack_clen == 0)
        .map(|s| format!("shard_{}.txt", s.sha16))
        .collect();
    if let Ok(rd) = fs::read_dir(&corp) {
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.starts_with("shard_") && name.ends_with(".txt") && !active_loose.contains(name) {
                    if let Err(e) = fs::remove_file(&p) {
                        eprintln!("vpk_orphan_rm: {}: {}", name, e);
                    }
                }
            }
        }
    }
    Ok((packed_cnt, raw_tot, comp_tot))
}

pub fn checkpoints_dir(ws: &Path) -> PathBuf {
    vault_dir(ws).join("checkpoints")
}

pub fn manifest_path(ws: &Path) -> PathBuf {
    vault_dir(ws).join("manifest.txt")
}

pub fn domain_index(domain: &str) -> usize {
    match domain {
        "qwen_reason" => 0,
        "rwkv_reason" => 1,
        "sc_mgmt" => 2,
        "harness_evo" => 3,
        _ => 0,
    }
}

/// Cleans orphan `.tmp.` staging files left behind by unexpected power loss across vault dirs.
pub fn cleanup_vault_tmp_files(ws: &Path) -> usize {
    let mut removed = 0usize;
    for dir in [vault_dir(ws), corpus_dir(ws), checkpoints_dir(ws)] {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.is_file() {
                continue;
            }
            let nm = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if nm.contains(".tmp.") && fs::remove_file(&p).is_ok() {
                removed += 1;
            }
        }
    }
    removed
}

fn dir_file_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.is_file() {
                e.metadata().ok().map(|m| m.len())
            } else {
                None
            }
        })
        .sum()
}

pub fn compute_vault_total_bytes(ws: &Path) -> u64 {
    let vd = vault_dir(ws);
    let root_b = dir_file_bytes(&vd);
    let corp_b = dir_file_bytes(&corpus_dir(ws));
    let ckpt_b = dir_file_bytes(&checkpoints_dir(ws));
    root_b.saturating_add(corp_b).saturating_add(ckpt_b)
}

pub fn load_vault_state(ws: &Path) -> CorpusVaultState {
    let mp = manifest_path(ws);
    let Some((txt, used_backup)) = read_text_with_backup(&mp, "DCLMC1|") else {
        return CorpusVaultState {
            version: 1,
            updated_ts: now_secs(),
            total_bytes: compute_vault_total_bytes(ws),
            last_qwen_focus: "offline_init".to_string(),
            ..CorpusVaultState::default()
        };
    };
    let mut st = CorpusVaultState {
        version: 1,
        used_backup,
        ..CorpusVaultState::default()
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCLMC1|") {
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "upd_ts" => st.updated_ts = v.parse().unwrap_or(0),
                        "tot_b" => st.total_bytes = v.parse().unwrap_or(0),
                        "net_b" => st.net_bytes_fetched = v.parse().unwrap_or(0),
                        "cur" => st.curations_run = v.parse().unwrap_or(0),
                        "evict" => st.evictions_total = v.parse().unwrap_or(0),
                        "qdir" => st.qwen_directives_run = v.parse().unwrap_or(0),
                        "rsyn" => st.rwkv_samples_synth = v.parse().unwrap_or(0),
                        "net_ok" => st.last_net_ok = v == "true" || v == "1",
                        "cursor" => st.shard_cursor = v.parse().unwrap_or(0),
                        "tmp_cl" => st.power_tmp_cleaned = v.parse().unwrap_or(0),
                        "focus" => st.last_qwen_focus = v.to_string(),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("SHARD|") {
            let mut sh = CorpusShardMeta {
                sha16: String::new(),
                simhash: 0,
                trit_sig: BalTrit64::ZERO,
                domain: "qwen_reason".to_string(),
                source: "local_codebase".to_string(),
                bytes: 0,
                quality_score: 0.5,
                created_ts: 0,
                last_used_step: 0,
                use_count: 0,
                anchor: false,
                pack_off: 0,
                pack_clen: 0,
                pack_rlen: 0,
            };
            let mut tp = 0u64;
            let mut tn = 0u64;
            for kv in rest.split('|') {
                if let Some((k, v)) = kv.split_once('=') {
                    match k {
                        "id" => sh.sha16 = v.to_string(),
                        "sh" => sh.simhash = u64::from_str_radix(v, 16).unwrap_or(0),
                        "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                        "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                        "dom" => sh.domain = v.to_string(),
                        "src" => sh.source = v.to_string(),
                        "bytes" => sh.bytes = v.parse().unwrap_or(0),
                        "q" => sh.quality_score = v.parse().unwrap_or(0.5),
                        "ts" => sh.created_ts = v.parse().unwrap_or(0),
                        "used" => sh.last_used_step = v.parse().unwrap_or(0),
                        "n" => sh.use_count = v.parse().unwrap_or(0),
                        "anc" => sh.anchor = v == "1" || v == "true",
                        "po" => sh.pack_off = v.parse().unwrap_or(0),
                        "pc" => sh.pack_clen = v.parse().unwrap_or(0),
                        "pr" => sh.pack_rlen = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            sh.trit_sig = BalTrit64::new(tp, tn);
            if !sh.sha16.is_empty() {
                st.shards.push(sh);
            }
        }
    }
    st.total_bytes = compute_vault_total_bytes(ws);
    st
}

pub fn save_vault_state(ws: &Path, st: &mut CorpusVaultState) -> Result<(), String> {
    st.updated_ts = now_secs();
    st.total_bytes = compute_vault_total_bytes(ws);
    let mut lines = Vec::with_capacity(st.shards.len() + 2);
    lines.push(format!(
        "DCLMC1|ver={}|upd_ts={}|tot_b={}|net_b={}|cur={}|evict={}|qdir={}|rsyn={}|net_ok={}|cursor={}|tmp_cl={}|focus={}",
        st.version.max(1),
        st.updated_ts,
        st.total_bytes,
        st.net_bytes_fetched,
        st.curations_run,
        st.evictions_total,
        st.qwen_directives_run,
        st.rwkv_samples_synth,
        st.last_net_ok,
        st.shard_cursor,
        st.power_tmp_cleaned,
        sanitize_field(&st.last_qwen_focus)
    ));
    for sh in &st.shards {
        let pack_tail = if sh.pack_clen > 0 {
            format!("|po={}|pc={}|pr={}", sh.pack_off, sh.pack_clen, sh.pack_rlen)
        } else {
            String::new()
        };
        lines.push(format!(
            "SHARD|id={}|sh={:016x}|dom={}|src={}|bytes={}|q={:.3}|ts={}|used={}|n={}|anc={}|tp={:016x}|tn={:016x}{}",
            sh.sha16,
            sh.simhash,
            sh.domain,
            sh.source,
            sh.bytes,
            sh.quality_score,
            sh.created_ts,
            sh.last_used_step,
            sh.use_count,
            if sh.anchor { 1 } else { 0 },
            sh.trit_sig.pos,
            sh.trit_sig.neg,
            pack_tail
        ));
    }
    let res = write_durable_with_backup(&manifest_path(ws), (lines.join("\n") + "\n").as_bytes());
    if res.is_ok() {
        deep_rag::invalidate_rag_cache();
    }
    res
}

/// Evicts lowest-quality / stalest non-anchor corpus shards until total vault bytes `<= max_bytes`.
pub fn enforce_vault_budget(ws: &Path, st: &mut CorpusVaultState, max_bytes: u64) -> usize {
    let mut evicted = 0usize;
    st.total_bytes = compute_vault_total_bytes(ws);
    if st.total_bytes <= max_bytes {
        return 0;
    }
    let mut order: Vec<usize> = st
        .shards
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.anchor)
        .map(|(i, _)| i)
        .collect();
    order.sort_by(|&a, &b| {
        let sa = &st.shards[a];
        let sb = &st.shards[b];
        sa.quality_score
            .total_cmp(&sb.quality_score)
            .then_with(|| sa.last_used_step.cmp(&sb.last_used_step))
            .then_with(|| sa.created_ts.cmp(&sb.created_ts))
    });
    let mut remove_ids = Vec::new();
    let mut projected = st.total_bytes;
    let mut vpk_dirty = false;
    let corp = corpus_dir(ws);
    for idx in order {
        if projected <= max_bytes {
            break;
        }
        let sh = &st.shards[idx];
        let disk_b = if sh.pack_clen > 0 {
            vpk_dirty = true;
            sh.bytes
        } else {
            let p = corp.join(format!("shard_{}.txt", sh.sha16));
            let len = fs::metadata(&p).map(|m| m.len()).unwrap_or(sh.bytes);
            if p.exists() && fs::remove_file(&p).is_err() {
                continue;
            }
            len
        };
        projected = projected.saturating_sub(disk_b);
        remove_ids.push(sh.sha16.clone());
        evicted += 1;
    }
    if !remove_ids.is_empty() {
        let remove_set: HashSet<String> = remove_ids.into_iter().collect();
        st.shards.retain(|s| !remove_set.contains(&s.sha16));
        st.evictions_total += evicted;
        if vpk_dirty {
            let vpk = vault_vpk_path(ws);
            let surviving_vpk: Vec<usize> = st
                .shards
                .iter()
                .enumerate()
                .filter(|(_, s)| s.pack_clen > 0)
                .map(|(i, _)| i)
                .collect();
            if surviving_vpk.is_empty() {
                let _ = fs::remove_file(&vpk);
            } else {
                let tmp = corp.join("vault_corpus.vpk.evict_tmp");
                let mut rebuilt_ok = true;
                if let Ok(mut out) = OpenOptions::new().create(true).truncate(true).write(true).open(&tmp) {
                    let mut off = 0u64;
                    let mut updates = Vec::with_capacity(surviving_vpk.len());
                    let mut drop_indices = Vec::new();
                    for si in surviving_vpk {
                        if let Some(txt) = read_shard_text_any(ws, &st.shards[si]) {
                            let raw = txt.as_bytes();
                            let (magic, body) = encode_vpk_best(raw);
                            if out.write_all(magic).is_err() || out.write_all(&body).is_err() {
                                rebuilt_ok = false;
                                break;
                            }
                            updates.push((si, off, body.len() as u32, raw.len() as u32));
                            off += 4u64 + body.len() as u64;
                        } else {
                            drop_indices.push(si);
                        }
                    }
                    drop(out);
                    if rebuilt_ok {
                        let bak = corp.join("vault_corpus.vpk.bak");
                        let _ = fs::remove_file(&bak);
                        let moved_old = !vpk.is_file() || fs::rename(&vpk, &bak).is_ok();
                        if moved_old && fs::rename(&tmp, &vpk).is_ok() {
                            let _ = fs::remove_file(&bak);
                            for (si, po, pc, pr) in updates {
                                st.shards[si].pack_off = po;
                                st.shards[si].pack_clen = pc;
                                st.shards[si].pack_rlen = pr;
                                st.shards[si].bytes = 4u64 + pc as u64;
                            }
                            for di in drop_indices.into_iter().rev() {
                                st.shards.remove(di);
                            }
                        } else {
                            if vpk.is_file() {
                                let _ = fs::remove_file(&tmp);
                            } else if bak.is_file() {
                                let _ = fs::rename(&bak, &vpk);
                            }
                        }
                    } else {
                        let _ = fs::remove_file(&tmp);
                    }
                }
            }
        }
    }
    st.total_bytes = compute_vault_total_bytes(ws);
    evicted
}

/// Standard 64-bit FNV-1a hash used for corpus SimHash shingling and LM4 checkpoint integrity.
pub use stackc::deep_io::fnv1a_64;

/// Zero-allocation FNV-1a hash over `"<a> <b>"` token bigrams matching `fnv1a_64(format!("{} {}", ...))`.
#[inline]
fn fnv1a_64_bigram(a: &[u8], b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &byte in a {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    h ^= b' ' as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    for &byte in b {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    h
}

/// Computes a 64-bit token-shingle SimHash fingerprint for near-duplicate corpus detection.
pub fn simhash64(text: &str) -> u64 {
    let norm = normalize_volatile_corpus_text(text).to_ascii_lowercase();
    let toks: Vec<&str> = norm.split_whitespace().take(384).collect();
    if toks.is_empty() {
        return 0;
    }
    let mut acc = [0i32; 64];
    for i in 0..toks.len() {
        let t0 = toks[i];
        if t0.len() >= 4 {
            let h = fnv1a_64(t0.as_bytes());
            for bit in 0..64 {
                acc[bit] += if (h >> bit) & 1 == 1 { 1 } else { -1 };
            }
        }
        if i + 1 < toks.len() {
            let h = fnv1a_64_bigram(t0.as_bytes(), toks[i + 1].as_bytes());
            for bit in 0..64 {
                acc[bit] += if (h >> bit) & 1 == 1 { 2 } else { -2 };
            }
        }
    }
    let mut out = 0u64;
    for (bit, &w) in acc.iter().enumerate() {
        if w > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

#[inline]
fn hamming_dist(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

fn score_text_quality(text: &str, domain: &str) -> f64 {
    let len_term = ((text.len() as f64) / 900.0).clamp(0.14, 0.38);
    let low = text.to_ascii_lowercase();
    let words: Vec<&str> = low.split_whitespace().collect();
    let unique: HashSet<&str> = words.iter().copied().collect();
    let lex_div = if words.is_empty() {
        0.0
    } else {
        ((unique.len() as f64) / (words.len() as f64)).clamp(0.15, 0.95) * 0.16
    };
    let mut kw_hits = 0usize;
    for kw in [
        "hyperfocal",
        "conic",
        "ecstatica",
        "tspline",
        "simd",
        "avx2",
        "rwkv",
        "bitnet",
        "qwen",
        "sc_top_runs",
        "partial merge",
        "fisher",
        "ties",
        "dare",
        "simhash",
        "minhash",
        "fineweb",
        "rans",
        "cdcl",
        "alphaevolve",
        "abstract:",
        "https://",
        "architecture",
        "checkpoint",
    ] {
        if low.contains(kw) {
            kw_hits += 1;
        }
    }
    let dom_bonus = if low.contains(domain.split('_').next().unwrap_or("")) {
        0.08
    } else {
        0.0
    };
    (0.20 + len_term + lex_div + (kw_hits as f64) * 0.036 + dom_bonus).clamp(0.15, 0.99)
}

fn prune_near_duplicate_shards(ws: &Path, st: &mut CorpusVaultState) -> usize {
    let corp = corpus_dir(ws);
    for sh in &mut st.shards {
        if sh.simhash == 0
            || sh.trit_sig == BalTrit64::ZERO
            || (!sh.anchor && sh.source == "local_codebase")
        {
            if let Some(txt) = read_shard_text_any(ws, sh) {
                let body = txt.split_once('\n').map(|(_, b)| b).unwrap_or(&txt);
                sh.simhash = simhash64(body);
                sh.trit_sig = baltrit64_text_signature(&normalize_volatile_corpus_text(body));
            }
        }
    }
    // Sort candidates so anchors and highest-quality newest shards survive near-duplicate pruning.
    let mut keep_order: Vec<usize> = (0..st.shards.len()).collect();
    keep_order.sort_by(|&a, &b| {
        let sa = &st.shards[a];
        let sb = &st.shards[b];
        sb.anchor
            .cmp(&sa.anchor)
            .then_with(|| sb.quality_score.total_cmp(&sa.quality_score))
            .then_with(|| sb.created_ts.cmp(&sa.created_ts))
    });
    let mut seen_by_dom: [Vec<(u64, BalTrit64)>; 4] = Default::default();
    let mut dom_counts: [usize; 4] = [0; 4];
    let mut keep_flags = vec![false; st.shards.len()];
    let mut dropped_ids = Vec::new();
    for idx in keep_order {
        let sh = &st.shards[idx];
        let d_id = domain_index(&sh.domain).min(3);
        let dom_seen = &mut seen_by_dom[d_id];
        if sh.anchor {
            let exact_clone = sh.simhash != 0
                && dom_seen
                    .iter()
                    .any(|&(s_hash, s_trit)| s_hash == sh.simhash && s_trit == sh.trit_sig);
            if exact_clone {
                dropped_ids.push(sh.sha16.clone());
            } else {
                keep_flags[idx] = true;
                dom_seen.push((sh.simhash, sh.trit_sig));
            }
            continue;
        }
        let is_sim_dup = sh.simhash != 0
            && dom_seen
                .iter()
                .any(|&(s_hash, _)| s_hash != 0 && hamming_dist(s_hash, sh.simhash) <= 8);
        let is_trit_dup = sh.trit_sig.active_count() >= 16
            && dom_seen.iter().any(|&(_, s_trit)| {
                s_trit.active_count() >= 16 && s_trit.cosine_f32(sh.trit_sig) >= 0.88
            });
        let dom_over_cap = dom_counts[d_id] >= 360;
        if is_sim_dup || is_trit_dup || dom_over_cap {
            dropped_ids.push(sh.sha16.clone());
        } else {
            keep_flags[idx] = true;
            dom_counts[d_id] += 1;
            if sh.simhash != 0 || sh.trit_sig != BalTrit64::ZERO {
                dom_seen.push((sh.simhash, sh.trit_sig));
            }
        }
    }
    if dropped_ids.is_empty() {
        return 0;
    }
    for id in &dropped_ids {
        let p = corp.join(format!("shard_{}.txt", id));
        if p.is_file() {
            let _ = fs::remove_file(&p);
        }
    }
    let mut kept = Vec::with_capacity(st.shards.len().saturating_sub(dropped_ids.len()));
    for (i, sh) in st.shards.drain(..).enumerate() {
        if keep_flags[i] {
            kept.push(sh);
        }
    }
    st.shards = kept;
    st.evictions_total += dropped_ids.len();
    st.total_bytes = compute_vault_total_bytes(ws);
    dropped_ids.len()
}

/// Measures per-domain near-duplicate shard fraction `[0.0, 1.0]` across the 4 LM4 domains
/// using SimHash (`hamming <= 10`) and `BalTrit64` cosine (`>= 0.85`).
pub fn compute_domain_near_dup_rates(st: &CorpusVaultState) -> [f32; 4] {
    let mut by_dom: [Vec<(u64, BalTrit64)>; 4] = Default::default();
    let mut tot = [0usize; 4];
    let mut dups = [0usize; 4];
    for sh in &st.shards {
        let d_id = domain_index(&sh.domain).min(3);
        tot[d_id] += 1;
        let seen = &mut by_dom[d_id];
        let sim_dup = sh.simhash != 0
            && seen.iter().any(|&(s_h, _)| s_h != 0 && hamming_dist(s_h, sh.simhash) <= 10);
        let trit_dup = sh.trit_sig.active_count() >= 16
            && seen
                .iter()
                .any(|&(_, s_t)| s_t.active_count() >= 16 && s_t.cosine_f32(sh.trit_sig) >= 0.85);
        if sim_dup || trit_dup {
            dups[d_id] += 1;
        }
        seen.push((sh.simhash, sh.trit_sig));
    }
    let mut rates = [0.0_f32; 4];
    for i in 0..4 {
        if tot[i] > 0 {
            rates[i] = (dups[i] as f32) / (tot[i] as f32);
        }
    }
    rates
}

fn add_shard_if_new(
    ws: &Path,
    st: &mut CorpusVaultState,
    domain: &str,
    source: &str,
    body: &str,
    anchor: bool,
) -> bool {
    let trimmed = body.trim();
    if trimmed.len() < 48 {
        return false;
    }
    let norm = normalize_volatile_corpus_text(trimmed);
    let digest = sae::sc_sha256_str(&norm);
    let sha16: String = digest.chars().take(16).collect();
    if st.shards.iter().any(|s| s.sha16 == sha16) {
        return false;
    }
    let shash = simhash64(&norm);
    let tsig = baltrit64_text_signature(&norm);
    if shash != 0
        && st
            .shards
            .iter()
            .any(|s| s.domain == domain && s.simhash == shash && s.trit_sig == tsig)
    {
        return false;
    }
    if !anchor
        && ((shash != 0
            && st
                .shards
                .iter()
                .any(|s| s.domain == domain && s.simhash != 0 && hamming_dist(s.simhash, shash) <= 8))
            || (tsig.active_count() >= 16
                && st.shards.iter().any(|s| {
                    s.domain == domain
                        && s.trit_sig.active_count() >= 16
                        && s.trit_sig.cosine_f32(tsig) >= 0.88
                })))
    {
        return false;
    }
    let corp = corpus_dir(ws);
    if fs::create_dir_all(&corp).is_err() {
        return false;
    }
    let payload = format!(
        "DOMAIN={}|SOURCE={}|SHA16={}|SIMHASH={:016x}\n{}\n",
        domain,
        source,
        sha16,
        shash,
        trimmed.chars().take(4096).collect::<String>()
    );
    let Ok((pack_off, pack_clen, pack_rlen)) = append_vpk_payload(ws, &payload) else {
        return false;
    };
    let bytes = 4u64 + pack_clen as u64;
    let q = score_text_quality(trimmed, domain);
    st.shards.push(CorpusShardMeta {
        sha16,
        simhash: shash,
        trit_sig: tsig,
        domain: domain.to_string(),
        source: source.to_string(),
        bytes,
        quality_score: q,
        created_ts: now_secs(),
        last_used_step: 0,
        use_count: 0,
        anchor,
        pack_off,
        pack_clen,
        pack_rlen,
    });
    st.total_bytes = st.total_bytes.saturating_add(bytes);
    if st.shards.len() > LM_VAULT_MAX_SHARDS {
        let excess = enforce_vault_budget(ws, st, st.total_bytes.saturating_sub(8192));
        let _ = excess;
    }
    true
}

fn seed_curated_learning_packs(ws: &Path, st: &mut CorpusVaultState) -> usize {
    let mut added = 0usize;
    for pk in CURATED_LEARNING_PACKS {
        let body = format!("{}\nURLs: {}\n{}", pk.title, pk.urls.join(" | "), pk.content);
        if add_shard_if_new(ws, st, pk.domain, "curated_sota_pack", &body, true) {
            added += 1;
        }
    }
    added
}

fn web_source_tag(raw_source: &str) -> &'static str {
    match raw_source {
        "arXiv" => "web_arxiv",
        "Crossref" => "web_crossref",
        "OEIS" => "web_oeis",
        "OpenAlex" => "web_openalex",
        _ => "web_wiki",
    }
}

fn fetch_domain_web_shards(domain: &str, rot_idx: usize) -> (bool, u64, Vec<(&'static str, String)>) {
    let pool_specs: [(&str, &str); 4] = match domain {
        "qwen_reason" => [
            ("T-spline analytic ray surface SIMD AVX2", "T-spline"),
            ("AlphaEvolve MAP-Elites CDCL SAT verification", "Conflict-driven_clause_learning"),
            ("ray cone frustum culling bounding volume AVX2", "Bounding_volume"),
            ("3-sphere stereographic Hopf fibration conformal", "3-sphere"),
        ],
        "rwkv_reason" => [
            ("RWKV linear attention generalized delta rule", "Recurrent_neural_network"),
            ("BitNet 1.58 ternary quantization rANS entropy", "Asymmetric_numeral_systems"),
            ("elastic weight consolidation experience replay", "Catastrophic_interference"),
            ("state space sequence model O(1) inference", "State-space_representation"),
        ],
        "sc_mgmt" => [
            ("conic section hyperbolic optimization Pareto scheduling", "Conic_section"),
            ("software modularity directed acyclic graph SHA-2", "Directed_acyclic_graph"),
            ("multi-objective Pareto frontier continuous verification", "Pareto_efficiency"),
            ("hyperbolic geometry conformal model Poincare", "Hyperbolic_geometry"),
        ],
        _ => [
            ("Fisher information EWC TIES DARE model merging", "Fisher_information"),
            ("MinHash SimHash FineWeb-Edu corpus deduplication", "MinHash"),
            ("sparse model merging task arithmetic anchor loss", "Elastic_weight_consolidation"),
            ("curriculum learning knowledge distillation", "Curriculum_learning"),
        ],
    };
    let specs = [
        pool_specs[rot_idx % pool_specs.len()],
        pool_specs[(rot_idx + 1) % pool_specs.len()],
    ];

    let mut fetched = Vec::new();
    let mut online = false;
    let mut bytes_total = 0u64;

    for (query, wiki_slug) in specs {
        let docs = unified_fetch_rich_knowledge("lm4_corpus", query, Some(wiki_slug), 3);
        if !docs.is_empty() {
            online = true;
        }
        for d in docs {
            let line = format!(
                "Title: {} | Source: {} | URL: {} | Abstract: {}",
                d.title, d.source, d.url, d.summary
            );
            bytes_total = bytes_total.saturating_add(line.len() as u64);
            fetched.push((web_source_tag(&d.source), line));
        }
    }

    if domain == "sc_mgmt" || domain == "harness_evo" {
        let oeis_q = if domain == "sc_mgmt" { "Catalan" } else { "Gray code" };
        if let Some(d) = unified_fetch_oeis_snippet("lm4_corpus", oeis_q) {
            online = true;
            let line = format!(
                "Title: {} | Source: OEIS | URL: {} | Abstract: {}",
                d.title, d.url, d.summary
            );
            bytes_total = bytes_total.saturating_add(line.len() as u64);
            fetched.push(("web_oeis", line));
        }
    }

    (online, bytes_total, fetched)
}

fn harvest_local_codebase_shards(ws: &Path, st: &mut CorpusVaultState, domain: &str) -> usize {
    let candidates: [(&str, &str, bool); 40] = [
        ("qwen_reason", "crates/stackc-ai/src/deep_alpha_evolve.rs", true),
        ("qwen_reason", "src/hf_tspline_analytic.rs", false),
        ("qwen_reason", "src/ecstatica_ray_shade.rs", false),
        ("qwen_reason", "crates/stackc-ai/src/deep_hf_conic_research.rs", true),
        ("rwkv_reason", "crates/stackc-ai/src/deep_coworkers.rs", true),
        ("rwkv_reason", "crates/stackc-bot/src/sc_bot_chat.rs", false),
        ("rwkv_reason", "crates/stackc-lm/src/deep_lm4_256m.rs", false),
        ("rwkv_reason", "src/hyperfocal.rs", true),
        ("sc_mgmt", "src/ecstatica_core.rs", true),
        ("sc_mgmt", "crates/stackc-lm/src/deep_net.rs", false),
        ("sc_mgmt", "src/lady_dancing_anatomy.rs", false),
        ("sc_mgmt", "crates/stackc-ai/src/deep_daily_chores.rs", false),
        ("harness_evo", "DEEP_CALC_ARCH_UPGRADES.txt", false),
        ("harness_evo", "DEEP_CALC_BUG_FIXES.txt", false),
        ("harness_evo", "src/poly_swar.rs", false),
        ("harness_evo", "crates/stackc-bot/src/deep_proof.rs", true),
        ("sc_mgmt", "src/vm_bytecode.rs", true),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_sniffnet_watch.rs", false),
        ("rwkv_reason", "apps/hyperwin_sniffnet/src/hyperwin_bridge/watchlist.rs", false),
        ("harness_evo", "crates/stackc-bot/src/deep_correspondence.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_stream4k60.rs", false),
        ("qwen_reason", "src/sat_bitparallel.rs", false),
        ("qwen_reason", "src/sat_portfolio.rs", false),
        ("qwen_reason", "src/sat_maxsat_ext.rs", false),
        ("harness_evo", "src/deep_egraph.rs", false),
        ("qwen_reason", "src/hf_algebra_core.rs", true),
        ("qwen_reason", "src/hf_pga3d.rs", false),
        ("harness_evo", "src/deep_egraph_opt.rs", true),
        ("qwen_reason", "src/hf_linalg_ext.rs", false),
        ("rwkv_reason", "src/deep_neuro_math.rs", false),
        ("sc_mgmt", "src/hyperwin_math_compiler_opt.rs", false),
        ("qwen_reason", "src/hf_rt_ultra.rs", false),
        ("qwen_reason", "src/hf_hypertsr_v2.rs", false),
        ("qwen_reason", "src/hf_aaa_render_ultra.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_nvapi_rt.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_rt_aaa.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_dlss_opt.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_aaa_render.rs", false),
        ("qwen_reason", "src/hf_fg_ultra.rs", false),
        ("sc_mgmt", "crates/stackc-hyperwin/src/hyperwin_fg_ultra.rs", false),
    ];
    let mut added = 0usize;
    let rot = st.curations_run % candidates.len();
    for step in 0..candidates.len() {
        let (dom, rel, anchor) = candidates[(rot + step) % candidates.len()];
        if dom != domain && added >= 2 {
            continue;
        }
        let p = ws.join(rel);
        let Some(txt) = read_text_lossy(&p) else {
            continue;
        };
        let snippet: String = txt
            .lines()
            .filter(|l| !l.trim().is_empty())
            .take(30)
            .collect::<Vec<_>>()
            .join("\n");
        let full = format!("File: {}\n{}", rel, snippet);
        if add_shard_if_new(ws, st, dom, "local_codebase", &full, anchor) {
            added += 1;
            if added >= 3 {
                break;
            }
        }
    }
    added
}

/// Curates & re-curates the 4 GiB training corpus using curated anchor packs,
/// unified `<= 2 MB/s` internet search (Crossref, arXiv, Wikipedia, OEIS), SimHash
/// deduplication, and Qwen->RWKV guided distillation while staying 100% power-loss safe.
pub fn curate_training_corpus(
    ws: &Path,
    allow_internet: bool,
    allow_ai: bool,
    target_domain: Option<&str>,
    max_fetch_shards: usize,
) -> Result<CurationReport, String> {
    let tmp_cleaned = cleanup_vault_tmp_files(ws);
    let mut st = load_vault_state(ws);
    if tmp_cleaned > 0 {
        st.power_tmp_cleaned += tmp_cleaned;
        let _ = append_progress_log_entry(
            ws,
            "deep_lm_corpus",
            "POWER_TMP_CLEANUP",
            &format!("removed_tmp={}", tmp_cleaned),
        );
    }

    let mut evicted = prune_near_duplicate_shards(ws, &mut st);
    let dom = target_domain
        .filter(|d| DOMAINS.contains(d))
        .unwrap_or_else(|| DOMAINS[st.curations_run % DOMAINS.len()]);

    let mut added = seed_curated_learning_packs(ws, &mut st);
    added += harvest_local_codebase_shards(ws, &mut st, dom);
    let mut net_online = false;
    let mut net_bytes_cycle = 0u64;
    let mut web_snippets = Vec::new();

    if allow_internet {
        let (on, nb, snips) = fetch_domain_web_shards(dom, st.curations_run);
        net_online = on;
        net_bytes_cycle = nb;
        st.net_bytes_fetched = st.net_bytes_fetched.saturating_add(nb);
        st.last_net_ok = on;
        for (src, txt) in snips.into_iter().take(max_fetch_shards.clamp(1, 8)) {
            if add_shard_if_new(ws, &mut st, dom, src, &txt, false) {
                added += 1;
            }
            web_snippets.push(txt);
        }
    } else {
        st.last_net_ok = false;
    }

    let mut qwen_guided = false;
    let mut rwkv_distilled = false;
    let mut suggested_alpha: Option<f32> = None;
    let mut suggested_sparsity: Option<f32> = None;
    if allow_ai {
        let ai = probe_desktop_ai();
        let route = select_ai_route(&ai, "evolve", 9, false);
        prepare_vram_for_route(&ai, &route);
        let mut qwen_directive_txt = String::new();
        if !matches!(route.tier, AiRouteTier::NeuralLocal | AiRouteTier::RwkvFast) {
            let prompt = format!(
                "You are Inkling 2 Mini directing RWKV-3B corpus curation & Fisher partial merge inside sc_top_runs_deep_calc.\n\
                 Domain={} | Shards={} | VaultMB={:.1}/4096 | Online={}\n\
                 Output 3 short lines:\n\
                 FOCUS: exact training pattern to sharpen this domain\n\
                 SC_OP: single valid sc_top_runs probe op\n\
                 MERGE: alpha=<0.12..0.75> sparsity=<0.20..0.90>",
                dom,
                st.shards.len(),
                (st.total_bytes as f64) / (1024.0 * 1024.0),
                net_online
            );
            let cur_timeout = if route.tier == AiRouteTier::CoopInklingLooped { 90 } else { 25 };
            if let Ok(q_out) = query_desktop_ai_opt(
                &route.primary_model,
                &prompt,
                112,
                cur_timeout,
                &route.keep_alive_primary,
                false,
                route.num_threads,
                route.num_gpu,
                route.num_batch,
                route.num_ctx,
            ) {
                qwen_guided = true;
                qwen_directive_txt = q_out.chars().take(280).collect();
                st.qwen_directives_run += 1;
                st.last_qwen_focus = q_out
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .unwrap_or("inkling_guided")
                    .chars()
                    .take(96)
                    .collect();
                for line in q_out.lines() {
                    if let Some(a_str) = line.split("alpha=").nth(1) {
                        if let Some(tok) = a_str.split(|c: char| !c.is_ascii_digit() && c != '.').next() {
                            if let Ok(av) = tok.parse::<f32>() {
                                if av.is_finite() {
                                    suggested_alpha = Some(av.clamp(0.12, 0.75));
                                }
                            }
                        }
                    }
                    if let Some(s_str) = line.split("sparsity=").nth(1) {
                        if let Some(tok) = s_str.split(|c: char| !c.is_ascii_digit() && c != '.').next() {
                            if let Ok(sv) = tok.parse::<f32>() {
                                if sv.is_finite() {
                                    suggested_sparsity = Some(sv.clamp(0.20, 0.90));
                                }
                            }
                        }
                    }
                }
            }
        }
        if qwen_guided || (ai.reachable && ai.rwkv_model.is_some()) {
            let ctx_blob = format!(
                "InklingDirective:\n{}\nDomain={}\nSeed:\n{}",
                if qwen_directive_txt.is_empty() { "rwkv_curated_anchor_replay" } else { qwen_directive_txt.as_str() },
                dom,
                web_snippets.first().map(String::as_str).unwrap_or("offline_codebase_curated")
            );
            if let Ok((rwkv_sample, _ms)) = query_rwkv_assist_brief_hw(
                &ai,
                "RWKV training shard synthesizer under Inkling 2 Mini direction",
                &ctx_blob,
                120,
                25,
                false,
                route.num_threads,
                route.num_gpu,
                route.num_batch,
                route.num_ctx.min(8192),
            ) {
                rwkv_distilled = true;
                st.rwkv_samples_synth += 1;
                if add_shard_if_new(ws, &mut st, dom, "qwen_rwkv_synth", &rwkv_sample, false) {
                    added += 1;
                }
            }
        }
    }

    st.curations_run += 1;
    let water = if st.total_bytes > LM_VAULT_RECURATE_HIGH_WATER {
        (LM_VAULT_MAX_BYTES * 85) / 100
    } else {
        LM_VAULT_MAX_BYTES
    };
    evicted += enforce_vault_budget(ws, &mut st, water);
    save_vault_state(ws, &mut st)?;
    let _ = deep_rag::distill_neural_notes_from_workspace(ws);
    let _ = export_learning_materials_handbook(ws, None, st.shards.len(), st.net_bytes_fetched);

    let compact = format!(
        "vault={:.2}MB/4096MB|shards={}|added={}|evict={}|net={}|net_kb={}|qwen_dir={}|rwkv_syn={}",
        (st.total_bytes as f64) / (1024.0 * 1024.0),
        st.shards.len(),
        added,
        evicted,
        if net_online { "ON" } else { "OFFLINE" },
        net_bytes_cycle / 1024,
        st.qwen_directives_run,
        st.rwkv_samples_synth
    );
    Ok(CurationReport {
        vault_bytes: st.total_bytes,
        shard_count: st.shards.len(),
        added_shards: added,
        evicted_shards: evicted,
        net_attempted: allow_internet,
        net_online,
        net_bytes_cycle,
        qwen_guided,
        rwkv_distilled,
        tmp_cleaned,
        qwen_focus: st.last_qwen_focus,
        suggested_alpha,
        suggested_sparsity,
        compact_line: compact,
    })
}

fn builtin_seed_samples(domain_id: usize) -> Vec<TrainingSample> {
    match domain_id % 4 {
        0 => vec![
            TrainingSample { text: "qwen plan hyperfocal conic ray cull Y:ecstatica(audit)".into(), domain_id: 0, quality: 0.92, target_class: 1 },
            TrainingSample { text: "qwen audit arch monolith coupling fan_out U:arch(scan)".into(), domain_id: 0, quality: 0.90, target_class: 4 },
            TrainingSample { text: "qwen diagnose simd dot parity fma tile tail Y:ecstatica(models_profile)".into(), domain_id: 0, quality: 0.91, target_class: 2 },
        ],
        1 => vec![
            TrainingSample { text: "rwkv state decay context distill latency budget O(1)".into(), domain_id: 1, quality: 0.91, target_class: 3 },
            TrainingSample { text: "rwkv condense delta brief conic eccentricity focus".into(), domain_id: 1, quality: 0.89, target_class: 5 },
            TrainingSample { text: "rwkv route prompt memory guard 16mb 32mb 256mb".into(), domain_id: 1, quality: 0.90, target_class: 6 },
        ],
        2 => vec![
            TrainingSample { text: "sc_mgmt prune stale batch op U:hw(audit) U:sweep(tile)".into(), domain_id: 2, quality: 0.93, target_class: 7 },
            TrainingSample { text: "sc_mgmt dedup sae alias rans verification A:audit(all)".into(), domain_id: 2, quality: 0.91, target_class: 8 },
            TrainingSample { text: "sc_mgmt balance pcore thread affinity ac idle turbo".into(), domain_id: 2, quality: 0.92, target_class: 9 },
        ],
        _ => vec![
            TrainingSample { text: "harness_evo sweep fisher top_k partial merge alpha retention".into(), domain_id: 3, quality: 0.94, target_class: 11 },
            TrainingSample { text: "harness_evo prompt_only deep_calc connect power checkpoint".into(), domain_id: 3, quality: 0.92, target_class: 12 },
            TrainingSample { text: "harness_evo anti_forgetting anchor loss gate verified gain".into(), domain_id: 3, quality: 0.93, target_class: 13 },
        ],
    }
}

/// Deterministic semantic subclass classifier aligned with LM4 `recommended_op_for_class`
/// (`0..16` across the 4 domains), eliminating random SHA-256 label noise.
pub fn classify_semantic_subclass(domain_id: usize, text: &str) -> usize {
    let low = text.to_ascii_lowercase();
    let d = domain_id % 4;
    const KW: [[[&str; 4]; 4]; 4] = [
        [
            ["ecstatica", "render", "shader", "audit"],
            ["tspline", "hyperfocal", "conic", "glome"],
            ["arch", "monolith", "coupling", "bug"],
            ["profile", "simd", "fma", "kernel"],
        ],
        [
            ["particulate", "fluid", "fiber", "hfpart"],
            ["hfdyn", "vortex", "decay", "delta"],
            ["light", "optics", "pbr", "curvature"],
            ["sweep", "context", "route", "distill"],
        ],
        [
            ["hw", "gpu", "vram", "thread"],
            ["tile", "sweep", "cache", "latency"],
            ["sae", "sai", "rans", "proof"],
            ["plan", "budget", "prune", "schedule"],
        ],
        [
            ["evolve", "alpha", "sparsity", "coworker"],
            ["brain", "router", "inkling", "rwkv"],
            ["lm4", "merge", "fisher", "anchor"],
            ["scan", "fast", "quest", "chore"],
        ],
    ];
    let mut best_sub = 0usize;
    let mut best_hits = 0usize;
    for (sub, words) in KW[d].iter().enumerate() {
        let hits = words.iter().filter(|&&w| low.contains(w)).count();
        if hits > best_hits {
            best_hits = hits;
            best_sub = sub;
        }
    }
    if best_hits == 0 {
        let sig = baltrit64_text_signature(&low);
        let mut best_cos = -1.0_f32;
        for (sub, words) in KW[d].iter().enumerate() {
            let psig = baltrit64_text_signature(&words.join(" "));
            let cos = sig.cosine_f32(psig);
            if cos > best_cos {
                best_cos = cos;
                best_sub = sub;
            }
        }
    }
    (d * 4 + best_sub) % 16
}

/// Samples a deterministic, cursor-resumable training batch from the 4 GiB vault (or built-in offline seeds).
pub fn sample_training_batch(
    ws: &Path,
    domain: &str,
    batch_size: usize,
    cursor_seed: usize,
) -> Vec<TrainingSample> {
    let dom_id = domain_index(domain);
    let mut out = Vec::with_capacity(batch_size.max(1));
    for (rtxt, _rcls, rq) in sample_rlvr_training_samples(ws, dom_id, 4) {
        if out.len() >= batch_size.max(1) {
            break;
        }
        let clipped: String = rtxt.chars().take(512).collect();
        let cls = classify_semantic_subclass(dom_id, &clipped);
        out.push(TrainingSample {
            text: clipped,
            domain_id: dom_id,
            quality: rq,
            target_class: cls,
        });
    }
    let st = load_vault_state(ws);
    let matching: Vec<&CorpusShardMeta> = st
        .shards
        .iter()
        .filter(|s| s.domain == domain)
        .collect();
    if !matching.is_empty() {
        for i in 0..batch_size.min(matching.len()) {
            if out.len() >= batch_size.max(1) {
                break;
            }
            let meta = matching[(cursor_seed + i) % matching.len()];
            if let Some(txt) = read_shard_text_any(ws, meta) {
                let cls = classify_semantic_subclass(dom_id, &txt);
                out.push(TrainingSample {
                    text: txt.chars().take(512).collect(),
                    domain_id: dom_id,
                    quality: meta.quality_score as f32,
                    target_class: cls,
                });
            }
        }
    }
    for (ntxt, nq) in deep_rag::sample_neural_notes_for_training(ws, Some(domain), 2) {
        if out.len() >= batch_size.max(1) {
            break;
        }
        let cls = classify_semantic_subclass(dom_id, &ntxt);
        out.push(TrainingSample {
            text: ntxt,
            domain_id: dom_id,
            quality: nq,
            target_class: cls,
        });
    }
    let seeds = builtin_seed_samples(dom_id);
    while out.len() < batch_size.max(1) {
        let s = &seeds[(cursor_seed + out.len()) % seeds.len()];
        out.push(s.clone());
    }
    out
}

/// Samples a deterministic, anchor-disjoint held-out validation batch sorted by stable `sha16` hash
/// so appending new shards to the vault does not shuffle the validation slice.
pub fn sample_validation_batch(ws: &Path, domain: &str, batch_size: usize) -> Vec<TrainingSample> {
    let dom_id = domain_index(domain);
    let want = batch_size.max(1);
    let mut out = Vec::with_capacity(want);
    let st = load_vault_state(ws);
    let mut pool: Vec<&CorpusShardMeta> = st
        .shards
        .iter()
        .filter(|s| s.domain == domain && !s.anchor)
        .collect();
    pool.sort_by_key(|s| fnv1a_64(s.sha16.as_bytes()));
    for meta in pool {
        if out.len() >= want {
            break;
        }
        if let Some(txt) = read_shard_text_any(ws, meta) {
            let cls = classify_semantic_subclass(dom_id, &txt);
            out.push(TrainingSample {
                text: txt.chars().take(512).collect(),
                domain_id: dom_id,
                quality: meta.quality_score as f32,
                target_class: cls,
            });
        }
    }
    let seeds = builtin_seed_samples(dom_id);
    while out.len() < want {
        out.push(seeds[out.len() % seeds.len()].clone());
    }
    out
}

/// Samples a deterministic anchor-first replay batch prioritizing protected anchor shards (`s.anchor == true`).
pub fn sample_anchor_batch(ws: &Path, domain: &str, batch_size: usize) -> Vec<TrainingSample> {
    let dom_id = domain_index(domain);
    let mut out = Vec::with_capacity(batch_size.max(1));
    let st = load_vault_state(ws);
    let anchors: Vec<&CorpusShardMeta> = st
        .shards
        .iter()
        .filter(|s| s.domain == domain && s.anchor)
        .collect();
    for meta in anchors.iter().take(batch_size.max(1)) {
        if let Some(txt) = read_shard_text_any(ws, meta) {
            let cls = classify_semantic_subclass(dom_id, &txt);
            out.push(TrainingSample {
                text: txt.chars().take(512).collect(),
                domain_id: dom_id,
                quality: meta.quality_score as f32,
                target_class: cls,
            });
        }
    }
    let seeds = builtin_seed_samples(dom_id);
    while out.len() < batch_size.max(1) {
        out.push(seeds[out.len() % seeds.len()].clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        add_shard_if_new, baltrit64_text_signature, cleanup_vault_tmp_files,
        compute_domain_near_dup_rates, corpus_dir, curate_training_corpus, enforce_vault_budget,
        fnv1a_64, fnv1a_64_bigram, hamming_dist, load_vault_state, manifest_path,
        ptz_crans_decode, ptz_lz2_decode, ptz_o1rans_decode, retrieve_vault_rag_baltrit64,
        save_vault_state, simhash64, CorpusShardMeta, CorpusVaultState, LM_NET_MAX_BPS,
        LM_VAULT_MAX_BYTES,
    };

    #[test]
    fn vault_budget_evicts_lowest_quality_and_respects_cap() {
        assert_eq!(LM_VAULT_MAX_BYTES, 4 * 1024 * 1024 * 1024);
        assert_eq!(LM_NET_MAX_BPS, 2_000_000);

        let dir = std::env::temp_dir().join(format!("stackc_lm_vault_t1_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        let mut st = load_vault_state(&dir);
        assert!(add_shard_if_new(&dir, &mut st, "qwen_reason", "test", &"noise ".repeat(40), false));
        assert!(add_shard_if_new(&dir, &mut st, "sc_mgmt", "test", &"hyperfocal conic ecstatica avx2 cuda rwkv ".repeat(10), false));
        let cur_b = super::compute_vault_total_bytes(&dir);
        let budget = cur_b / 2;
        let evicted = enforce_vault_budget(&dir, &mut st, budget);
        assert!(evicted >= 1);
        assert!(st.total_bytes <= budget, "total={} budget={}", st.total_bytes, budget);
        assert!(save_vault_state(&dir, &mut st).is_ok());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_recovers_from_bak_after_simulated_power_loss() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_vault_t2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rep = curate_training_corpus(&dir, false, false, Some("qwen_reason"), 1).unwrap();
        assert!(!rep.net_attempted);
        let mp = manifest_path(&dir);
        let orig = fs::read_to_string(&mp).unwrap_or_default();
        fs::write(&mp, orig).ok();
        let mut st2 = load_vault_state(&dir);
        st2.curations_run = 77;
        save_vault_state(&dir, &mut st2).unwrap();
        let stale_tmp = mp.with_file_name("manifest.txt.tmp.99999");
        fs::write(&stale_tmp, b"partial").unwrap();
        // Truncate primary manifest to simulate mid-write power loss
        fs::write(&mp, b"CORRUPT").unwrap();
        assert_eq!(cleanup_vault_tmp_files(&dir), 1);
        let recovered = load_vault_state(&dir);
        assert!(recovered.used_backup);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn simhash_rejects_near_duplicate_timestamp_churn() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_simhash_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_vault_state(&dir);
        let a = "Conic frustum culling achieved 49.0% cull_save at ts=1001 cycle=500 with e=1.18 and focus=1.32 across 1280x720 tiles.";
        let b = "Conic frustum culling achieved 49.0% cull_save at ts=9999 cycle=599 with e=1.18 and focus=1.32 across 1280x720 tiles.";
        assert!(add_shard_if_new(&dir, &mut st, "sc_mgmt", "local_codebase", a, false));
        assert!(!add_shard_if_new(&dir, &mut st, "sc_mgmt", "local_codebase", b, false));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn simhash_collapses_pipe_delimited_hfcr1_churn() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_hfcr1_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_vault_state(&dir);
        let a = "File: DEEP_CALC_HF_CONIC_RESEARCH.txt\nHFCR1|runs=24415|evals=585960|ts=1796717997|best=0.9120|ecc=1.18|ha=0.71|foc=1.32|summary=conic hyper-focal verification across 1280x720 scenes.";
        let b = "File: DEEP_CALC_HF_CONIC_RESEARCH.txt\nHFCR1|runs=24499|evals=587976|ts=1796718555|best=0.9120|ecc=1.18|ha=0.71|foc=1.32|summary=conic hyper-focal verification across 1280x720 scenes.";
        assert!(hamming_dist(simhash64(a), simhash64(b)) <= 8);
        assert!(add_shard_if_new(&dir, &mut st, "sc_mgmt", "local_codebase", a, false));
        assert!(!add_shard_if_new(&dir, &mut st, "sc_mgmt", "local_codebase", b, false));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn curated_learning_packs_seed_all_four_domains_cleanly() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_packs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let rep = curate_training_corpus(&dir, false, false, Some("rwkv_reason"), 2).unwrap();
        assert!(rep.shard_count >= 20);
        let st = load_vault_state(&dir);
        for d in ["qwen_reason", "rwkv_reason", "sc_mgmt", "harness_evo"] {
            assert!(st.shards.iter().filter(|s| s.domain == d && s.anchor).count() >= 5);
        }
        assert!(dir.join(crate::deep_lm_curriculum::LEARNING_MATERIALS_FILE).is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn baltrit64_vault_rag_retrieves_matching_shard_and_dedups() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_rag_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_vault_state(&dir);
        assert!(add_shard_if_new(
            &dir,
            &mut st,
            "qwen_reason",
            "local_codebase",
            "Hyperfocal conic frustum culling uses 4D glome S3 projection and AVX2 ray cone intersection to accelerate ecstatica rendering.",
            true
        ));
        assert!(add_shard_if_new(
            &dir,
            &mut st,
            "sc_mgmt",
            "local_codebase",
            "Baking chocolate sourdough bread requires flour yeast water oven steam fermentation.",
            false
        ));
        assert!(save_vault_state(&dir, &mut st).is_ok());

        let hits = retrieve_vault_rag_baltrit64(
            &dir,
            "hyperfocal conic frustum culling AVX2 ecstatica",
            Some("qwen_reason"),
            2,
        );
        assert!(!hits.is_empty());
        assert_eq!(hits[0].domain, "qwen_reason");
        assert!(hits[0].score > 0.25, "score={}", hits[0].score);
        assert!(hits[0].snippet.contains("Hyperfocal"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn semantic_subclass_labels_are_deterministic_and_aligned() {
        let c1 = super::classify_semantic_subclass(0, "audit hyperfocal tspline glome shader");
        let c2 = super::classify_semantic_subclass(0, "PREFIX NOISE audit hyperfocal tspline glome shader");
        assert_eq!(c1, 1);
        assert_eq!(c1, c2);
        let c_sae = super::classify_semantic_subclass(2, "sae sai rans proof audit");
        assert_eq!(c_sae, 10);
        let c_lm4 = super::classify_semantic_subclass(3, "lm4 partial merge fisher anchor loss");
        assert_eq!(c_lm4, 14);
    }

    #[test]
    fn zero_alloc_bigram_simhash_and_domain_near_dup_rates_are_exact() {
        for (a, b) in [("hyperfocal", "tspline"), ("rwkv", "goose"), ("sae", "rans")] {
            let expected = fnv1a_64(format!("{} {}", a, b).as_bytes());
            assert_eq!(fnv1a_64_bigram(a.as_bytes(), b.as_bytes()), expected);
        }
        let mut st = CorpusVaultState::default();
        let text_a = "Hyperfocal conic frustum culling uses 4D glome S3 projection and AVX2 ray tracing.";
        let sh_a = simhash64(text_a);
        let bt_a = baltrit64_text_signature(text_a);
        for id in ["s1", "s2"] {
            st.shards.push(CorpusShardMeta {
                sha16: id.to_string(),
                simhash: sh_a,
                trit_sig: bt_a,
                domain: "qwen_reason".to_string(),
                source: "test".to_string(),
                bytes: 80,
                quality_score: 0.8,
                created_ts: 1,
                last_used_step: 1,
                use_count: 1,
                anchor: false,
                pack_off: 0,
                pack_clen: 0,
                pack_rlen: 0,
            });
        }
        let rates = compute_domain_near_dup_rates(&st);
        assert!((rates[0] - 0.5).abs() < 1e-5, "rates[0]={}", rates[0]);
        assert_eq!(rates[1], 0.0);
    }

    #[test]
    fn vault_vpk_compaction_shrinks_disk_and_preserves_rag_and_samples() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_vpk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_vault_state(&dir);
        let body = "Hyperfocal conic ecstatica tspline AVX2 SIMD verification shard with repeated tokens for PTZ-LZ2 compression. ".repeat(8);
        assert!(add_shard_if_new(&dir, &mut st, "qwen_reason", "test", &body, true));
        save_vault_state(&dir, &mut st).unwrap();
        let orphan = corpus_dir(&dir).join("shard_deadbeef00000000.txt");
        fs::write(&orphan, b"orphan shard").unwrap();
        let (cnt, raw_b, comp_b) = super::compact_vault_corpus_to_vpk(&dir).unwrap();
        assert_eq!(cnt, 1);
        assert!(comp_b < raw_b, "expected VPK compression: raw={} comp={}", raw_b, comp_b);
        assert!(!orphan.exists(), "orphan loose shard must be cleaned during VPK compaction");
        let hits = retrieve_vault_rag_baltrit64(&dir, "hyperfocal conic ecstatica", Some("qwen_reason"), 1);
        assert!(!hits.is_empty() && hits[0].snippet.contains("Hyperfocal"));
        let batch = super::sample_training_batch(&dir, "qwen_reason", 2, 0);
        assert!(!batch.is_empty());
        // Verify best-of-3 codec helpers directly
        let sample = b"Asymmetric numeral systems rANS entropy coding and LZ77 compression for VPK shards.";
        let (magic, body) = super::encode_vpk_best(sample);
        assert!(matches!(magic, b"VLZ1" | b"VO1R" | b"VCR1" | b"VRW1"));
        let dec = if magic == b"VLZ1" {
            ptz_lz2_decode(&body, sample.len() + 64).unwrap()
        } else if magic == b"VO1R" {
            ptz_o1rans_decode(&body, sample.len() + 64).unwrap()
        } else if magic == b"VCR1" {
            ptz_crans_decode(&body, sample.len() + 64).unwrap()
        } else {
            body
        };
        assert_eq!(dec.as_slice(), sample);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sample_validation_batch_is_deterministic_and_anchor_disjoint() {
        let dir = std::env::temp_dir().join(format!("stackc_lm_val_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = load_vault_state(&dir);
        let anc_txt = "Protected anchor shard for qwen_reason conic ray verification.";
        let val_a = "Held-out shard alpha ecstatica tspline simd kernel audit.";
        let val_b = "Held-out shard beta hyperfocal glome shader render pass.";
        assert!(add_shard_if_new(&dir, &mut st, "qwen_reason", "test", anc_txt, true));
        assert!(add_shard_if_new(&dir, &mut st, "qwen_reason", "test", val_a, false));
        assert!(add_shard_if_new(&dir, &mut st, "qwen_reason", "test", val_b, false));
        save_vault_state(&dir, &mut st).unwrap();

        let b1 = super::sample_validation_batch(&dir, "qwen_reason", 2);
        let b2 = super::sample_validation_batch(&dir, "qwen_reason", 2);
        assert_eq!(b1.len(), 2);
        assert_eq!(b1[0].text, b2[0].text);
        assert_eq!(b1[1].text, b2[1].text);
        assert!(b1.iter().all(|s| !s.text.contains("Protected anchor shard")));
        let _ = fs::remove_dir_all(&dir);
    }
}
