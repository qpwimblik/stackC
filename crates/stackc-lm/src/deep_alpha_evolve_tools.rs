//! AlphaEvolve Loopback Desktop AI Client & Hidden `sc_top_runs` Tool Runner.
//!
//! Leaf submodule of `deep_alpha_evolve` (pure `std` + `deep_io`, zero external crates,
//! zero unchecked unwrap calls, zero dependency cycles):
//! - Loopback HTTP/JSON client (`127.0.0.1:11434`) for local Ollama (`rwkv7:3b` + `qwen2.5-coder:3b`/`7b`).
//! - Safe allowlisted `sc_top_runs.exe --prune --batch` runner with `CREATE_NO_WINDOW`.
//! - `SC_BATCH:` / `SC_VERIFY_BATCH:` tag parsing, telemetry bonus scoring, and safety gate.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use stackc::deep_io::{configure_hidden_command, read_text_lossy};
use crate::deep_rag::pack_context_for_rwkv_baltrit64;
pub use stackc::hf_vision;

pub const PROPOSALS_DIR_REL: &str = "target/alpha_evolve/proposals";
pub const DEFAULT_AI_ENDPOINT: &str = "127.0.0.1:11434";
pub const DEFAULT_FAST_MODEL: &str = "rwkv7:3b-bt6";
pub const DEFAULT_HEAVY_MODEL: &str = "inkling-2-mini:iq1";
pub const DEFAULT_RWKV_MODEL: &str = "rwkv7:3b-bt6";
pub const DEFAULT_INKLING_MODEL: &str = "inkling-2-mini:iq1";
pub const ALPHA_EVOLVE_SUBPROC_ENV: &str = "STACKC_ALPHA_EVOLVE_SUBPROC";
pub const SC_TOP_RUNS_BIN_ENV: &str = "STACKC_SC_TOP_RUNS_BIN";

#[derive(Clone, Debug, Default)]
pub struct ScBatchExecResult {
    pub executed: bool,
    pub exe_path: String,
    pub allowed_ops: Vec<String>,
    pub rejected_ops: Vec<String>,
    pub kept_ops: usize,
    pub pruned_ops: usize,
    pub err_count: usize,
    pub timed_out: bool,
    pub elapsed_ms: f64,
    pub lines: Vec<String>,
    pub compact_summary: String,
}

#[derive(Clone, Debug)]
pub struct DesktopAiStatus {
    pub reachable: bool,
    pub endpoint: String,
    pub provider: String,
    pub fast_model: String,
    pub heavy_model: String,
    pub rwkv_model: Option<String>,
    pub inkling_model: Option<String>,
    pub coop_active: bool,
    pub installed_models: Vec<String>,
    pub loaded_vram_models: Vec<(String, u64)>,
    pub detail: String,
}

/// Returns true if `name` identifies an RWKV linear-RNN model family.
pub fn is_rwkv_model_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("rwkv")
}

/// Returns true if `name` identifies a Thinking Machines Lab Inkling 2 Mini looped-MoE model.
pub fn is_inkling_model_name(name: &str) -> bool {
    name.to_ascii_lowercase().contains("inkling")
}

fn find_ascii_tag_ci(haystack: &str, start: usize, tag_lower: &[u8]) -> Option<usize> {
    let bytes = haystack.as_bytes();
    if tag_lower.is_empty() || bytes.len() < start + tag_lower.len() {
        return None;
    }
    for i in start..=(bytes.len() - tag_lower.len()) {
        if bytes[i..i + tag_lower.len()]
            .iter()
            .zip(tag_lower.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return Some(i);
        }
    }
    None
}

/// Removes `<think>...</think>` reasoning blocks (including unclosed truncated trailing
/// `<think>` spans) and collapses extra blank lines cleanly.
pub fn strip_think_blocks(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(open_idx) = find_ascii_tag_ci(raw, pos, b"<think>") else {
            cleaned.push_str(&raw[pos..]);
            break;
        };
        cleaned.push_str(&raw[pos..open_idx]);
        let after_open = open_idx + b"<think>".len();
        let Some(close_idx) = find_ascii_tag_ci(raw, after_open, b"</think>") else {
            break;
        };
        pos = close_idx + b"</think>".len();
    }
    let mut lines = Vec::new();
    let mut prev_blank = false;
    for ln in cleaned.trim().lines() {
        let blank = ln.trim().is_empty();
        if blank && prev_blank {
            continue;
        }
        lines.push(ln.trim_end());
        prev_blank = blank;
    }
    lines.join("\n").trim().to_string()
}

pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let mut pos = 0usize;
    while let Some(found) = json[pos..].find(&pat) {
        let after_key = pos + found + pat.len();
        let bytes = json.as_bytes();
        let mut idx = after_key;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || bytes[idx] != b':' {
            pos = after_key;
            continue;
        }
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || bytes[idx] != b'"' {
            pos = after_key;
            continue;
        }
        idx += 1;
        let mut out = String::new();
        while idx < bytes.len() {
            let b = bytes[idx];
            if b == b'\\' && idx + 1 < bytes.len() {
                idx += 1;
                match bytes[idx] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if idx + 4 < bytes.len() => {
                        if let Ok(hex) = std::str::from_utf8(&bytes[idx + 1..idx + 5]) {
                            if let Ok(code) = u32::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(code) {
                                    out.push(ch);
                                }
                            }
                        }
                        idx += 4;
                    }
                    other => out.push(other as char),
                }
                idx += 1;
                continue;
            }
            if b == b'"' {
                return Some(out);
            }
            let ch = json[idx..].chars().next()?;
            out.push(ch);
            idx += ch.len_utf8();
        }
        return None;
    }
    None
}

fn extract_all_model_names(json: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = json;
    while let Some(idx) = rest.find("\"name\"") {
        let slice = &rest[idx..];
        if let Some(val) = extract_json_string_field(slice, "name") {
            if !val.is_empty() && !names.iter().any(|x| x == &val) {
                names.push(val);
            }
        }
        rest = &rest[idx + 6..];
    }
    names
}

/// Parses Ollama `/api/ps` JSON into `(model_name, resident_vram_mb)` pairs.
pub fn parse_ollama_ps_vram_mb(json: &str) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(idx) = rest.find("\"name\"") {
        let slice = &rest[idx..];
        let next_pos = slice[6..].find("\"name\"").map(|p| p + 6).unwrap_or(slice.len());
        let block = &slice[..next_pos];
        if let Some(name) = extract_json_string_field(block, "name") {
            if !name.is_empty() {
                let vram_bytes = crate::deep_lm_tps::extract_json_u64_field(block, "size_vram").unwrap_or(0);
                let vram_mb = vram_bytes / (1024 * 1024);
                if !out.iter().any(|(n, _): &(String, u64)| n == &name) {
                    out.push((name, vram_mb));
                }
            }
        }
        rest = &slice[next_pos..];
        if rest.is_empty() {
            break;
        }
    }
    out
}

/// Fast non-blocking probe of Ollama `/api/ps` to measure currently resident GPU VRAM models.
pub fn probe_ollama_ps_vram() -> Vec<(String, u64)> {
    let req = format!(
        "GET /api/ps HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        DEFAULT_AI_ENDPOINT
    );
    match http_loopback_request(DEFAULT_AI_ENDPOINT, &req, 200, 1) {
        Ok(body) => parse_ollama_ps_vram_mb(&body),
        Err(_) => Vec::new(),
    }
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rem = raw;
    loop {
        let Some((size_line, after)) = rem.split_once("\r\n") else {
            break;
        };
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(hex_part, 16) else {
            return raw.to_string();
        };
        if chunk_len == 0 {
            break;
        }
        if after.len() < chunk_len {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..chunk_len]);
        let next_pos = (chunk_len + 2).min(after.len());
        rem = &after[next_pos..];
    }
    if out.is_empty() {
        raw.to_string()
    } else {
        out
    }
}

fn http_loopback_request(
    endpoint: &str,
    req: &str,
    connect_ms: u64,
    io_secs: u64,
) -> Result<String, String> {
    let addr: SocketAddr = endpoint
        .parse()
        .map_err(|_| format!("invalid_loopback_addr:{}", endpoint))?;
    if !addr.ip().is_loopback() {
        return Err("non_loopback_rejected".to_string());
    }
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(connect_ms))
        .map_err(|e| format!("ai_connect_err:{}", e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(io_secs.max(1))));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("ai_write_err:{}", e))?;

    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut total = 0usize;
    while total < 1024 * 1024 {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                total += n;
                if total >= 6 && raw.ends_with(b"0\r\n\r\n") {
                    break;
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if !raw.is_empty() {
                    break;
                }
                return Err(format!("ai_read_timeout:{}", e));
            }
            Err(e) => return Err(format!("ai_read_err:{}", e)),
        }
    }
    let text = String::from_utf8_lossy(&raw).into_owned();
    let Some((hdrs, body)) = text.split_once("\r\n\r\n") else {
        return Err("ai_malformed_http".to_string());
    };
    let status_ok = hdrs
        .lines()
        .next()
        .map(|l| l.contains(" 200 "))
        .unwrap_or(false);
    if !status_ok {
        return Err(format!(
            "ai_http_status:{}",
            hdrs.lines().next().unwrap_or("unknown")
        ));
    }
    if hdrs.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        Ok(decode_chunked_body(body))
    } else {
        Ok(body.to_string())
    }
}

fn select_best_models(installed: &[String]) -> (String, String, Option<String>, Option<String>) {
    let pick_other = |prefs: &[&str]| -> Option<String> {
        for p in prefs {
            if let Some(m) = installed.iter().find(|n| n.eq_ignore_ascii_case(p)) {
                return Some(m.clone());
            }
        }
        for p in prefs {
            let base = p.split(':').next().unwrap_or(p);
            if let Some(m) = installed.iter().find(|n| {
                !is_rwkv_model_name(n) && !is_inkling_model_name(n) && n.starts_with(base)
            }) {
                return Some(m.clone());
            }
        }
        installed
            .iter()
            .find(|n| !is_rwkv_model_name(n) && !is_inkling_model_name(n))
            .cloned()
    };
    let pick_tagged = |prefs: &[&str], pred: fn(&str) -> bool| -> Option<String> {
        for p in prefs {
            if let Some(m) = installed.iter().find(|n| n.eq_ignore_ascii_case(p)) {
                return Some(m.clone());
            }
        }
        for p in prefs {
            if let Some(m) = installed
                .iter()
                .find(|n| pred(n) && n.to_ascii_lowercase().contains(p))
            {
                return Some(m.clone());
            }
        }
        installed.iter().find(|n| pred(n)).cloned()
    };
    let rwkv = pick_tagged(
        &["rwkv7:3b", "rwkv7:2.9b", "rwkv-7", "rwkv7", "rwkv6:3b", "rwkv-6", "rwkv6", "rwkv"],
        is_rwkv_model_name,
    );
    let inkling = pick_tagged(
        &[
            "inkling-2-mini-cpu:latest",
            "inkling-2-mini-cpu",
            "inkling-2-mini:iq1",
            "ud-iq1_s",
            "ud-iq1",
            "inkling-2-mini:iq2",
            "ud-iq2",
            "inkling-2-mini:q2",
            "inkling-2-mini:latest",
            "inkling-2-mini",
            "inkling2",
            "inkling",
        ],
        is_inkling_model_name,
    );
    let fast = if inkling.is_some() {
        rwkv.clone()
            .or_else(|| {
                pick_other(&[
                    "qwen2.5-coder:3b",
                    "qwen2.5-coder:1.5b",
                    "qwen3:4b",
                    "llama3.2:3b",
                ])
            })
            .or_else(|| inkling.clone())
            .unwrap_or_else(|| DEFAULT_FAST_MODEL.to_string())
    } else {
        pick_other(&[
            "qwen2.5-coder:3b",
            "qwen2.5-coder:1.5b",
            "qwen3:4b",
            "llama3.2:3b",
        ])
        .or_else(|| rwkv.clone())
        .unwrap_or_else(|| DEFAULT_FAST_MODEL.to_string())
    };
    let heavy = inkling
        .clone()
        .or_else(|| {
            pick_other(&[
                "qwen2.5-coder:7b",
                "qwen2.5-coder:14b",
                "qwen2.5:7b",
                "qwen2.5-coder:3b",
            ])
        })
        .or_else(|| rwkv.clone())
        .unwrap_or_else(|| DEFAULT_HEAVY_MODEL.to_string());
    (fast, heavy, rwkv, inkling)
}

/// Probes the local loopback Ollama Desktop AI endpoint (`127.0.0.1:11434`).
/// Fast-fails cleanly inside offline sandboxes without blocking background cycles.
pub fn probe_desktop_ai() -> DesktopAiStatus {
    let req = format!(
        "GET /api/tags HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        DEFAULT_AI_ENDPOINT
    );
    let native_rwkv = crate::deep_rwkv7_cuda_graph::has_registered_rwkv7_native_hook();
    match http_loopback_request(DEFAULT_AI_ENDPOINT, &req, 350, 2) {
        Ok(body) => {
            let installed = extract_all_model_names(&body);
            let (mut fast_model, heavy_model, mut rwkv_model, inkling_model) =
                select_best_models(&installed);
            if native_rwkv {
                rwkv_model = Some(DEFAULT_RWKV_MODEL.to_string());
                fast_model = DEFAULT_FAST_MODEL.to_string();
            }
            let coop_active = rwkv_model.is_some() || inkling_model.is_some();
            let loaded_vram_models = probe_ollama_ps_vram();
            DesktopAiStatus {
                reachable: true,
                endpoint: DEFAULT_AI_ENDPOINT.to_string(),
                provider: if native_rwkv { "native_bt6+ollama".to_string() } else { "ollama_local".to_string() },
                fast_model,
                heavy_model,
                rwkv_model,
                inkling_model,
                coop_active,
                detail: format!(
                    "ok(models={},ps={},coop={},native_rwkv={})",
                    installed.len(),
                    loaded_vram_models.len(),
                    coop_active,
                    native_rwkv
                ),
                installed_models: installed,
                loaded_vram_models,
            }
        }
        Err(e) => DesktopAiStatus {
            reachable: native_rwkv,
            endpoint: DEFAULT_AI_ENDPOINT.to_string(),
            provider: if native_rwkv { "native_bt6".to_string() } else { "ollama_local".to_string() },
            fast_model: DEFAULT_FAST_MODEL.to_string(),
            heavy_model: DEFAULT_HEAVY_MODEL.to_string(),
            rwkv_model: if native_rwkv { Some(DEFAULT_RWKV_MODEL.to_string()) } else { None },
            inkling_model: None,
            coop_active: native_rwkv,
            installed_models: Vec::new(),
            loaded_vram_models: Vec::new(),
            detail: if native_rwkv { "native_bt6_online".to_string() } else { e },
        },
    }
}

/// Fits Ollama `num_ctx` tightly to prompt + output budget so KV cache never bloats 6 GB VRAM.
pub fn compute_auto_num_ctx(
    prompt_len: usize,
    num_predict: usize,
    rwkv: bool,
    explicit_ctx: usize,
) -> usize {
    let max_ctx = if rwkv { 8192 } else if explicit_ctx > 0 { 4096 } else { 3072 };
    if explicit_ctx > 0 {
        explicit_ctx.clamp(512, max_ctx)
    } else {
        let est = (prompt_len / 3).saturating_add(num_predict).saturating_add(256);
        est.next_power_of_two().clamp(1024, max_ctx)
    }
}

/// Canonical JSON Schema for strict Ollama grammar-constrained `sc_top_runs` batch planning.
pub const SC_PLAN_JSON_SCHEMA: &str = r#"{"type":"object","properties":{"ops":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":4},"rationale":{"type":"string"}},"required":["ops","rationale"]}"#;

/// Parses `"ops":[...]` and `"rationale":"..."` from structured JSON output, with `SC_BATCH:` fallback.
pub fn parse_json_ops_and_rationale(raw: &str) -> (Vec<String>, Option<String>) {
    let mut ops = Vec::new();
    if let Some(key_pos) = raw.find("\"ops\"") {
        let after = &raw[key_pos + 5..];
        if let Some(lb) = after.find('[') {
            let mut in_str = false;
            let mut esc = false;
            let mut cur = String::new();
            for ch in after[lb + 1..].chars() {
                if !in_str {
                    if ch == '"' {
                        in_str = true;
                        cur.clear();
                    } else if ch == ']' {
                        break;
                    }
                } else if esc {
                    match ch {
                        'n' => cur.push('\n'),
                        'r' => cur.push('\r'),
                        't' => cur.push('\t'),
                        _ => cur.push(ch),
                    }
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                    let tr = cur.trim();
                    if !tr.is_empty() && ops.len() < 8 {
                        ops.push(tr.to_string());
                    }
                } else {
                    cur.push(ch);
                }
            }
        }
    }
    if ops.is_empty() {
        ops = extract_tagged_batch_ops(raw, "SC_BATCH");
    }
    let rationale = extract_json_string_field(raw, "rationale")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    (ops, rationale)
}

/// Converts a router reasoning effort label (`low`/`medium`/`high`) to an Inkling effort float.
pub fn effort_label_to_float(label: &str) -> f32 {
    match label.trim().to_ascii_lowercase().as_str() {
        "high" => 0.8,
        "medium" => 0.4,
        "low" => 0.1,
        _ => 0.0,
    }
}

/// Explicitly asks Ollama to evict `model` from GPU VRAM / system RAM immediately (`keep_alive: 0`).
pub fn unload_ollama_model(model: &str) -> bool {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return false;
    }
    let payload = format!(
        "{{\"model\":\"{}\",\"prompt\":\"\",\"keep_alive\":0}}",
        escape_json_str(trimmed)
    );
    let req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        DEFAULT_AI_ENDPOINT,
        payload.len(),
        payload
    );
    http_loopback_request(DEFAULT_AI_ENDPOINT, &req, 250, 2).is_ok()
}

fn query_desktop_ai_impl(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    disable_think: bool,
    raw_mode: bool,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
) -> Result<String, String> {
    query_desktop_ai_full(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        disable_think,
        raw_mode,
        num_threads,
        num_gpu,
        num_batch,
        num_ctx,
        0.0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn query_desktop_ai_full(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    disable_think: bool,
    raw_mode: bool,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
    thinking_effort: f32,
    json_format: Option<&str>,
) -> Result<String, String> {
    let rwkv = is_rwkv_model_name(model);
    let inkling = is_inkling_model_name(model);
    let ka_trim = keep_alive.trim();
    let eff_effort = if disable_think { 0.0 } else { thinking_effort.clamp(0.0, 1.0) };
    let (eff_prompt, eff_raw) = if inkling && !raw_mode {
        let (fmt, _, _) =
            crate::deep_inkling_cpu_opt::format_inkling_prompt_with_immutable_prefix(
                prompt,
                eff_effort,
            );
        (fmt, true)
    } else {
        (prompt.to_string(), raw_mode)
    };
    if rwkv && json_format.is_none() {
        if let Some(resp) = crate::deep_rwkv7_cuda_graph::try_invoke_registered_rwkv7_native(
            &eff_prompt,
            num_predict,
            num_ctx,
        ) {
            if ka_trim == "0" || ka_trim == "0s" {
                let _ = crate::deep_rwkv7_cuda_graph::release_registered_rwkv7_gpu_slab();
            }
            return Ok(resp);
        }
        if crate::deep_rwkv7_cuda_graph::has_registered_rwkv7_native_hook() {
            return Err("native rwkv7:3b-bt6 unavailable (legacy Ollama rwkv7:3b retired)".to_string());
        }
    }
    if rwkv && json_format == Some("json") {
        if let Some(resp) = crate::deep_rwkv7_cuda_graph::try_invoke_registered_rwkv7_native_json(
            &eff_prompt,
            num_predict,
            num_ctx,
        ) {
            if ka_trim == "0" || ka_trim == "0s" {
                let _ = crate::deep_rwkv7_cuda_graph::release_registered_rwkv7_gpu_slab();
            }
            return Ok(resp);
        }
        if crate::deep_rwkv7_cuda_graph::has_registered_rwkv7_native_hook() {
            return Err("native rwkv7:3b-bt6 JSON unavailable (legacy Ollama rwkv7:3b retired)".to_string());
        }
    }
    if inkling && num_gpu != 0 {
        let _ = crate::deep_rwkv7_cuda_graph::release_registered_rwkv7_gpu_slab();
    }
    if inkling && num_gpu == 0 {
        let _ = crate::deep_inkling_cpu_opt::pin_ollama_cpu_runners_to_pcores_default();
        if let Some(resp) = crate::deep_inkling_sidecar::try_query_sidecar_if_running(
            &eff_prompt,
            num_predict,
            timeout_secs,
            json_format.is_some(),
        ) {
            return Ok(resp);
        }
    }
    let raw_clause = if eff_raw { "\"raw\":true," } else { "" };
    let think_clause = if disable_think && !eff_raw {
        "\"think\":false,"
    } else {
        ""
    };
    let format_clause = match json_format.map(str::trim) {
        Some("json") => "\"format\":\"json\",".to_string(),
        Some(schema) if schema.starts_with('{') => format!("\"format\":{},", schema),
        _ => String::new(),
    };
    let ka_json = if ka_trim == "0" || ka_trim == "0s" {
        "0".to_string()
    } else if ka_trim.is_empty() {
        if rwkv { "\"10m\"".to_string() } else { "\"3m\"".to_string() }
    } else {
        format!("\"{}\"", escape_json_str(ka_trim))
    };
    let temp = if rwkv { "0.35" } else { "0.25" };
    let rep_pen = if rwkv { "1.22" } else { "1.08" };
    let stop_clause = if rwkv {
        ",\"stop\":[\"\\n\\n\",\"User:\",\"<think>\"]"
    } else if inkling && json_format.is_none() {
        ",\"stop\":[\"<|end_message|>\",\"<|content_model_end_sampling|>\",\"<|message_user|>\"]"
    } else {
        ""
    };
    let gpu_clause = if num_gpu >= 0 {
        format!(
            ",\"num_gpu\":{},\"num_batch\":{}",
            num_gpu,
            num_batch.clamp(32, 1024)
        )
    } else {
        String::new()
    };
    let thr = if (0..99).contains(&num_gpu) {
        num_threads.clamp(2, 4)
    } else {
        num_threads.clamp(2, 8)
    };
    let ctx = compute_auto_num_ctx(eff_prompt.len(), num_predict, rwkv, num_ctx);
    let payload = format!(
        "{{\"model\":\"{}\",\"prompt\":\"{}\",\"stream\":false,{}{}{}\"keep_alive\":{},\"options\":{{\"num_predict\":{},\"num_ctx\":{},\"num_thread\":{},\"temperature\":{},\"repeat_penalty\":{}{}{}}}}}",
        escape_json_str(model),
        escape_json_str(&eff_prompt),
        raw_clause,
        think_clause,
        format_clause,
        ka_json,
        num_predict.clamp(48, 1200),
        ctx,
        thr,
        temp,
        rep_pen,
        stop_clause,
        gpu_clause
    );
    let req = format!(
        "POST /api/generate HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        DEFAULT_AI_ENDPOINT,
        payload.len(),
        payload
    );
    let t0 = Instant::now();
    let body = http_loopback_request(DEFAULT_AI_ENDPOINT, &req, 500, timeout_secs)?;
    let resp = extract_json_string_field(&body, "response")
        .map(|s| strip_think_blocks(&s))
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "ai_empty_response".to_string())?;
    let wall_secs = t0.elapsed().as_secs_f64().max(1e-4);
    let eval_tok = crate::deep_lm_tps::extract_json_u64_field(&body, "eval_count").unwrap_or(0);
    let eval_ns = crate::deep_lm_tps::extract_json_u64_field(&body, "eval_duration").unwrap_or(0);
    let (tok_count, dur_secs) = if eval_tok > 0 && eval_ns > 0 {
        (eval_tok, (eval_ns as f64) * 1e-9)
    } else {
        (((resp.len() + 3) / 4).max(1) as u64, wall_secs)
    };
    let tps_kind = if is_inkling_model_name(model) {
        crate::deep_lm_tps::LmTpsKind::Inkling2Mini
    } else if rwkv {
        crate::deep_lm_tps::LmTpsKind::Rwkv3B
    } else {
        crate::deep_lm_tps::LmTpsKind::Qwen
    };
    crate::deep_lm_tps::record_lm_tps_sample(tps_kind, model, tok_count, dur_secs, None);
    Ok(resp)
}

/// Hardware-, GPU-, and VRAM-budget-aware `/api/generate` call with explicit `num_ctx`.
pub fn query_desktop_ai_opt(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    raw_mode: bool,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
) -> Result<String, String> {
    query_desktop_ai_full(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        is_rwkv_model_name(model),
        raw_mode,
        num_threads,
        num_gpu,
        num_batch,
        num_ctx,
        0.0,
        None,
    )
}

/// Grammar-constrained structured JSON + dynamic thinking-effort variant of `query_desktop_ai_opt`.
#[allow(clippy::too_many_arguments)]
pub fn query_desktop_ai_structured(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
    thinking_effort: f32,
    json_format: Option<&str>,
) -> Result<String, String> {
    query_desktop_ai_full(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        is_rwkv_model_name(model),
        false,
        num_threads,
        num_gpu,
        num_batch,
        num_ctx,
        thinking_effort,
        json_format,
    )
}

/// Hardware- and GPU-aware loopback `/api/generate` call supporting explicit CPU thread count,
/// `num_gpu` CUDA/Vulkan layer count (`>=0`), and prompt `num_batch` sizing.
pub fn query_desktop_ai_hw(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    raw_mode: bool,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
) -> Result<String, String> {
    query_desktop_ai_opt(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        raw_mode,
        num_threads,
        num_gpu,
        num_batch,
        0,
    )
}

/// Hardware-tuned loopback `/api/generate` call supporting raw-anchored completion
/// and explicit CPU thread count (`num_threads`).
pub fn query_desktop_ai_tuned(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    raw_mode: bool,
    num_threads: usize,
) -> Result<String, String> {
    query_desktop_ai_hw(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        raw_mode,
        num_threads,
        -1,
        256,
    )
}

/// Queries a local Ollama model over loopback `/api/generate` with configurable
/// `keep_alive` retention, optional thinking suppression, and bounded output tokens.
pub fn query_desktop_ai_ex(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
    keep_alive: &str,
    disable_think: bool,
) -> Result<String, String> {
    query_desktop_ai_impl(
        model,
        prompt,
        num_predict,
        timeout_secs,
        keep_alive,
        disable_think,
        false,
        6,
        -1,
        256,
        0,
    )
}

/// Queries a local Ollama model over loopback `/api/generate` with bounded output tokens.
pub fn query_desktop_ai(
    model: &str,
    prompt: &str,
    num_predict: usize,
    timeout_secs: u64,
) -> Result<String, String> {
    query_desktop_ai_tuned(model, prompt, num_predict, timeout_secs, "3m", false, 6)
}

fn dedup_brief_lines(raw: &str) -> String {
    let mut kept: Vec<String> = Vec::new();
    let mut seen_norm: Vec<String> = Vec::new();
    for line in raw.lines() {
        let tr = line.trim();
        if tr.is_empty() || tr.starts_with("```") {
            continue;
        }
        let norm: String = tr
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if norm.len() < 4 || seen_norm.iter().any(|s| s == &norm) {
            continue;
        }
        seen_norm.push(norm);
        kept.push(tr.to_string());
        if kept.len() >= 5 {
            break;
        }
    }
    kept.join("\n").chars().take(420).collect()
}

/// Uses RWKV-3B's fast linear-time recurrent pass as Stage-1 raw prefix-anchored
/// context distiller & hypothesis generator before Qwen precision synthesis, using
/// short `keep_alive` when `heavy_followup` (e.g. 7B Qwen) follows on 16 GB RAM machines.
pub fn query_rwkv_assist_brief_res(
    ai: &DesktopAiStatus,
    task_role: &str,
    raw_context: &str,
    num_predict: usize,
    timeout_secs: u64,
    heavy_followup: bool,
) -> Result<(String, f64), String> {
    query_rwkv_assist_brief_threads(
        ai,
        task_role,
        raw_context,
        num_predict,
        timeout_secs,
        heavy_followup,
        6,
    )
}

/// GPU/VRAM/context-aware Stage-1 RWKV-3B context distiller & hypothesis generator.
/// Uses `keep_alive = "0"` when `heavy_followup` (e.g. 7B Qwen on 6 GB RTX 4050) follows
/// so RWKV vacates VRAM immediately, and `"3m"` for co-resident 3B execution.
pub fn query_rwkv_assist_brief_hw(
    ai: &DesktopAiStatus,
    task_role: &str,
    raw_context: &str,
    num_predict: usize,
    timeout_secs: u64,
    heavy_followup: bool,
    num_threads: usize,
    num_gpu: i32,
    num_batch: usize,
    num_ctx: usize,
) -> Result<(String, f64), String> {
    if !ai.reachable {
        return Err("ai_offline".to_string());
    }
    let model = ai
        .rwkv_model
        .as_deref()
        .ok_or_else(|| "rwkv_model_not_installed".to_string())?;
    let (clipped_ctx, _, _) = pack_context_for_rwkv_baltrit64(task_role, raw_context, 4800);
    let prompt = format!(
        "User: Distill this stackC telemetry for Qwen into 3 short technical lines (FOCUS, HYPOTHESIS, SC_HINT).\n\n\
         Role: {}\n{}\n\n\
         Assistant: <think>\n</think>\nFOCUS:",
        task_role, clipped_ctx
    );
    let keep_alive = if heavy_followup { "0" } else { "10m" };
    let eff_ctx = if num_ctx == 0 { 8192 } else { num_ctx.min(8192) };
    let t0 = Instant::now();
    let resp = query_desktop_ai_opt(
        model,
        &prompt,
        num_predict.clamp(48, 160),
        timeout_secs.clamp(6, 55),
        keep_alive,
        true,
        num_threads,
        num_gpu,
        num_batch,
        eff_ctx,
    )?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let combined = if resp.trim_start().to_ascii_uppercase().starts_with("FOCUS:") {
        resp
    } else {
        format!("FOCUS: {}", resp.trim_start())
    };
    let clean = dedup_brief_lines(&combined);
    let alnum_count = clean.chars().filter(|c| c.is_ascii_alphanumeric()).count();
    if alnum_count < 12 {
        Err("rwkv_empty_or_short_brief".to_string())
    } else {
        Ok((clean, elapsed_ms))
    }
}

/// Multi-prompt batched native RWKV-7 helper (zero Ollama overhead, single weight read per step).
pub fn query_rwkv_assist_batch_hw(prompts: &[String], max_tokens: usize) -> Option<Vec<String>> {
    if prompts.len() < 2 {
        return None;
    }
    crate::deep_rwkv7_cuda_graph::try_invoke_registered_rwkv7_batch_native(prompts, max_tokens.clamp(32, 256))
}

/// Thread-aware variant of `query_rwkv_assist_brief_res` for adaptive router control.
pub fn query_rwkv_assist_brief_threads(
    ai: &DesktopAiStatus,
    task_role: &str,
    raw_context: &str,
    num_predict: usize,
    timeout_secs: u64,
    heavy_followup: bool,
    num_threads: usize,
) -> Result<(String, f64), String> {
    query_rwkv_assist_brief_hw(
        ai,
        task_role,
        raw_context,
        num_predict,
        timeout_secs,
        heavy_followup,
        num_threads,
        -1,
        256,
        1536,
    )
}

/// Option-returning wrapper over `query_rwkv_assist_brief_res`.
pub fn query_rwkv_assist_brief(
    ai: &DesktopAiStatus,
    task_role: &str,
    raw_context: &str,
    num_predict: usize,
    timeout_secs: u64,
    heavy_followup: bool,
) -> Option<(String, f64)> {
    query_rwkv_assist_brief_res(
        ai,
        task_role,
        raw_context,
        num_predict,
        timeout_secs,
        heavy_followup,
    )
    .ok()
}

pub fn read_bounded_source_excerpt(ws: &Path, rel: &str, max_chars: usize) -> String {
    let p = ws.join(rel);
    let Some(txt) = read_text_lossy(&p) else {
        return format!("// target {} unavailable in workspace", rel);
    };
    let mut out = String::new();
    for (idx, line) in txt.lines().take(55).enumerate() {
        let piece = format!("L{}: {}\n", idx + 1, line);
        if out.len() + piece.len() > max_chars {
            break;
        }
        out.push_str(&piece);
    }
    out
}

pub fn resolve_sc_top_runs_exe(ws: &Path) -> Option<PathBuf> {
    if let Some(env_p) = std::env::var_os(SC_TOP_RUNS_BIN_ENV) {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let direct_candidates = [
        ws.join("sc_top_runs.exe"),
        ws.join("target").join("release").join("sc_top_runs.exe"),
        ws.join("target").join("debug").join("sc_top_runs.exe"),
        ws.join("sc_top_runs"),
        ws.join("target").join("release").join("sc_top_runs"),
        ws.join("target").join("debug").join("sc_top_runs"),
    ];
    for c in &direct_candidates {
        if c.is_file() {
            return Some(c.clone());
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        if let Some(dir) = cur.parent() {
            for rel in ["sc_top_runs.exe", "sc_top_runs"] {
                let sib = dir.join(rel);
                if sib.is_file() {
                    return Some(sib);
                }
            }
            if let Some(parent_dir) = dir.parent() {
                for rel in ["sc_top_runs.exe", "sc_top_runs"] {
                    let sib = parent_dir.join(rel);
                    if sib.is_file() {
                        return Some(sib);
                    }
                }
            }
        }
    }
    None
}

fn is_sc_op_explicitly_readonly_u(canon: &str) -> bool {
    canon.starts_with("u:deep(evolve_status")
        || canon.starts_with("u:deep(ai_status")
        || canon.starts_with("u:deep(status")
        || (canon.starts_with("u:deep(brains")
            && !canon.starts_with("u:deep(brains_train")
            && !canon.starts_with("u:deep(brains_evolve"))
        || canon.starts_with("u:deep(pipe)")
        || canon.starts_with("u:deep(pipe_status")
        || canon.starts_with("u:deep(pipe_next")
        || canon.starts_with("u:deep(rolling")
        || canon.starts_with("u:deep(prune_status")
        || canon.starts_with("u:evolve(status")
        || canon.starts_with("u:evolve(ai")
        || canon.starts_with("u:evolve(tools")
        || canon.starts_with("u:evolve(proposals")
        || canon.starts_with("u:evolve(probe")
        || canon.starts_with("u:evolve(demand")
        || canon.starts_with("u:evolve(prune_dry")
        || canon.starts_with("u:arch(status")
        || canon.starts_with("u:arch(monolith")
        || canon.starts_with("u:arch(dup")
        || canon.starts_with("u:arch(graph")
        || canon.starts_with("u:ai(status")
        || canon.starts_with("u:ai(route")
}

fn is_valid_y_subop(canon_rhs: &str) -> bool {
    let sp = canon_rhs.trim();
    if sp.is_empty() {
        return false;
    }
    if sp.contains("light_opt(oracle)") {
        return false;
    }
    let head = sp.split('(').next().unwrap_or("").trim();
    const VALID_Y_HEADS: [&str; 25] = [
        "ecstatica",
        "hfvision",
        "hfpart",
        "hfdyn",
        "hfsubdiv",
        "hftspline",
        "hfjoin",
        "hf_study",
        "glome",
        "light_opt",
        "altbt_opt",
        "poly4_opt",
        "multifocal",
        "curved",
        "tune",
        "bounds",
        "perf",
        "visual",
        "html_audit",
        "sync_audit",
        "poly_voice",
        "head_anim",
        "camctrl",
        "align",
        "file",
    ];
    VALID_Y_HEADS.iter().any(|h| *h == head) || sp.contains('=')
}

fn has_non_sc_file_ext(canon_rhs: &str) -> bool {
    let t = canon_rhs.trim().trim_matches('"');
    [".rs", ".md", ".txt", ".toml"]
        .iter()
        .any(|ext| t.ends_with(ext))
}

/// Filters AI-proposed or user-supplied `sc_top_runs` DSL ops through an explicit
/// read/eval allowlist while blocking mutating, recursive, and binary-exec ops.
pub fn sanitize_sc_batch_ops(raw_ops: &[String], max_ops: usize) -> (Vec<String>, Vec<String>) {
    let mut allowed = Vec::new();
    let mut rejected = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    for raw in raw_ops {
        let cleaned = raw.trim().trim_matches('`').trim_matches('"').trim();
        if cleaned.is_empty()
            || cleaned.len() > 280
            || cleaned.contains('\n')
            || cleaned.contains('\r')
            || cleaned.contains('<')
            || cleaned.contains('>')
            || cleaned.contains('|')
            || cleaned.contains("...")
        {
            if !cleaned.is_empty() {
                rejected.push(cleaned.chars().take(64).collect());
            }
            continue;
        }
        let canon = cleaned.to_ascii_lowercase();
        let blocked = if is_sc_op_explicitly_readonly_u(&canon) {
            false
        } else {
            [
                "a:exec",
                "k:add",
                "k:learn",
                "k:reset",
                "k:save",
                "u:evolve(run",
                "u:evolve(track",
                "u:evolve(roll",
                "u:evolve(prune)",
                "u:evolve(unprune",
                "u:alpha_evolve(run",
                "u:alpha_evolve(track",
                "u:alpha_evolve(roll",
                "u:deep(run",
                "u:deep(cycle",
                "u:deep(evolve",
                "u:deep(alpha_evolve",
                "u:deep(bug_hunt",
                "u:deep(bugs_scan",
                "u:deep(arch_scan",
                "u:deep(arch_audit",
                "u:deep(brains_train",
                "u:deep(brains_evolve",
                "u:deep(prune_",
                "u:deep(unprune_",
                "u:deep(work_update",
                "u:deep(work_add",
                "u:deep(work_pause",
                "u:deep(work_resume",
                "u:deep(work_remove",
                "u:deep(work_roll",
                "u:deep(work_reset",
                "u:deep(pipe_add",
                "u:deep(pipe_promote",
                "u:deep(pipe_train",
                "u:deep(neural_prune",
                "u:deep(neural_keep",
                "u:deep(neural_train",
                "u:deep(log",
                "u:ai(run",
                "u:ai(plan",
                "u:ai(batch",
                "u:ai(ask",
                "u:ai(explain",
                "u:coop(",
                "u:arch(scan",
                "u:arch(audit",
                "u:results(step",
                "u:results(seed",
                "u:results(reset",
                "u:results(harvest",
                "u:results(prune",
                "u:results(unprune",
                "u:campaign(step",
                "u:campaign(seed",
                "u:campaign(reset",
                "u:journal(update",
                "u:journal(record",
                "u:journal(append",
                "u:snap(",
            ]
            .iter()
            .any(|bad| canon.starts_with(bad))
        };
        if blocked {
            rejected.push(cleaned.to_string());
            continue;
        }

        let allowed_prefix = [
            "e:",
            "t:",
            "h:",
            "v:",
            "r:",
            "m:",
            "l:",
            "x:",
            "b:",
            "c:",
            "c3:",
            "q:",
            "o:",
            "w:",
            "n:",
            "d:",
            "g:",
            "z:",
            "y:",
            "p:",
            "s:",
            "k:list",
            "k:score",
            "a:inspect(",
            "a:audit(",
            "u:scan(",
            "u:plan(",
            "u:graph(",
            "u:sweep(",
            "u:arch(",
            "u:deep(",
            "u:hw(",
            "u:lm4(",
            "u:evolve(",
            "u:ai(",
            "u:eccentricity(",
            "u:journal(",
            "u:campaign(",
            "u:results(",
        ]
        .iter()
        .any(|p| canon.starts_with(p));
        if !allowed_prefix {
            rejected.push(cleaned.to_string());
            continue;
        }
        if let Some(y_rhs) = canon.strip_prefix("y:") {
            if !is_valid_y_subop(y_rhs) {
                rejected.push(cleaned.to_string());
                continue;
            }
        }
        if let Some(e_rhs) = canon.strip_prefix("e:") {
            if e_rhs.trim().is_empty() || e_rhs.contains('=') || e_rhs.contains(';') {
                rejected.push(cleaned.to_string());
                continue;
            }
        }
        for pfx in ["r:", "v:", "x:", "b:", "c:", "m:"] {
            if let Some(rhs) = canon.strip_prefix(pfx) {
                if has_non_sc_file_ext(rhs) {
                    rejected.push(cleaned.to_string());
                    continue;
                }
            }
        }
        if rejected.last().map(|r| r == cleaned).unwrap_or(false) {
            continue;
        }
        if seen.iter().any(|x| x == &canon) {
            continue;
        }
        seen.push(canon);
        allowed.push(cleaned.to_string());
        if allowed.len() >= max_ops.max(1) {
            break;
        }
    }
    (allowed, rejected)
}

pub fn sc_top_runs_ai_cheatsheet() -> &'static str {
    "sc_top_runs read/eval opcodes (separate with ';;'; NEVER pass .rs/.md/.txt files to R:/V:/X:/B:/C:/M: — those take .sc code only):\n\
     - E:<expr> | W:<bit_expr> | N:<poly_spec> | V:<sc_code> | R:<sc_code>\n\
     - M:<file.sc|dir> | L:<stdlib_mod|all> | X:<file.sc> | B:<file.sc> | C:<file.sc>\n\
     - Y:ecstatica(audit|models|models_profile) | Y:hfvision(audit|bench) | Y:hfpart(oracle|fiber) | Y:hfdyn(oracle) | Y:hfsubdiv(oracle) | Y:hftspline(dyn)\n\
     - Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55) | Y:altbt_opt(...) | Y:poly4_opt(...) | P:fractal|hyperfocal|bench | A:audit(all)\n\
     - U:arch(status|monoliths|dups|graph) | U:hw(audit|bench) | U:lm4(status|bench|harness|prompt,...) | U:scan(fast) | U:plan(budget=4,focus=all,mode=fast) | U:sweep(tile|fiber|hyperfocal|sae) | U:ai(status|route)"
}

pub fn build_track_sc_probe_ops(
    track_id: &str,
    domain: &str,
    targeted: bool,
    brain_dsl: Option<&str>,
) -> Vec<String> {
    let mut ops: Vec<String> = match domain {
        "ecstatica_real_gfx_phys" => {
            let mut v = vec![
                "Y:hfpart(oracle)".to_string(),
                "Y:hfdyn(oracle)".to_string(),
                "Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)".to_string(),
                "Y:ecstatica(audit)".to_string(),
            ];
            if targeted {
                v.push("Y:ecstatica(models)".to_string());
            }
            v
        }
        "arch_monolith_split" => vec![
            "U:arch(monoliths,top=4)".to_string(),
            "U:arch(graph,top=4)".to_string(),
            "U:plan(budget=4,focus=all,mode=fast)".to_string(),
        ],
        "arch_dup_boilerplate" => vec![
            "U:arch(dups,top=5)".to_string(),
            "U:scan(fast)".to_string(),
        ],
        "codebase_hw_conic_opt" => vec![
            "U:hw(audit)".to_string(),
            "U:arch(status)".to_string(),
            "U:deep(hf_conic)".to_string(),
            "Y:ecstatica(audit)".to_string(),
        ],
        "hf_vision_optics" => {
            let mut v = vec![
                "Y:hfvision(audit)".to_string(),
                "Y:ecstatica(audit)".to_string(),
                "Y:hftspline(dyn)".to_string(),
            ];
            if targeted {
                v.push("Y:hfvision(bench)".to_string());
            }
            v
        }
        _ => {
            let mut v = vec![
                "Y:ecstatica(audit)".to_string(),
                "Y:hftspline(dyn)".to_string(),
                if targeted {
                    "Y:ecstatica(models_profile)".to_string()
                } else {
                    "U:sweep(tile)".to_string()
                },
            ];
            if track_id == "evo_ecstatica_simd_tile_sched" && !targeted {
                v.push("U:deep(brains)".to_string());
            }
            v
        }
    };
    if let Some(bd) = brain_dsl {
        let (safe_bd, _) = sanitize_sc_batch_ops(&[bd.to_string()], 1);
        for op in safe_bd {
            if !ops.iter().any(|x| x.eq_ignore_ascii_case(&op)) {
                ops.push(op);
            }
        }
    }
    ops
}

fn parse_kv_usize(line: &str, key: &str) -> Option<usize> {
    let pat = format!("{}=", key);
    for seg in line.split('|') {
        if let Some(rest) = seg.strip_prefix(&pat) {
            if let Ok(v) = rest.trim().parse::<usize>() {
                return Some(v);
            }
        }
    }
    None
}

/// Runs an allowlisted batch of `sc_top_runs.exe` ops (optionally `--prune`) under
/// `STACKC_ALPHA_EVOLVE_SUBPROC=1` with `CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS`
/// so background calls never trigger daemon yield locks or flash console windows.
pub fn run_sc_top_runs_batch(
    ws: &Path,
    raw_ops: &[String],
    use_prune: bool,
    timeout_ms: u64,
) -> ScBatchExecResult {
    let t0 = Instant::now();
    let (allowed, rejected) = sanitize_sc_batch_ops(raw_ops, 6);
    if allowed.is_empty() {
        return ScBatchExecResult {
            executed: false,
            exe_path: String::new(),
            allowed_ops: allowed,
            rejected_ops: rejected,
            kept_ops: 0,
            pruned_ops: 0,
            err_count: 0,
            timed_out: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            lines: Vec::new(),
            compact_summary: "sc_batch=empty".to_string(),
        };
    }
    let Some(exe) = resolve_sc_top_runs_exe(ws) else {
        return ScBatchExecResult {
            executed: false,
            exe_path: String::new(),
            allowed_ops: allowed,
            rejected_ops: rejected,
            kept_ops: 0,
            pruned_ops: 0,
            err_count: 0,
            timed_out: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            lines: Vec::new(),
            compact_summary: "sc_batch=exe_not_found".to_string(),
        };
    };

    let joined = allowed.join(";; ");
    let mut cmd = Command::new(&exe);
    configure_hidden_command(&mut cmd, true);
    cmd.current_dir(ws)
        .env(ALPHA_EVOLVE_SUBPROC_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if use_prune {
        cmd.args(["--prune", "--batch", &joined]);
    } else {
        cmd.args(["--batch", &joined]);
    }

    let Ok(mut child) = cmd.spawn() else {
        return ScBatchExecResult {
            executed: false,
            exe_path: exe.to_string_lossy().into_owned(),
            allowed_ops: allowed,
            rejected_ops: rejected,
            kept_ops: 0,
            pruned_ops: 0,
            err_count: 1,
            timed_out: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            lines: Vec::new(),
            compact_summary: "sc_batch=spawn_err".to_string(),
        };
    };

    let reader_handle = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut raw = Vec::with_capacity(4096);
            let mut buf = [0u8; 2048];
            while raw.len() < 32_768 {
                match pipe.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let take = n.min(32_768 - raw.len());
                        raw.extend_from_slice(&buf[..take]);
                    }
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        })
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(500));
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                thread::sleep(Duration::from_millis(15));
            }
            Err(_) => break,
        }
    }

    let stdout_txt = reader_handle.and_then(|h| h.join().ok()).unwrap_or_default();

    let mut kept_ops = allowed.len();
    let mut pruned_ops = 0usize;
    let mut err_count = 0usize;
    let mut lines = Vec::new();
    let mut chars_used = 0usize;
    for raw_line in stdout_txt.lines() {
        let t = raw_line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with("0|U|DEEP_PRUNE|") {
            if let Some(k) = parse_kv_usize(t, "kept") {
                kept_ops = k;
            }
            if let Some(p) = parse_kv_usize(t, "pruned") {
                pruned_ops = p;
            }
        } else if t.contains("|ERR|") {
            err_count += 1;
        }
        if lines.len() < 14 && chars_used < 1800 {
            let clipped: String = t.chars().take(240).collect();
            chars_used += clipped.len();
            lines.push(clipped);
        }
    }

    let summary = format!(
        "kept={}|pruned={}|errs={}|timeout={}|ms={:.1}",
        kept_ops,
        pruned_ops,
        err_count,
        timed_out,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    ScBatchExecResult {
        executed: true,
        exe_path: exe.to_string_lossy().into_owned(),
        allowed_ops: allowed,
        rejected_ops: rejected,
        kept_ops,
        pruned_ops,
        err_count,
        timed_out,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        lines,
        compact_summary: summary,
    }
}

pub fn extract_tagged_batch_ops(text: &str, tag: &str) -> Vec<String> {
    let tag_upper = tag.trim().to_ascii_uppercase();
    let mut out = Vec::new();
    for line in text.lines() {
        let mut t = line.trim().trim_start_matches(['-', '*', '>', '`', ' ']);
        let rest_digits = t.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest_digits.len() < t.len()
            && (rest_digits.starts_with(')') || rest_digits.starts_with('.'))
        {
            t = rest_digits[1..].trim_start_matches([' ', '`']);
        }
        let upper = t.to_ascii_uppercase();
        if let Some(after_tag) = upper.strip_prefix(&tag_upper) {
            if after_tag.starts_with(':') || after_tag.starts_with('=') {
                let offset = tag_upper.len() + 1;
                let rhs = t[offset..].trim().trim_matches('`').trim();
                let parts: Vec<&str> = if rhs.contains(";;") {
                    rhs.split(";;").collect()
                } else {
                    rhs.split(';').collect()
                };
                for part in parts {
                    let op = part.trim().trim_matches('`').trim();
                    if !op.is_empty() {
                        out.push(op.to_string());
                    }
                }
            }
        }
    }
    out
}

pub fn list_recent_proposals(ws: &Path, limit: usize) -> Vec<String> {
    let dir = ws.join(PROPOSALS_DIR_REL);
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut items: Vec<(u64, String)> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("md") {
            let mtime = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                items.push((mtime, format!("{}/{}", PROPOSALS_DIR_REL, name)));
            }
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    items.into_iter().take(limit.max(1)).map(|(_, s)| s).collect()
}

pub fn extract_sc_probe_bonus(res: &ScBatchExecResult) -> f64 {
    if !res.executed {
        return 0.0;
    }
    if res.timed_out {
        return -1.0;
    }
    if res.err_count > 0 {
        return (-0.35 * (res.err_count as f64)).clamp(-1.8, 0.0);
    }
    if res.kept_ops == 0 && res.pruned_ops > 0 {
        return 0.65;
    }
    let joined = res.lines.join("\n");
    let mut sig = 0.0_f64;
    for marker in [
        "vis=[m:100,t:100]",
        "|Y|HFPART|",
        "|Y|HFDYN|",
        "|Y|LIGHT_OPT|",
        "|Y|ECSTATICA|",
        "|U|ARCH|OK|",
        "cycles=0",
        "|U|PLAN|",
        "|U|SCAN|",
    ] {
        if joined.contains(marker) {
            sig += 0.28;
        }
    }
    (0.65 + sig).clamp(0.0, 2.40)
}

pub fn proposal_passes_safety_gate(text: &str) -> bool {
    for forbidden in [
        "use tokio",
        "use reqwest",
        "use serde",
        "use rand",
        "use rayon",
    ] {
        if text.contains(forbidden) {
            return false;
        }
    }
    for line in text.lines() {
        let t = line.trim();
        if !t.starts_with("//") && t.contains(concat!(".un", "wrap()")) {
            return false;
        }
    }
    true
}

pub fn format_probe_section(label: &str, res: &ScBatchExecResult) -> String {
    if !res.executed {
        return format!("- {} not executed (`{}`)\n", label, res.compact_summary);
    }
    let mut out = format!(
        "- Summary: `{}` (`ops=[{}]`, `rejected=[{}]`)\n",
        res.compact_summary,
        res.allowed_ops.join(";; "),
        res.rejected_ops.join(", ")
    );
    if !res.lines.is_empty() {
        out.push_str("```text\n");
        for l in &res.lines {
            out.push_str(l);
            out.push('\n');
        }
        out.push_str("```\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        compute_auto_num_ctx, dedup_brief_lines, effort_label_to_float, is_rwkv_model_name,
        parse_json_ops_and_rationale, parse_ollama_ps_vram_mb, sanitize_sc_batch_ops,
        select_best_models, strip_think_blocks,
    };

    #[test]
    fn rwkv_model_selection_prefers_canonical_without_hijacking_qwen() {
        let installed = vec![
            "rwkv7:3b".to_string(),
            "inkling-2-mini:iq2".to_string(),
        ];
        let (fast, heavy, rwkv, inkling) = select_best_models(&installed);
        assert_eq!(fast, "rwkv7:3b");
        assert_eq!(heavy, "inkling-2-mini:iq2");
        assert_eq!(rwkv.as_deref(), Some("rwkv7:3b"));
        assert_eq!(inkling.as_deref(), Some("inkling-2-mini:iq2"));

        let both = vec![
            "rwkv7:3b".to_string(),
            "inkling-2-mini:iq2".to_string(),
            "inkling-2-mini:iq1".to_string(),
        ];
        let (_fb, hb, _rb, ib) = select_best_models(&both);
        assert_eq!(hb, "inkling-2-mini:iq1");
        assert_eq!(ib.as_deref(), Some("inkling-2-mini:iq1"));

        let legacy = vec!["qwen2.5-coder:3b".to_string(), "qwen2.5-coder:7b".to_string()];
        let (f2, h2, r2, i2) = select_best_models(&legacy);
        assert_eq!(f2, "qwen2.5-coder:3b");
        assert_eq!(h2, "qwen2.5-coder:7b");
        assert!(r2.is_none());
        assert!(i2.is_none());
        assert!(is_rwkv_model_name("hf.co/foo/RWKV7-G1l-2.9B:Q4_K_M"));
    }

    #[test]
    fn strip_think_blocks_removes_closed_and_unclosed_spans() {
        let s1 = "<think>internal reasoning</think>\nFOCUS: speedup\nHYPOTHESIS: simd";
        assert_eq!(strip_think_blocks(s1), "FOCUS: speedup\nHYPOTHESIS: simd");

        let s2 = "FOCUS: tile_cull\n<THINK>truncated reasoning without closing tag";
        assert_eq!(strip_think_blocks(s2), "FOCUS: tile_cull");

        let s3 = "Plain answer line 1\n\n\n\nPlain answer line 2";
        assert_eq!(strip_think_blocks(s3), "Plain answer line 1\n\nPlain answer line 2");
        assert_eq!(
            dedup_brief_lines("FOCUS: alpha\nfocus: alpha\nHYPOTHESIS: beta"),
            "FOCUS: alpha\nHYPOTHESIS: beta"
        );
    }

    #[test]
    fn sanitize_sc_batch_ops_rejects_hallucinated_and_non_sc_ops() {
        let raw = vec![
            "R:src/ecstatica_env.rs".to_string(),
            "Y:ray_bounding_cone_reject_simd".to_string(),
            "Y:light_opt(oracle)".to_string(),
            "U:ai(run, optimize everything)".to_string(),
            "U:sweep(hyperfocal|sae)".to_string(),
            "E:score=73.05|fov_gain=+1.35dB".to_string(),
            "E:score=73.05;fov_gain=+1.35dB".to_string(),
            "E:2+2*3".to_string(),
            "Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)".to_string(),
            "E:<expr> | W:<bit_expr>".to_string(),
            "Y:hftspline(dyn)".to_string(),
            "U:ai(status)".to_string(),
        ];
        let (allowed, rejected) = sanitize_sc_batch_ops(&raw, 6);
        assert_eq!(
            allowed,
            vec![
                "E:2+2*3",
                "Y:light_opt(rough=0.28,curv=0.45,g=0.72,e=1.24,f=1.55)",
                "Y:hftspline(dyn)",
                "U:ai(status)",
            ]
        );
        assert_eq!(rejected.len(), 8);
    }

    #[test]
    fn parse_ps_vram_and_auto_num_ctx_tight_for_6gb_gpu() {
        let ps_json = r#"{"models":[{"name":"rwkv7:3b","model":"rwkv7:3b","size":2147483648,"size_vram":2147483648},{"name":"qwen2.5-coder:3b","model":"qwen2.5-coder:3b","size":2254857830,"size_vram":2254857830}]}"#;
        let parsed = parse_ollama_ps_vram_mb(ps_json);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], ("rwkv7:3b".to_string(), 2048));
        assert_eq!(parsed[1], ("qwen2.5-coder:3b".to_string(), 2150));

        assert_eq!(compute_auto_num_ctx(300, 120, true, 0), 1024);
        assert_eq!(compute_auto_num_ctx(2400, 320, false, 0), 2048);
        assert_eq!(compute_auto_num_ctx(12000, 600, true, 0), 8192);
        assert_eq!(compute_auto_num_ctx(12000, 600, false, 0), 3072);
        assert_eq!(compute_auto_num_ctx(300, 120, true, 4096), 4096);
        assert_eq!(compute_auto_num_ctx(300, 120, false, 1536), 1536);
    }

    #[test]
    fn structured_json_ops_and_thinking_effort_helpers_work() {
        let raw = r#"{"ops":["Y:ecstatica(audit)","U:arch(monoliths,top=4)"],"rationale":"verify invariants"}"#;
        let (ops, rat) = parse_json_ops_and_rationale(raw);
        assert_eq!(ops, vec!["Y:ecstatica(audit)", "U:arch(monoliths,top=4)"]);
        assert_eq!(rat.as_deref(), Some("verify invariants"));
        assert!((effort_label_to_float("high") - 0.8).abs() < 1e-5);
        assert!((effort_label_to_float("low") - 0.1).abs() < 1e-5);
    }
}
