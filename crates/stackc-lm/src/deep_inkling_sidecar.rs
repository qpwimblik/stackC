//! Stages 6–9: Direct `llama-server.exe` CPU/Micro-VRAM Sidecar for `inkling-2-mini`.
//!
//! Acyclic leaf module (`fan_out = 6 <= 10`, `cycles = 0`, zero external crates, zero `.unwrap()`
//! outside `#[cfg(test)]`):
//! - **Stage 6**: Direct `llama-server.exe` sidecar (`127.0.0.1:11435`) unlocking split
//!   decode/prefill threading (`-t 4 -C 0x55 --cpu-strict 1` vs `-tb 10 -Cb 0xFFF`), spin-polling
//!   (`--poll 100 --prio 2`), stateful slot/SWA checkpointing (`--cache-ram 1024 --cache-reuse 128
//!   --swa-checkpoints 16 --slot-save-path`), native `ngram-cache` speculative decoding, and GBNF
//!   grammar enforcement.
//! - **Stage 7**: Runtime adaptive loop-depth override (`--override-kv inkling2_loop.loop.count=int:1|2|3`).
//! - **Stage 8**: Optional `--cpu-moe` (`-cmoe -ngl 99 -dev CUDA0`) micro-VRAM accelerator keeping
//!   the `6.6 GB` MoE experts in DDR4 RAM and pinning only the `~1.15 GB` non-MoE looped attention
//!   + head onto RTX 4050 GDDR6 while co-residing with GPU RWKV-7 + `4x256M` LM4.
//! - **Stage 9**: OS Large-Pages / Power-Plan hygiene audit + live GPU-Draft (`rwkv7:3b-bt6`) →
//!   CPU-Verify (`inkling-2-mini` sidecar) workflow pipeline.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use stackc::deep_hw::{probe_hardware, HardwareProfile};
use stackc::deep_io::configure_hidden_command;

use crate::deep_inkling_cpu_opt::{
    format_inkling_prompt_with_immutable_prefix, locate_inkling_llm_blob,
    pin_ollama_cpu_runners_to_pcores_default, run_inkling_cpu_opt_bench, INKLING_DYNAMIC_DELIM,
    INKLING_PCORE_MASK, INKLING_STATIC_SYSTEM_BASE,
};
use crate::deep_lm_tps::{record_lm_tps_sample, set_tps_workspace, LmTpsKind};
use crate::deep_rag::pack_context_for_inkling_baltrit64;
use crate::deep_rwkv7_cuda_graph::{
    has_registered_rwkv7_native_hook, try_invoke_registered_rwkv7_native,
};

// =============================================================================
// Constants & GBNF Grammar
// =============================================================================

pub const INKLING_SIDECAR_HOST: &str = "127.0.0.1";
pub const INKLING_SIDECAR_PORT: u16 = 11435;
pub const INKLING_DECODE_MASK: &str = "0x55";
pub const INKLING_PREFILL_MASK: &str = "0x0FF";

/// Strict GBNF grammar guaranteeing valid `sc_top_runs` plan JSON on token 1.
pub const INKLING_GBNF_SC_PLAN: &str = r#"root ::= "{\"ops\":[" op ("," op)* "],\"rationale\":\"" [^"\\\n]{4,120} "\"}"
op ::= "\"" [A-Za-z] ":" [A-Za-z0-9_(),=.:/ -]{2,64} "\""
"#;

/// Stage A GBNF grammar for 3-line corpus curation directives.
pub const INKLING_GBNF_CORPUS_DIR: &str = r#"root ::= "FOCUS: " line "\nSC_OP: " op "\nMERGE: alpha=" frac " sparsity=" frac "\n"
line ::= [^\n]{4,96}
op ::= [A-Za-z] ":" [A-Za-z0-9_(),=.:/ -]{2,64}
frac ::= "0." [0-9]{1,2}
"#;

/// Stage A persistent KV/SWA/ShortConv prefix checkpoint slots (3 domains).
pub const INKLING_SLOT_FILES: [&str; 3] = [
    "slot_alpha_evolve.bin",
    "slot_corpus_curate.bin",
    "slot_chat_coder.bin",
];

const INKLING_DOMAIN_CACHE_REL: &str = "target/deep_lm_vault/inkling_domain_cache.txt";
const INKLING_DOMAIN_CACHE_MAX_BYTES: usize = 65_536;
const INKLING_DOMAIN_CACHE_TTL_SECS: u64 = 86_400;
const INKLING_DOMAIN_CACHE_MIN_COS: f32 = 0.90;
const INKLING_SIDECAR_PID_REL: &str = "target/deep_lm_vault/inkling_sidecar.pid";
const INKLING_CRITIC_RLVR_REL: &str = "target/deep_lm_vault/inkling_critic_rlvr.txt";

// =============================================================================
// Compute Modes & Configuration (Stages 6, 7, 8)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SidecarComputeMode {
    /// Strict `0 MB` VRAM pure CPU execution (`-ngl 0 -dev none`).
    PureCpuZeroVram,
    /// Micro-VRAM accelerator (`-ngl 99 -cmoe -dev CUDA0`, `6.6 GB` MoE stays in CPU RAM).
    CpuMoeMicroVram,
    /// Stage B surgical `-ot` mode: only `output.weight` + 4 global attention layers on `CUDA0`.
    SurgicalMicroVram,
}

impl SidecarComputeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PureCpuZeroVram => "cpu_zero_vram",
            Self::CpuMoeMicroVram => "cmoe_micro_vram",
            Self::SurgicalMicroVram => "surgical_micro_vram",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SidecarConfig {
    pub model_blob: PathBuf,
    pub mode: SidecarComputeMode,
    pub loop_count: u8,
    pub port: u16,
    pub decode_threads: usize,
    pub decode_mask: String,
    pub prefill_threads: usize,
    pub prefill_mask: String,
    pub poll_level: u8,
    pub prio: i32,
    pub ctx_size: usize,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub cache_ram_mb: usize,
    pub ctx_checkpoints: usize,
    pub swa_checkpoints: usize,
    pub moe_cache_mib: usize,
    pub enable_ngram_spec: bool,
    pub spec_draft_n_max: usize,
    pub slot_save_dir: PathBuf,
    pub dynamic_ngram_path: PathBuf,
    pub static_ngram_path: PathBuf,
}

impl SidecarConfig {
    pub fn default_for(ws: &Path, model_blob: PathBuf, mode: SidecarComputeMode, loop_count: u8) -> Self {
        let vault = ws.join("target").join("deep_lm_vault");
        Self {
            model_blob,
            mode,
            loop_count: loop_count.clamp(2, 3),
            port: INKLING_SIDECAR_PORT,
            decode_threads: 4,
            decode_mask: INKLING_DECODE_MASK.to_string(),
            prefill_threads: 8,
            prefill_mask: INKLING_PREFILL_MASK.to_string(),
            poll_level: 50,
            prio: 2,
            ctx_size: 2048,
            batch_size: 512,
            ubatch_size: 512,
            cache_ram_mb: 1024,
            ctx_checkpoints: 16,
            swa_checkpoints: 16,
            moe_cache_mib: 0,
            enable_ngram_spec: false,
            spec_draft_n_max: 4,
            slot_save_dir: vault.join("inkling_slots"),
            dynamic_ngram_path: vault.join("inkling_ngram_dyn.bin"),
            static_ngram_path: vault.join("inkling_ngram_static.bin"),
        }
    }
}

/// Stage 7: selects valid runtime `inkling2_loop.loop.count` (`2`=fast triage, `3`=std/deep).
/// Note: `llama-server` rejects `loop.count=1` on `inkling2_loop` (`[6,18)` gate rank 64).
pub fn select_optimal_loop_count(complexity_tier: i8, interactive: bool, priority: u8) -> u8 {
    if complexity_tier < 0 && interactive && priority <= 6 {
        2
    } else {
        3
    }
}

/// Stage 8 + Stage B: selects `CpuMoeMicroVram` (`>= 4700 MB` free headroom, `4,553 MB` measured)
/// or `PureCpuZeroVram` (`0 MB` VRAM, `7.06–7.31 tok/s`).
/// Note: `SurgicalMicroVram` (`-ot`) pins only `460.94 MiB` of weights on `CUDA0`, but Ollama's
/// `llama-server` (`0.40.21`) pre-allocates a fixed `3,738 MiB` `CUDA0` compute buffer for
/// `inkling2_loop` (`3,825 MiB` total delta, `2.88–3.52 tok/s`), so it remains explicit opt-in via
/// `mode=surgical` for future `llama.cpp` builds that shrink the compute scratch buffer.
pub fn select_optimal_sidecar_mode(
    hw: &HardwareProfile,
    reserved_coexec_vram_mb: u64,
    force_zero_vram: bool,
) -> SidecarComputeMode {
    if force_zero_vram || !hw.gpu.cuda_ready {
        return SidecarComputeMode::PureCpuZeroVram;
    }
    let headroom = hw.gpu.nvidia_vram_free_mb.saturating_sub(reserved_coexec_vram_mb);
    if headroom >= 4700 {
        SidecarComputeMode::CpuMoeMicroVram
    } else {
        SidecarComputeMode::PureCpuZeroVram
    }
}

/// Discovers Ollama's installed `llama-server.exe`, `lib/ollama` dir, and `cuda_v12`/`cuda_v13` dir.
pub fn locate_llama_server_and_cuda_dir() -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    let mut candidates = Vec::new();
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local)
                .join("Programs")
                .join("Ollama")
                .join("lib")
                .join("ollama")
                .join("llama-server.exe"),
        );
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in path_var.split(';') {
            let p = Path::new(dir.trim()).join("llama-server.exe");
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    for exe in candidates {
        if exe.is_file() {
            let lib_dir = exe.parent().map(Path::to_path_buf)?;
            let cuda_v12 = lib_dir.join("cuda_v12");
            let cuda_v13 = lib_dir.join("cuda_v13");
            let cuda_dir = if cuda_v12.join("ggml-cuda.dll").is_file() {
                Some(cuda_v12)
            } else if cuda_v13.join("ggml-cuda.dll").is_file() {
                Some(cuda_v13)
            } else {
                None
            };
            return Some((exe, lib_dir, cuda_dir));
        }
    }
    None
}

/// Builds the full `llama-server.exe` command-line argument list for Stages 6, 7, and 8.
pub fn build_sidecar_args(cfg: &SidecarConfig) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        cfg.model_blob.to_string_lossy().into_owned(),
        "--host".to_string(),
        INKLING_SIDECAR_HOST.to_string(),
        "--port".to_string(),
        cfg.port.to_string(),
        "--no-webui".to_string(),
        "-np".to_string(),
        "1".to_string(),
        "-c".to_string(),
        cfg.ctx_size.to_string(),
        "-b".to_string(),
        cfg.batch_size.to_string(),
        "-ub".to_string(),
        cfg.ubatch_size.to_string(),
        "-fa".to_string(),
        "on".to_string(),
        "-ctk".to_string(),
        "q4_0".to_string(),
        "-ctv".to_string(),
        "q4_0".to_string(),
        "-t".to_string(),
        cfg.decode_threads.to_string(),
        "-C".to_string(),
        cfg.decode_mask.clone(),
        "--cpu-strict".to_string(),
        "1".to_string(),
        "-tb".to_string(),
        cfg.prefill_threads.to_string(),
        "-Cb".to_string(),
        cfg.prefill_mask.clone(),
        "--cpu-strict-batch".to_string(),
        "1".to_string(),
        "--poll".to_string(),
        cfg.poll_level.to_string(),
        "--prio".to_string(),
        cfg.prio.to_string(),
        "--cache-ram".to_string(),
        cfg.cache_ram_mb.to_string(),
        "--ctx-checkpoints".to_string(),
        cfg.ctx_checkpoints.to_string(),
        "--swa-checkpoints".to_string(),
        cfg.swa_checkpoints.to_string(),
        "--slot-save-path".to_string(),
        cfg.slot_save_dir.to_string_lossy().into_owned(),
    ];
    if cfg.enable_ngram_spec {
        args.push("--spec-type".to_string());
        args.push("ngram-cache".to_string());
        args.push("--spec-draft-n-max".to_string());
        args.push(cfg.spec_draft_n_max.to_string());
        args.push("-lcd".to_string());
        args.push(cfg.dynamic_ngram_path.to_string_lossy().into_owned());
        if cfg.static_ngram_path.is_file() {
            args.push("-lcs".to_string());
            args.push(cfg.static_ngram_path.to_string_lossy().into_owned());
        }
    } else {
        args.push("--spec-type".to_string());
        args.push("none".to_string());
    }
    if cfg.loop_count == 2 {
        args.push("--override-kv".to_string());
        args.push("inkling2_loop.loop.count=int:2".to_string());
    }
    match cfg.mode {
        SidecarComputeMode::PureCpuZeroVram => {
            args.push("-ngl".to_string());
            args.push("0".to_string());
            args.push("-dev".to_string());
            args.push("none".to_string());
        }
        SidecarComputeMode::CpuMoeMicroVram => {
            args.push("-ngl".to_string());
            args.push("99".to_string());
            args.push("-cmoe".to_string());
            args.push("--load-mode".to_string());
            args.push("none".to_string());
            args.push("-dev".to_string());
            args.push("CUDA0".to_string());
        }
        SidecarComputeMode::SurgicalMicroVram => {
            args.push("-ngl".to_string());
            args.push("99".to_string());
            args.push("-ot".to_string());
            args.push(
                "output\\.weight=CUDA0,blk\\.(5|11|17|23)\\.attn_.*=CUDA0,.*=CPU".to_string(),
            );
            args.push("--load-mode".to_string());
            args.push("none".to_string());
            args.push("-dev".to_string());
            args.push("CUDA0".to_string());
            if cfg.moe_cache_mib > 0 {
                args.push("--moe-cache-mib".to_string());
                args.push(cfg.moe_cache_mib.to_string());
            }
        }
    }
    args
}

// =============================================================================
// Minimal Self-Contained JSON + Loopback HTTP Client (Zero External Crates)
// =============================================================================

fn esc_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn parse_sidecar_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let (_, after) = body.split_once(&pat)?;
    let (_, quoted) = after.trim_start().strip_prefix(':')?.trim_start().split_once('"')?;
    let mut res = String::new();
    let mut esc = false;
    for ch in quoted.chars() {
        if esc {
            res.push(match ch {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                other => other,
            });
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == '"' {
            return Some(res);
        } else {
            res.push(ch);
        }
    }
    None
}

fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\"", key);
    let mut rest = json;
    while let Some(idx) = rest.find(&needle) {
        let mut s = rest[idx + needle.len()..].trim_start();
        if let Some(after_colon) = s.strip_prefix(':') {
            s = after_colon.trim_start();
            let end = s
                .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
                .unwrap_or(s.len());
            if end > 0 {
                if let Ok(v) = s[..end].parse::<f64>() {
                    return Some(v);
                }
            }
        }
        rest = &rest[idx + needle.len()..];
    }
    None
}

fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    extract_json_f64(json, key).and_then(|v| {
        if v.is_finite() && v >= 0.0 {
            Some(v.round() as u64)
        } else {
            None
        }
    })
}

fn sidecar_http_req(
    port: u16,
    req: &str,
    connect_ms: u64,
    io_secs: u64,
) -> Result<(u16, String), String> {
    let addr: SocketAddr = format!("{}:{}", INKLING_SIDECAR_HOST, port)
        .parse()
        .map_err(|e| format!("bad addr: {}", e))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(connect_ms))
        .map_err(|e| format!("connect {}: {}", port, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(io_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(io_secs)));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {}", e))?;
    let mut buf = Vec::with_capacity(8192);
    stream
        .read_to_end(&mut buf)
        .map_err(|e| format!("read: {}", e))?;
    let txt = String::from_utf8_lossy(&buf).into_owned();
    let (hdr, body) = txt.split_once("\r\n\r\n").unwrap_or((txt.as_str(), ""));
    let code = hdr
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((code, body.to_string()))
}

// =============================================================================
// Sidecar Process Lifecycle & API Calls
// =============================================================================

struct ChildKillGuard {
    child: Option<Child>,
}

impl ChildKillGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }
}

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Checks whether a `llama-server.exe` sidecar responds HTTP 200 on `/health`.
pub fn probe_sidecar_health(port: u16) -> bool {
    let req = format!(
        "GET /health HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\n\r\n",
        INKLING_SIDECAR_HOST, port
    );
    sidecar_http_req(port, &req, 120, 2)
        .map(|(code, _)| code == 200)
        .unwrap_or(false)
}

fn read_log_tail(log_path: &Path, max_chars: usize) -> String {
    let Ok(txt) = fs::read_to_string(log_path) else {
        return String::new();
    };
    let clean = txt.replace(['\r', '\n', '|'], " ");
    if clean.len() <= max_chars {
        clean
    } else {
        let mut cut = clean.len() - max_chars;
        while cut < clean.len() && !clean.is_char_boundary(cut) {
            cut += 1;
        }
        clean[cut..].to_string()
    }
}

/// Spawns `llama-server.exe` configured for Stages 6–8 and waits until `/health` returns 200.
pub fn start_inkling_sidecar(ws: &Path, cfg: &SidecarConfig) -> Result<(Child, PathBuf), String> {
    let (exe, lib_dir, cuda_dir) = locate_llama_server_and_cuda_dir()
        .ok_or_else(|| "Ollama llama-server.exe not found".to_string())?;
    if !cfg.model_blob.is_file() {
        return Err(format!("model blob missing: {}", cfg.model_blob.display()));
    }
    let _ = fs::create_dir_all(&cfg.slot_save_dir);
    if let Some(p) = cfg.dynamic_ngram_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let log_path = ws.join("target").join("deep_lm_vault").join("inkling_sidecar.log");
    let log_out = File::create(&log_path).map_err(|e| format!("create log: {}", e))?;
    let log_err = log_out.try_clone().map_err(|e| format!("clone log: {}", e))?;

    let mut cmd = Command::new(&exe);
    configure_hidden_command(&mut cmd, false);
    cmd.args(build_sidecar_args(cfg));
    // Crucial: llama-server discovers ggml-cuda.dll when CWD is cuda_v12.
    if matches!(
        cfg.mode,
        SidecarComputeMode::CpuMoeMicroVram | SidecarComputeMode::SurgicalMicroVram
    ) {
        if let Some(ref cdir) = cuda_dir {
            cmd.current_dir(cdir);
        } else {
            return Err(format!("cuda_v12/ggml-cuda.dll not found for {} mode", cfg.mode.as_str()));
        }
    } else {
        cmd.current_dir(&lib_dir);
    }
    let cur_path = std::env::var("PATH").unwrap_or_default();
    let new_path = if let Some(ref cdir) = cuda_dir {
        format!("{};{};{}", cdir.display(), lib_dir.display(), cur_path)
    } else {
        format!("{};{}", lib_dir.display(), cur_path)
    };
    cmd.env("PATH", new_path);
    cmd.stdout(Stdio::from(log_out)).stderr(Stdio::from(log_err));

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("spawn llama-server failed: {}", e))?;

    let deadline = Instant::now() + Duration::from_secs(75);
    while Instant::now() < deadline {
        if probe_sidecar_health(cfg.port) {
            return Ok((child, log_path));
        }
        if let Ok(Some(status)) = child.try_wait() {
            let tail = read_log_tail(&log_path, 400);
            return Err(format!("llama-server exited early ({}): {}", status, tail));
        }
        thread::sleep(Duration::from_millis(250));
    }
    let _ = child.kill();
    let _ = child.wait();
    let tail = read_log_tail(&log_path, 400);
    Err(format!("llama-server health timeout after 75s: {}", tail))
}

#[derive(Clone, Debug)]
pub struct SidecarCompletionResult {
    pub content: String,
    pub prompt_n: u64,
    pub cache_n: u64,
    pub prompt_ms: f64,
    pub predicted_n: u64,
    pub predicted_ms: f64,
    pub tok_s: f64,
    pub drafted_n: u64,
    pub drafted_accepted: u64,
}

/// Parses a `llama-server` `/completion` JSON response into `SidecarCompletionResult`.
pub fn parse_sidecar_completion_json(body: &str) -> Result<SidecarCompletionResult, String> {
    let content = parse_sidecar_str(body, "content").unwrap_or_default();
    let prompt_n = extract_json_u64(body, "prompt_n").unwrap_or(0);
    let cache_n = extract_json_u64(body, "cache_n")
        .or_else(|| extract_json_u64(body, "tokens_cached"))
        .unwrap_or(0);
    let prompt_ms = extract_json_f64(body, "prompt_ms").unwrap_or(0.0);
    let predicted_n = extract_json_u64(body, "predicted_n").unwrap_or(0);
    let predicted_ms = extract_json_f64(body, "predicted_ms").unwrap_or(0.0);
    let tok_s = extract_json_f64(body, "predicted_per_second").unwrap_or_else(|| {
        if predicted_n > 0 && predicted_ms > 0.0 {
            (predicted_n as f64) / (predicted_ms * 1e-3)
        } else {
            0.0
        }
    });
    let drafted_n = extract_json_u64(body, "draft_n").unwrap_or(0);
    let drafted_accepted = extract_json_u64(body, "draft_n_accepted").unwrap_or(0);
    Ok(SidecarCompletionResult {
        content,
        prompt_n,
        cache_n,
        prompt_ms,
        predicted_n,
        predicted_ms,
        tok_s,
        drafted_n,
        drafted_accepted,
    })
}

/// Sends a stateful `/completion` request to the running sidecar with slot reuse & optional GBNF.
#[allow(clippy::too_many_arguments)]
pub fn query_sidecar_completion(
    port: u16,
    prompt: &str,
    max_tokens: usize,
    temp: f32,
    grammar: Option<&str>,
    id_slot: i32,
    cache_prompt: bool,
    timeout_secs: u64,
) -> Result<SidecarCompletionResult, String> {
    let gram_clause = match grammar {
        Some(g) if !g.trim().is_empty() => format!(",\"grammar\":\"{}\"", esc_json(g)),
        _ => String::new(),
    };
    let payload = format!(
        "{{\"prompt\":\"{}\",\"n_predict\":{},\"temperature\":{:.2},\"cache_prompt\":{},\"id_slot\":{},\"stop\":[\"<|end_message|>\",\"<|content_model_end_sampling|>\",\"<|message_user|>\"]{}}}",
        esc_json(prompt),
        max_tokens.clamp(1, 1024),
        temp.clamp(0.0, 2.0),
        if cache_prompt { "true" } else { "false" },
        id_slot,
        gram_clause
    );
    let req = format!(
        "POST /completion HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        INKLING_SIDECAR_HOST,
        port,
        payload.len(),
        payload
    );
    let (code, body) = sidecar_http_req(port, &req, 400, timeout_secs)?;
    if code != 200 {
        return Err(format!("sidecar HTTP {}: {}", code, body.chars().take(200).collect::<String>()));
    }
    parse_sidecar_completion_json(&body)
}

/// Persists a slot's KV/SWA/ShortConv checkpoint to disk via `POST /slots/{id}?action=save`.
pub fn save_sidecar_slot(port: u16, slot_id: i32, filename: &str) -> Result<bool, String> {
    let payload = format!("{{\"filename\":\"{}\"}}", esc_json(filename));
    let req = format!(
        "POST /slots/{}?action=save HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        slot_id,
        INKLING_SIDECAR_HOST,
        port,
        payload.len(),
        payload
    );
    let (code, _) = sidecar_http_req(port, &req, 300, 15)?;
    Ok(code == 200)
}

/// Restores a previously saved slot checkpoint via `POST /slots/{id}?action=restore`.
pub fn restore_sidecar_slot(port: u16, slot_id: i32, filename: &str) -> Result<bool, String> {
    let payload = format!("{{\"filename\":\"{}\"}}", esc_json(filename));
    let req = format!(
        "POST /slots/{}?action=restore HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        slot_id,
        INKLING_SIDECAR_HOST,
        port,
        payload.len(),
        payload
    );
    let (code, _) = sidecar_http_req(port, &req, 300, 15)?;
    Ok(code == 200)
}

/// Fast-path hook used by `deep_alpha_evolve_tools`: routes CPU-only Inkling calls through the
/// direct `llama-server.exe` sidecar with Stage A streaming SSE TPS updates.
pub fn try_query_sidecar_if_running(
    prompt: &str,
    max_tokens: usize,
    timeout_secs: u64,
    use_sc_grammar: bool,
) -> Option<String> {
    if !probe_sidecar_health(INKLING_SIDECAR_PORT) {
        return None;
    }
    let gram = if use_sc_grammar {
        Some(INKLING_GBNF_SC_PLAN)
    } else {
        None
    };
    let res = query_sidecar_completion_streaming(
        INKLING_SIDECAR_PORT,
        prompt,
        max_tokens,
        0.2,
        gram,
        0,
        true,
        timeout_secs,
        "inkling-2-mini-sidecar",
    )
    .ok()?;
    let trimmed = res.content.trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Stage A: streaming SSE `/completion` call flushing `record_lm_tps_sample` every 16 tokens.
#[allow(clippy::too_many_arguments)]
pub fn query_sidecar_completion_streaming(
    port: u16,
    prompt: &str,
    max_tokens: usize,
    temp: f32,
    grammar: Option<&str>,
    id_slot: i32,
    cache_prompt: bool,
    timeout_secs: u64,
    tps_label: &str,
) -> Result<SidecarCompletionResult, String> {
    let gram_clause = match grammar {
        Some(g) if !g.trim().is_empty() => format!(",\"grammar\":\"{}\"", esc_json(g)),
        _ => String::new(),
    };
    let payload = format!(
        "{{\"prompt\":\"{}\",\"n_predict\":{},\"temperature\":{:.2},\"stream\":true,\"cache_prompt\":{},\"id_slot\":{},\"stop\":[\"<|end_message|>\",\"<|content_model_end_sampling|>\",\"<|message_user|>\"]{}}}",
        esc_json(prompt),
        max_tokens.clamp(1, 1024),
        temp.clamp(0.0, 2.0),
        if cache_prompt { "true" } else { "false" },
        id_slot,
        gram_clause
    );
    let req = format!(
        "POST /completion HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        INKLING_SIDECAR_HOST,
        port,
        payload.len(),
        payload
    );
    let addr: SocketAddr = format!("{}:{}", INKLING_SIDECAR_HOST, port)
        .parse()
        .map_err(|e| format!("bad addr: {}", e))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(400))
        .map_err(|e| format!("connect {}: {}", port, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(timeout_secs)));
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {}", e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let _ = reader.read_line(&mut status_line);
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    // Drain HTTP headers until blank line.
    loop {
        let mut hline = String::new();
        match reader.read_line(&mut hline) {
            Ok(0) => break,
            Ok(_) if hline == "\r\n" || hline == "\n" => break,
            Ok(_) => {}
            Err(e) => return Err(format!("hdr read: {}", e)),
        }
    }
    if code != 200 {
        return Err(format!("sidecar stream HTTP {}", code));
    }

    let mut content = String::new();
    let mut last_json = String::new();
    let mut total_chunks = 0u64;
    let mut pending_chunks = 0u64;
    let mut t_chunk = Instant::now();
    let t_start = t_chunk;
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let tr = line.trim();
                let Some(data) = tr.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    break;
                }
                if let Some(tok) = parse_sidecar_str(data, "content") {
                    if !tok.is_empty() {
                        content.push_str(&tok);
                        total_chunks += 1;
                        pending_chunks += 1;
                        if pending_chunks >= 16 {
                            let dt = t_chunk.elapsed().as_secs_f64().max(0.001);
                            record_lm_tps_sample(
                                LmTpsKind::Inkling2Mini,
                                tps_label,
                                pending_chunks,
                                dt,
                                None,
                            );
                            pending_chunks = 0;
                            t_chunk = Instant::now();
                        }
                    }
                }
                last_json.clear();
                last_json.push_str(data);
                if data.contains("\"stop\":true") || data.contains("\"stop\": true") {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    if pending_chunks > 0 {
        let dt = t_chunk.elapsed().as_secs_f64().max(0.001);
        record_lm_tps_sample(LmTpsKind::Inkling2Mini, tps_label, pending_chunks, dt, None);
    }
    let mut parsed = parse_sidecar_completion_json(&last_json).unwrap_or(SidecarCompletionResult {
        content: String::new(),
        prompt_n: 0,
        cache_n: 0,
        prompt_ms: 0.0,
        predicted_n: total_chunks,
        predicted_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        tok_s: 0.0,
        drafted_n: 0,
        drafted_accepted: 0,
    });
    parsed.content = content;
    if parsed.predicted_n == 0 && total_chunks > 0 {
        parsed.predicted_n = total_chunks;
    }
    if parsed.tok_s <= 0.0 && parsed.predicted_n > 0 && parsed.predicted_ms > 0.0 {
        parsed.tok_s = (parsed.predicted_n as f64) / (parsed.predicted_ms * 1e-3);
    }
    Ok(parsed)
}

/// Stage A: starts a managed background `llama-server.exe` on port `11435`, writes its PID file,
/// pins P-cores, and warms/saves any missing domain prefix checkpoint slots.
pub fn ensure_managed_sidecar_running(
    ws: &Path,
    hw: &HardwareProfile,
    force_zero_vram: bool,
) -> Result<SidecarComputeMode, String> {
    let mode = select_optimal_sidecar_mode(hw, 2600, force_zero_vram);
    if probe_sidecar_health(INKLING_SIDECAR_PORT) {
        return Ok(mode);
    }
    let blob = locate_inkling_llm_blob()
        .ok_or_else(|| "inkling llm blob missing".to_string())?;
    let cfg = SidecarConfig::default_for(ws, blob, mode, 3);
    let (child, _log_path) = start_inkling_sidecar(ws, &cfg)?;
    let pid_path = ws.join(INKLING_SIDECAR_PID_REL);
    if let Some(p) = pid_path.parent() {
        let _ = fs::create_dir_all(p);
    }
    if let Err(e) = fs::write(&pid_path, child.id().to_string()) {
        eprintln!("sidecar pid write failed: {}", e);
    }
    // Dropping `std::process::Child` detaches without killing the process.
    drop(child);
    let _ = pin_ollama_cpu_runners_to_pcores_default();

    let domain_prefixes = [
        ("alpha_evolve", "Track=alpha_evolve Rules: zero-unwrap Rust, fan_out<=10, std-only."),
        ("corpus_curate", "Track=corpus_curate Rules: emit FOCUS/SC_OP/MERGE directives only."),
        ("chat_coder", "Track=chat_coder Rules: concise verified Rust/HTML/StackC engineering."),
    ];
    for (slot_file, dom_note) in INKLING_SLOT_FILES.iter().zip(domain_prefixes.iter()) {
        let full_slot = cfg.slot_save_dir.join(slot_file);
        if !full_slot.is_file() {
            let prefix = format!(
                "<|message_system|><|content_text|>{} {} {}\nThinking effort level: 0.15<|end_message|>",
                INKLING_STATIC_SYSTEM_BASE, dom_note.0, dom_note.1
            );
            let _ = query_sidecar_completion(INKLING_SIDECAR_PORT, &prefix, 1, 0.15, None, 0, true, 60);
            let _ = save_sidecar_slot(INKLING_SIDECAR_PORT, 0, slot_file);
        }
    }
    Ok(mode)
}

/// Stage A: cleanly stops the managed sidecar recorded in `target/deep_lm_vault/inkling_sidecar.pid`.
pub fn stop_managed_sidecar(ws: &Path) -> bool {
    let pid_path = ws.join(INKLING_SIDECAR_PID_REL);
    let Ok(raw) = fs::read_to_string(&pid_path) else {
        return false;
    };
    let _ = fs::remove_file(&pid_path);
    let Ok(pid) = raw.trim().parse::<u32>() else {
        return false;
    };
    if pid == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        configure_hidden_command(&mut cmd, false);
        cmd.args(["/PID", &pid.to_string(), "/FI", "IMAGENAME eq llama-server.exe", "/F"]);
        return cmd.status().map(|s| s.success()).unwrap_or(false);
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
        false
    }
}

// =============================================================================
// Stage A: Domain-Scoped 64 KB Semantic Cache (No Global `ws_fp` Invalidation)
// =============================================================================

fn sidecar_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hash_str_64(s: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Computes a deterministic 64-bit sign sketch (BalTrit64-compatible SimHash) over word tokens.
pub fn compute_domain_query_sketch(domain: &str, query: &str) -> u64 {
    let mut acc = [0i32; 64];
    let dom_low = domain.trim().to_ascii_lowercase();
    let d_tag = hash_str_64(dom_low.as_bytes());
    for tok in query
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| t.len() >= 2)
    {
        let h = hash_str_64(tok.as_bytes()) ^ d_tag.rotate_left(17);
        for bit in 0..64 {
            if (h >> bit) & 1 == 1 {
                acc[bit] += 1;
            } else {
                acc[bit] -= 1;
            }
        }
    }
    let mut out = 0u64;
    for (bit, &v) in acc.iter().enumerate() {
        if v > 0 {
            out |= 1u64 << bit;
        }
    }
    out
}

fn sketch_cosine_approx(a: u64, b: u64) -> f32 {
    let diff = (a ^ b).count_ones() as f32;
    (1.0 - (diff / 64.0) * 2.0).clamp(-1.0, 1.0)
}

/// Stage A: looks up a cached response scoped strictly to `domain` (ignores unrelated edits).
pub fn lookup_domain_semantic_cache(
    ws: &Path,
    domain: &str,
    query: &str,
    now_ts: u64,
) -> Option<String> {
    let path = ws.join(INKLING_DOMAIN_CACHE_REL);
    let txt = fs::read_to_string(path).ok()?;
    let dom_norm = domain.trim().to_ascii_lowercase();
    let q_sketch = compute_domain_query_sketch(&dom_norm, query);
    let mut best: Option<(f32, String)> = None;
    for line in txt.lines() {
        let mut parts = line.splitn(4, '|');
        let (Some(d), Some(ts_s), Some(sk_s), Some(resp_esc)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if d != dom_norm {
            continue;
        }
        let Ok(ts) = ts_s.parse::<u64>() else {
            continue;
        };
        if now_ts.saturating_sub(ts) > INKLING_DOMAIN_CACHE_TTL_SECS {
            continue;
        }
        let Ok(sk) = u64::from_str_radix(sk_s, 16) else {
            continue;
        };
        let cos = sketch_cosine_approx(q_sketch, sk);
        if cos >= INKLING_DOMAIN_CACHE_MIN_COS && best.as_ref().map(|b| cos > b.0).unwrap_or(true) {
            best = Some((cos, resp_esc.replace("\\n", "\n").replace("\\|", "|")));
        }
    }
    best.map(|(_, r)| r)
}

/// Stage A: upserts a domain-scoped semantic cache entry, capped at 64 KB on disk.
pub fn upsert_domain_semantic_cache(
    ws: &Path,
    domain: &str,
    query: &str,
    response: &str,
    now_ts: u64,
) {
    let dom_norm = domain.trim().to_ascii_lowercase();
    if dom_norm.is_empty() || response.trim().is_empty() {
        return;
    }
    let path = ws.join(INKLING_DOMAIN_CACHE_REL);
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let sk = compute_domain_query_sketch(&dom_norm, query);
    let sk_hex = format!("{:016x}", sk);
    let resp_esc = response
        .trim()
        .replace('\r', "")
        .replace('\n', "\\n")
        .replace('|', "\\|");
    let new_line = format!("{}|{}|{}|{}", dom_norm, now_ts, sk_hex, resp_esc);
    let mut kept = Vec::new();
    if let Ok(old) = fs::read_to_string(&path) {
        for line in old.lines() {
            let mut parts = line.splitn(4, '|');
            let (Some(d), Some(ts_s), Some(old_sk), _) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if let Ok(ts) = ts_s.parse::<u64>() {
                if now_ts.saturating_sub(ts) > INKLING_DOMAIN_CACHE_TTL_SECS {
                    continue;
                }
            }
            if d == dom_norm && old_sk == sk_hex {
                continue;
            }
            kept.push(line.to_string());
        }
    }
    kept.push(new_line);
    let mut body = kept.join("\n");
    while body.len() > INKLING_DOMAIN_CACHE_MAX_BYTES && !kept.is_empty() {
        kept.remove(0);
        body = kept.join("\n");
    }
    if let Err(e) = fs::write(&path, body) {
        eprintln!("domain cache write failed: {}", e);
    }
}

// =============================================================================
// Stage 9: OS Memory/TLB Hygiene Audit & GPU-Draft -> CPU-Verify Pipeline
// =============================================================================

#[derive(Clone, Debug)]
pub struct OsCpuHygieneReport {
    pub large_pages_privilege: bool,
    pub power_scheme_name: String,
    pub is_high_perf: bool,
    pub stlb_reach_mb: u64,
}

/// Audits Windows Large-Pages (`SeLockMemoryPrivilege`) and active power scheme for MoE STLB reach.
pub fn audit_os_cpu_hygiene() -> OsCpuHygieneReport {
    let mut large_pages_privilege = false;
    let mut power_scheme_name = "unknown".to_string();
    #[cfg(windows)]
    {
        let mut pcmd = Command::new("whoami");
        configure_hidden_command(&mut pcmd, false);
        pcmd.arg("/priv");
        if let Ok(out) = pcmd.output() {
            let txt = String::from_utf8_lossy(&out.stdout);
            large_pages_privilege = txt
                .lines()
                .any(|l| l.contains("SeLockMemoryPrivilege") && l.contains("Enabled"));
        }
        let mut pw = Command::new("powercfg");
        configure_hidden_command(&mut pw, false);
        pw.arg("/getactivescheme");
        if let Ok(out) = pw.output() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let (Some(a), Some(b)) = (txt.rfind('('), txt.rfind(')')) {
                if b > a + 1 {
                    power_scheme_name = txt[a + 1..b].trim().to_string();
                }
            }
        }
    }
    let low = power_scheme_name.to_ascii_lowercase();
    let is_high_perf = low.contains("high") || low.contains("ultimate");
    let stlb_reach_mb = if large_pages_privilege { 4096 } else { 8 };
    OsCpuHygieneReport {
        large_pages_privilege,
        power_scheme_name,
        is_high_perf,
        stlb_reach_mb,
    }
}

#[derive(Clone, Debug)]
pub struct DualDraftVerifyReport {
    pub draft_source: String,
    pub draft_ms: f64,
    pub verify_source: String,
    pub verify_ms: f64,
    pub verified_text: String,
    pub workflow_speedup_x: f64,
}

/// Executes the Stage 9 "GPU RWKV-7 drafts in <150ms -> CPU Inkling single-pass critiques" pipeline.
pub fn run_gpu_draft_cpu_verify_pipeline(
    goal: &str,
    raw_context: &str,
    sidecar_port: u16,
    max_verify_tokens: usize,
) -> DualDraftVerifyReport {
    let (packed_ctx, _, _) = pack_context_for_inkling_baltrit64(goal, raw_context, 600);
    let t_d = Instant::now();
    let (draft_source, draft_text) = if has_registered_rwkv7_native_hook() {
        if let Some(d) = try_invoke_registered_rwkv7_native(
            &format!("Draft concise plan for: {}\n{}", goal, packed_ctx),
            64,
            1024,
        ) {
            ("gpu_rwkv7_native".to_string(), d)
        } else {
            ("baltrit64_fallback".to_string(), format!("Plan: {}", goal))
        }
    } else {
        (
            "baltrit64_local".to_string(),
            format!("Draft plan for {}: check invariants, keep fan_out<=10.", goal),
        )
    };
    let draft_ms = t_d.elapsed().as_secs_f64() * 1000.0;

    let t_v = Instant::now();
    let (verify_source, verified_text) = if probe_sidecar_health(sidecar_port) {
        let user_msg = format!(
            "{}{}\nContext:\n{}\nDraft:\n{}\nTask: Output OK or one-line fix only for {}.",
            INKLING_STATIC_SYSTEM_BASE, INKLING_DYNAMIC_DELIM, packed_ctx, draft_text, goal
        );
        let (fmt, _, _) = format_inkling_prompt_with_immutable_prefix(&user_msg, 0.15);
        match query_sidecar_completion(
            sidecar_port,
            &fmt,
            max_verify_tokens.clamp(8, 64),
            0.15,
            None,
            0,
            true,
            45,
        ) {
            Ok(r) => ("inkling_sidecar_critic".to_string(), r.content.trim().to_string()),
            Err(e) => ("sidecar_err".to_string(), e),
        }
    } else {
        ("sidecar_offline".to_string(), draft_text.clone())
    };
    let verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
    // Compare total wall time against 300-token pure-CPU baseline decode (~25,000 ms @ 12 tok/s).
    let total_ms = (draft_ms + verify_ms).max(1.0);
    let workflow_speedup_x = (25_000.0 / total_ms).clamp(0.1, 100.0);
    DualDraftVerifyReport {
        draft_source,
        draft_ms,
        verify_source,
        verify_ms,
        verified_text,
        workflow_speedup_x,
    }
}

// =============================================================================
// Stage C: Conformal GPU-Draft -> Oracle-Verify -> CPU-Inkling Diff-Critic
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CascadeVerifyOutcome {
    pub escalated_to_inkling: bool,
    pub draft_text: String,
    pub final_text: String,
    pub oracle_issues: Vec<String>,
    pub rlvr_logged: bool,
}

/// Deterministic zero-unwrap / zero-external-crate oracle check over a draft response.
pub fn oracle_check_cascade_draft(draft: &str) -> Vec<String> {
    let mut issues = Vec::new();
    if draft.trim().is_empty() {
        issues.push("empty_draft".to_string());
    }
    if draft.contains(".unwrap()") {
        issues.push("unwrap_call".to_string());
    }
    if draft.contains(".expect(") {
        issues.push("expect_call".to_string());
    }
    if draft.contains("extern crate ") {
        issues.push("extern_crate".to_string());
    }
    issues
}

fn append_critic_rlvr_pair(
    ws: &Path,
    domain: &str,
    goal: &str,
    rejected: &str,
    winner: &str,
) -> bool {
    let path = ws.join(INKLING_CRITIC_RLVR_REL);
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    let clean = |s: &str| {
        s.trim()
            .replace('\r', "")
            .replace('\n', "\\n")
            .replace('|', "\\|")
    };
    let line = format!(
        "RLVR|{}|{}|{}|{}|{}\n",
        sidecar_now_secs(),
        clean(domain),
        clean(goal),
        clean(winner),
        clean(rejected)
    );
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .is_ok()
}

/// Core testable conformal cascade: skips CPU Inkling when oracle reports zero issues.
pub fn run_conformal_cascade_with_draft(
    ws: &Path,
    domain: &str,
    goal: &str,
    draft_text: &str,
    max_critic_tokens: usize,
    critic_fn: impl FnOnce(&str, &[String], usize) -> Option<String>,
) -> CascadeVerifyOutcome {
    let oracle_issues = oracle_check_cascade_draft(draft_text);
    if oracle_issues.is_empty() {
        return CascadeVerifyOutcome {
            escalated_to_inkling: false,
            draft_text: draft_text.to_string(),
            final_text: draft_text.to_string(),
            oracle_issues,
            rlvr_logged: false,
        };
    }
    let critic_cap = max_critic_tokens.clamp(8, 64);
    let mut final_text = draft_text.to_string();
    let mut rlvr_logged = false;
    if let Some(fix) = critic_fn(draft_text, &oracle_issues, critic_cap) {
        let trimmed = fix.trim();
        if !trimmed.is_empty() && trimmed != draft_text.trim() {
            rlvr_logged = append_critic_rlvr_pair(ws, domain, goal, draft_text, trimmed);
            final_text = trimmed.to_string();
        }
    }
    CascadeVerifyOutcome {
        escalated_to_inkling: true,
        draft_text: draft_text.to_string(),
        final_text,
        oracle_issues,
        rlvr_logged,
    }
}

/// Stage C: GPU `rwkv7:3b-bt6` drafts -> oracle checks -> escalates only failures to 64-token
/// CPU Inkling diff-critic and logs contrastive `(win, rej)` pairs for Gate G6 RLVR training.
pub fn run_conformal_rwkv_draft_inkling_critic(
    ws: &Path,
    domain: &str,
    goal: &str,
    context: &str,
    max_critic_tokens: usize,
) -> CascadeVerifyOutcome {
    let (packed_ctx, _, _) = pack_context_for_inkling_baltrit64(goal, context, 500);
    let draft = if has_registered_rwkv7_native_hook() {
        try_invoke_registered_rwkv7_native(
            &format!("Domain={} Goal={}\n{}\nDraft minimal safe Rust/SC fix.", domain, goal, packed_ctx),
            96,
            1024,
        )
        .unwrap_or_else(|| format!("Plan({}): keep fan_out<=10 and zero unchecked unwraps.", goal))
    } else {
        format!("Plan({}): keep fan_out<=10 and zero unchecked unwraps.", goal)
    };
    run_conformal_cascade_with_draft(
        ws,
        domain,
        goal,
        &draft,
        max_critic_tokens,
        |bad_draft, issues, cap| {
            let now_ts = sidecar_now_secs();
            if let Some(cached) = lookup_domain_semantic_cache(ws, domain, goal, now_ts) {
                return Some(cached);
            }
            if !probe_sidecar_health(INKLING_SIDECAR_PORT) {
                return None;
            }
            let prompt = format!(
                "{}{}\nDomain={} Issues=[{}]\nBadDraft:\n{}\nOutput concise fixed diff only (no unwrap/expect).",
                INKLING_STATIC_SYSTEM_BASE,
                INKLING_DYNAMIC_DELIM,
                domain,
                issues.join(","),
                bad_draft
            );
            let (fmt, _, _) = format_inkling_prompt_with_immutable_prefix(&prompt, 0.15);
            let resp = query_sidecar_completion_streaming(
                INKLING_SIDECAR_PORT,
                &fmt,
                cap,
                0.15,
                None,
                0,
                true,
                45,
                "inkling-2-mini-critic",
            )
            .ok()?;
            let trimmed = resp.content.trim().to_string();
            if !trimmed.is_empty() {
                upsert_domain_semantic_cache(ws, domain, goal, &trimmed, now_ts);
                Some(trimmed)
            } else {
                None
            }
        },
    )
}

// =============================================================================
// CLI Dispatcher (`U:lm4(inkling_sidecar*)`)
// =============================================================================

fn parse_live_args(arg_raw: &str) -> (SidecarComputeMode, u8, bool, usize) {
    let low = arg_raw.to_ascii_lowercase();
    let mode = if low.contains("mode=surgical") || low.contains("surgical") {
        SidecarComputeMode::SurgicalMicroVram
    } else if low.contains("mode=cmoe") || low.contains("cmoe") {
        SidecarComputeMode::CpuMoeMicroVram
    } else {
        SidecarComputeMode::PureCpuZeroVram
    };
    let loops = if low.contains("loops=2") || low.contains("loops=1") {
        2
    } else {
        3
    };
    let spec_ngram = low.contains("spec=ngram");
    let moe_cache_mib = if low.contains("moecache=512") {
        512
    } else if low.contains("moecache=256") {
        256
    } else {
        0
    };
    (mode, loops, spec_ngram, moe_cache_mib)
}

/// CLI handler for `U:lm4(inkling_sidecar)`, `U:lm4(inkling_sidecar_bench)`, and `U:lm4(inkling_sidecar_live)`.
pub fn dispatch_inkling_sidecar_cli(
    ws: &Path,
    idx: usize,
    cmd: &str,
    arg_raw: &str,
) -> (bool, String) {
    if matches!(cmd, "inkling_native" | "inkling_native_pack" | "inkling_native_bench") {
        return crate::deep_inkling_native::dispatch_inkling_native_cli(ws, idx, cmd, arg_raw);
    }
    if cmd == "inkling_sidecar_live" {
        let (mode, loops, spec_ngram, moe_cache_mib) = parse_live_args(arg_raw);
        let Some(blob) = locate_inkling_llm_blob() else {
            return (true, format!("{}|U|INKLING_SIDECAR_LIVE|ERR|llm_blob_missing", idx));
        };
        let port = if probe_sidecar_health(INKLING_SIDECAR_PORT) {
            INKLING_SIDECAR_PORT + 1
        } else {
            INKLING_SIDECAR_PORT
        };
        let mut cfg = SidecarConfig::default_for(ws, blob, mode, loops);
        cfg.port = port;
        cfg.enable_ngram_spec = spec_ngram;
        cfg.moe_cache_mib = moe_cache_mib;
        let hw_before = probe_hardware(75, 45);
        let (child, _log_path) = match start_inkling_sidecar(ws, &cfg) {
            Ok(v) => v,
            Err(e) => {
                return (
                    true,
                    format!(
                        "{}|U|INKLING_SIDECAR_LIVE|ERR|mode={}|loops={}|{}",
                        idx,
                        mode.as_str(),
                        loops,
                        e.replace(['\r', '\n', '|'], " ")
                    ),
                );
            }
        };
        let _guard = ChildKillGuard::new(child);
        let _ = pin_ollama_cpu_runners_to_pcores_default();
        let hw_loaded = probe_hardware(75, 45);
        let vram_delta_mb = hw_before
            .gpu
            .nvidia_vram_free_mb
            .saturating_sub(hw_loaded.gpu.nvidia_vram_free_mb);

        let sys_prefix = format!(
            "<|message_system|><|content_text|>{} Always verify AVX2 SIMD parity, zero-unwrap Rust, fan_out<=10, and atomic backups.\nThinking effort level: 0.15<|end_message|>",
            INKLING_STATIC_SYSTEM_BASE
        );
        // Warmup call places an SWA+ShortConv checkpoint cleanly at the end of `sys_prefix`.
        let r_warm = query_sidecar_completion(port, &sys_prefix, 1, 0.15, None, 0, true, 90);
        let warm_pms = r_warm.as_ref().map(|w| w.prompt_ms).unwrap_or(0.0);
        let p1 = format!(
            "{}<|message_user|><|content_text|>Reply concisely: what is 2+2?<|end_message|><|message_model|><|content_text|>",
            sys_prefix
        );
        let p2 = format!(
            "{}<|message_user|><|content_text|>Reply concisely: what is 3+5?<|end_message|><|message_model|><|content_text|>",
            sys_prefix
        );
        let r1 = query_sidecar_completion(port, &p1, 16, 0.15, None, 0, true, 90);
        let r2 = query_sidecar_completion(port, &p2, 16, 0.15, None, 0, true, 90);
        let slot_ok = save_sidecar_slot(port, 0, "stackc_sys_slot.bin").unwrap_or(false);
        return match (r1, r2) {
            (Ok(a), Ok(b)) => {
                set_tps_workspace(ws);
                let tps_lbl = match mode {
                    SidecarComputeMode::CpuMoeMicroVram => "inkling-2-mini-cmoe",
                    SidecarComputeMode::SurgicalMicroVram => "inkling-2-mini-surg",
                    SidecarComputeMode::PureCpuZeroVram => "inkling-2-mini-cpu",
                };
                if a.predicted_n > 0 && a.predicted_ms > 0.0 {
                    record_lm_tps_sample(
                        LmTpsKind::Inkling2Mini,
                        tps_lbl,
                        a.predicted_n,
                        a.predicted_ms * 1e-3,
                        None,
                    );
                }
                if b.predicted_n > 0 && b.predicted_ms > 0.0 {
                    record_lm_tps_sample(
                        LmTpsKind::Inkling2Mini,
                        tps_lbl,
                        b.predicted_n,
                        b.predicted_ms * 1e-3,
                        None,
                    );
                }
                let c1 = a.content.replace(['\r', '\n', '|'], " ");
                let c2 = b.content.replace(['\r', '\n', '|'], " ");
                (
                    false,
                    format!(
                        "{}|U|INKLING_SIDECAR_LIVE|OK|mode={}|loops={}|spec={}|moecache={}|vram_delta_mb={}|warm_pms={:.1}|t1_pn={}|t1_cache={}|t1_pms={:.1}|t1_tok_s={:.2}|t1_resp={}|t2_pn={}|t2_cache={}|t2_pms={:.1}|t2_tok_s={:.2}|t2_resp={}|slot_saved={}",
                        idx,
                        mode.as_str(),
                        loops,
                        if spec_ngram { "ngram" } else { "none" },
                        moe_cache_mib,
                        vram_delta_mb,
                        warm_pms,
                        a.prompt_n,
                        a.cache_n,
                        a.prompt_ms,
                        a.tok_s,
                        c1.trim(),
                        b.prompt_n,
                        b.cache_n,
                        b.prompt_ms,
                        b.tok_s,
                        c2.trim(),
                        slot_ok
                    ),
                )
            }
            (Err(e), _) | (_, Err(e)) => (
                true,
                format!(
                    "{}|U|INKLING_SIDECAR_LIVE|ERR|mode={}|loops={}|{}",
                    idx,
                    mode.as_str(),
                    loops,
                    e.replace(['\r', '\n', '|'], " ")
                ),
            ),
        };
    }

    let hw = probe_hardware(75, 45);
    let has_exe = locate_llama_server_and_cuda_dir();
    let has_cuda = has_exe.as_ref().and_then(|v| v.2.as_ref()).is_some();
    let hyg = audit_os_cpu_hygiene();
    let rec_mode = select_optimal_sidecar_mode(&hw, 2600, false);
    let running = probe_sidecar_health(INKLING_SIDECAR_PORT);
    let cpu_rep = run_inkling_cpu_opt_bench(ws);
    (
        false,
        format!(
            "{}|U|INKLING_SIDECAR|OK|exe={}|cuda_dll={}|running={}|rec_mode={}|pcore_mask=0x{:x}|large_pages={}|stlb_mb={}|power={}|high_perf={}|kernel={}|bt2r_gbps={:.2}|bt2r_gops={:.1}|simd_x={:.2}x|parity_err={:.2e}",
            idx,
            has_exe.is_some(),
            has_cuda,
            running,
            rec_mode.as_str(),
            INKLING_PCORE_MASK,
            hyg.large_pages_privilege,
            hyg.stlb_reach_mb,
            hyg.power_scheme_name.replace(['\r', '\n', '|'], " "),
            hyg.is_high_perf,
            cpu_rep.kernel_label,
            cpu_rep.bt2r_gbps,
            cpu_rep.bt2r_gops,
            cpu_rep.simd_speedup_x,
            cpu_rep.max_parity_err
        ),
    )
}

// =============================================================================
// Unit Tests (Stages 6, 7, 8, 9)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::GpuHardwareInfo;

    fn mock_hw_sidecar(cuda_ready: bool, vram_free_mb: u64) -> HardwareProfile {
        HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".to_string(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2+avxvnni+gfni".to_string(),
            gpu: GpuHardwareInfo {
                nvidia_detected: true,
                cuda_ready,
                nvidia_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
                nvidia_driver: "32.0.16.2140".to_string(),
                nvidia_sm: "8.9".to_string(),
                nvidia_sm_count: 20,
                nvidia_vram_total_mb: 6141,
                nvidia_vram_free_mb: vram_free_mb,
                nvidia_temp_c: 48,
                nvidia_util_pct: 5,
                nvidia_state: "CUDA_ACTIVE".to_string(),
                igpu_name: "Intel(R) UHD Graphics".to_string(),
                vulkan_present: true,
            },
            on_ac_power: true,
            battery_pct: 100,
            cpu_busy_pct: 10.0,
            user_idle_secs: 120,
            ac_idle_boost: true,
            ram_used_pct: 55,
            ram_avail_mb: 6400,
            ram_total_mb: 16384,
            target_threads: 4,
            duty_cycle_pct: 100,
            priority_class: 0,
            paused_low_battery: false,
        }
    }

    #[test]
    fn stage6_sidecar_args_pure_cpu_split_threads_poll_slot_ngram_and_gbnf() {
        let mut cfg = SidecarConfig::default_for(
            Path::new("C:\\ws"),
            PathBuf::from("C:\\blobs\\main.gguf"),
            SidecarComputeMode::PureCpuZeroVram,
            3,
        );
        let args = build_sidecar_args(&cfg);
        assert!(args.windows(2).any(|w| w == ["-t", "4"]));
        assert!(args.windows(2).any(|w| w == ["-C", "0x55"]));
        assert!(args.windows(2).any(|w| w == ["-tb", "8"]));
        assert!(args.windows(2).any(|w| w == ["-Cb", "0x0FF"]));
        assert!(args.windows(2).any(|w| w == ["--poll", "50"]));
        assert!(args.windows(2).any(|w| w == ["--prio", "2"]));
        assert!(args.windows(2).any(|w| w == ["--ctx-checkpoints", "16"]));
        assert!(args.windows(2).any(|w| w == ["--spec-type", "none"]));
        assert!(!args.iter().any(|a| a == "--cache-reuse"));
        assert!(args.windows(2).any(|w| w == ["-ngl", "0"]));
        assert!(args.windows(2).any(|w| w == ["-dev", "none"]));
        assert!(INKLING_GBNF_SC_PLAN.contains("rationale"));

        cfg.enable_ngram_spec = true;
        let args_spec = build_sidecar_args(&cfg);
        assert!(args_spec.windows(2).any(|w| w == ["--spec-type", "ngram-cache"]));
    }

    #[test]
    fn stage7_loop_count_override_maps_complexity_and_emits_override_kv() {
        assert_eq!(select_optimal_loop_count(-1, true, 6), 2);
        assert_eq!(select_optimal_loop_count(0, true, 7), 3);
        assert_eq!(select_optimal_loop_count(0, false, 8), 3);
        assert_eq!(select_optimal_loop_count(1, false, 8), 3);

        // loop.count=1 is rejected by llama-server on inkling2_loop and clamps safely to 2.
        let c1 = SidecarConfig::default_for(
            Path::new("C:\\ws"),
            PathBuf::from("main.gguf"),
            SidecarComputeMode::PureCpuZeroVram,
            1,
        );
        assert_eq!(c1.loop_count, 2);
        assert!(build_sidecar_args(&c1)
            .windows(2)
            .any(|w| w == ["--override-kv", "inkling2_loop.loop.count=int:2"]));

        let c3 = SidecarConfig::default_for(
            Path::new("C:\\ws"),
            PathBuf::from("main.gguf"),
            SidecarComputeMode::PureCpuZeroVram,
            3,
        );
        assert!(!build_sidecar_args(&c3).iter().any(|a| a == "--override-kv"));
    }

    #[test]
    fn stage8_cmoe_mode_emits_cpu_moe_cuda0_and_respects_vram_guard() {
        let cfg = SidecarConfig::default_for(
            Path::new("C:\\ws"),
            PathBuf::from("main.gguf"),
            SidecarComputeMode::CpuMoeMicroVram,
            3,
        );
        let args = build_sidecar_args(&cfg);
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(args.iter().any(|a| a == "-cmoe"));
        assert!(args.windows(2).any(|w| w == ["--load-mode", "none"]));
        assert!(args.windows(2).any(|w| w == ["-dev", "CUDA0"]));

        let hw_ok = mock_hw_sidecar(true, 5100);
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 0, false),
            SidecarComputeMode::CpuMoeMicroVram
        );
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 2600, false),
            SidecarComputeMode::PureCpuZeroVram
        );
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 4200, false),
            SidecarComputeMode::PureCpuZeroVram
        );
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 0, true),
            SidecarComputeMode::PureCpuZeroVram
        );
    }

    #[test]
    fn stage9_os_hygiene_and_json_timing_parser_work_cleanly() {
        let sample = r#"{"content":"4\n","tokens_cached":112,"timings":{"prompt_n":14,"cache_n":98,"prompt_ms":142.5,"predicted_n":3,"predicted_ms":120.0,"predicted_per_second":25.0,"draft_n":6,"draft_n_accepted":4}}"#;
        let parsed = parse_sidecar_completion_json(sample).expect("parse ok");
        assert_eq!(parsed.content, "4\n");
        assert_eq!(parsed.prompt_n, 14);
        assert_eq!(parsed.cache_n, 98);
        assert!((parsed.prompt_ms - 142.5).abs() < 1e-4);
        assert_eq!(parsed.predicted_n, 3);
        assert!((parsed.tok_s - 25.0).abs() < 1e-4);
        assert_eq!(parsed.drafted_n, 6);
        assert_eq!(parsed.drafted_accepted, 4);

        let hyg = audit_os_cpu_hygiene();
        assert!(hyg.stlb_reach_mb == 8 || hyg.stlb_reach_mb == 4096);
    }

    #[test]
    fn stage_b_surgical_micro_vram_emits_ot_rules_and_selects_coexec_mode() {
        let mut cfg = SidecarConfig::default_for(
            Path::new("C:\\ws"),
            PathBuf::from("main.gguf"),
            SidecarComputeMode::SurgicalMicroVram,
            3,
        );
        cfg.moe_cache_mib = 256;
        let args = build_sidecar_args(&cfg);
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(args.windows(2).any(|w| {
            w == ["-ot", "output\\.weight=CUDA0,blk\\.(5|11|17|23)\\.attn_.*=CUDA0,.*=CPU"]
        }));
        assert!(args.windows(2).any(|w| w == ["--load-mode", "none"]));
        assert!(args.windows(2).any(|w| w == ["--moe-cache-mib", "256"]));
        assert!(args.windows(2).any(|w| w == ["-dev", "CUDA0"]));

        let hw_ok = mock_hw_sidecar(true, 4000);
        // Below 4700 MB headroom, auto-selector picks PureCpuZeroVram (avoids 3,738 MiB CUDA0 compute buffer).
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 0, false),
            SidecarComputeMode::PureCpuZeroVram
        );
        assert_eq!(
            select_optimal_sidecar_mode(&hw_ok, 3000, false),
            SidecarComputeMode::PureCpuZeroVram
        );
        assert_eq!(parse_live_args("mode=surgical,loops=3,moecache=512"), (SidecarComputeMode::SurgicalMicroVram, 3, false, 512));
    }

    #[test]
    fn stage_a_domain_semantic_cache_hits_without_global_fp_invalidation() {
        let tmp = std::env::temp_dir().join(format!("stackc_stage_a_cache_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let t0 = 1_700_000_000u64;
        let q = "optimize rwkv7 bt2r kernel avxvnni gfni latency";
        upsert_domain_semantic_cache(&tmp, "alpha_evolve", q, "FOCUS: bt2r\nSC_OP: U:arch(scan)", t0);

        let hit = lookup_domain_semantic_cache(&tmp, "alpha_evolve", q, t0 + 120);
        assert_eq!(hit.as_deref(), Some("FOCUS: bt2r\nSC_OP: U:arch(scan)"));

        // Different domain isolates cache cleanly; expired TTL misses.
        assert!(lookup_domain_semantic_cache(&tmp, "corpus_curate", q, t0 + 120).is_none());
        assert!(lookup_domain_semantic_cache(&tmp, "alpha_evolve", q, t0 + 90_000).is_none());
        assert!(INKLING_GBNF_CORPUS_DIR.contains("MERGE: alpha="));
        assert_eq!(INKLING_SLOT_FILES.len(), 3);
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stage_c_conformal_cascade_skips_inkling_on_clean_draft_and_escalates_on_unwrap() {
        let tmp = std::env::temp_dir().join(format!("stackc_stage_c_rlvr_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let mut called_clean = false;
        let ok_res = run_conformal_cascade_with_draft(
            &tmp,
            "alpha_evolve",
            "safe parser",
            "fn parse(s: &str) -> Option<u32> { s.parse().ok() }",
            64,
            |_, _, _| {
                called_clean = true;
                Some("unused".to_string())
            },
        );
        assert!(!called_clean);
        assert!(!ok_res.escalated_to_inkling);
        assert!(!ok_res.rlvr_logged);

        let mut seen_cap = 0usize;
        let bad_res = run_conformal_cascade_with_draft(
            &tmp,
            "alpha_evolve",
            "safe parser",
            "fn parse(s: &str) -> u32 { s.parse().unwrap() }",
            128,
            |_, issues, cap| {
                seen_cap = cap;
                assert!(issues.iter().any(|i| i == "unwrap_call"));
                Some("fn parse(s: &str) -> Option<u32> { s.parse().ok() }".to_string())
            },
        );
        assert_eq!(seen_cap, 64);
        assert!(bad_res.escalated_to_inkling);
        assert!(bad_res.rlvr_logged);
        let rlvr_txt = fs::read_to_string(tmp.join(INKLING_CRITIC_RLVR_REL)).expect("rlvr file written");
        assert!(rlvr_txt.contains("RLVR|"));
        assert!(rlvr_txt.contains(".unwrap()"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
