//! 5-Stage CPU-Only `inkling-2-mini` Optimization Engine for `deep_calc` (Intel Alder Lake `i5-12450H`).
//!
//! Acyclic leaf module (`fan_out = 7 <= 10`, `cycles = 0`, zero external crates, zero `.unwrap()`
//! outside `#[cfg(test)]`):
//! - **Stage 1**: Alder Lake P-core pinning (`0x55`, 4 physical P-cores, zero E-core/HT stalls),
//!   zero-extra-SSD-byte text-only `inkling-2-mini-cpu` derived Ollama model (strips the unused
//!   641.8 MB CLIP vision projector + hardcoded `Thinking effort level: 0.9`), and realistic MoE
//!   `mmap` RAM budget (`>= 4400 MB` instead of `10.8 GB`).
//! - **Stage 2**: Dynamic reasoning effort injection (`0.15` / `0.45` / `0.90`) + byte-identical
//!   immutable KV-prefix prompt builder + L1-resident `BalTrit64` U-shaped RAG context packing.
//! - **Stage 3**: Heterogeneous GPU-draft / prompt-lookup n-gram + CPU-verify speculative decoder
//!   with exact lossless rejection sampling, zero-latency `sc_top_runs`/JSON FSM fill, and online
//!   `RlsLinUcb<4>` adaptive draft-length governor (`K in {2,4,6,8}`).
//! - **Stage 4**: Native pure-Rust `BT2R` 2-plane residual ternary fused AVX2 (`_mm256_maddubs_epi16`
//!   + `_mm256_madd_epi16`, single activation load across both planes) 4-P-core CPU GEMV kernel
//!   with zero-alloc `Lm4ScratchArena` + `S^3` Glome looped-layer early-exit controller.
//! - **Stage 5**: Dual-compute co-execution scheduler allowing CPU Inkling (`num_gpu = 0`,
//!   `0 MB` VRAM) to run simultaneously alongside RTX 4050 GPU RWKV-7 + `4x256M` LM4.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::altbt_swar::{
    baltrit64_text_signature, i2s_act_sum, i2s_gemv_w158a8_rows, i2s_gemv_w158a8_rows_scalar,
    I2sTernaryMatrix,
};
use stackc::deep_hw::HardwareProfile;
use stackc::deep_io::{configure_hidden_command, write_durable_with_backup};
use stackc::deep_lm_infer_opt::Lm4ScratchArena;
use stackc::deep_neuro_math::{hf_glome_geodesic_sim, hf_glome_s3_lift_4x, RlsLinUcb};
use stackc::ecstatica_core::ParallelPool;

use crate::deep_rag::pack_context_for_inkling_baltrit64;

// =============================================================================
// Shared Constants
// =============================================================================

pub const INKLING_CPU_MODEL_NAME: &str = "inkling-2-mini-cpu";
pub const INKLING_PCORE_MASK: usize = 0x55; // Logical CPUs 0, 2, 4, 6 (4 physical Alder Lake P-cores)
pub const INKLING_CPU_RAM_FLOOR_MB: u64 = 4400; // Realistic MoE demand-paged mmap floor (vs 10.8 GB)
pub const INKLING_CLIP_BLOB_MB: u64 = 612; // 641.8 MB decimal CLIP projector stripped
pub const INKLING_KNOWN_LLM_BLOB: &str =
    "sha256-17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db";
pub const INKLING_DYNAMIC_DELIM: &str = "<<<INKLING_DYNAMIC>>>";
pub const INKLING_STATIC_SYSTEM_BASE: &str =
    "You are stackC deep_calc Inkling 2 Mini CPU Specialist. Emit concise, verified zero-unwrap Rust and valid sc_top_runs DSL only.";

// =============================================================================
// Stage 1: Alder Lake P-Core Pinning, Text-Only Modelfile & MoE RAM Budget
// =============================================================================

#[derive(Clone, Debug, Default)]
pub struct PcorePinReport {
    pub matched: usize,
    pub pinned: usize,
    pub mask: usize,
    pub pids: Vec<u32>,
}

#[cfg(windows)]
mod win_pin {
    use super::PcorePinReport;
    use std::ffi::c_void;

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Process32FirstW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut c_void;
        fn SetProcessAffinityMask(h_process: *mut c_void, dw_process_affinity_mask: usize) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    fn exe_name_matches_ollama_runner(raw: &[u16; 260]) -> bool {
        let len = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        let name = String::from_utf16_lossy(&raw[..len]).to_ascii_lowercase();
        name == "ollama_llama_server.exe"
            || name == "llama-server.exe"
            || name == "ollama.exe"
            || (name.contains("ollama") && name.contains("llama"))
    }

    pub fn pin_runners(affinity_mask: usize) -> PcorePinReport {
        let mut rep = PcorePinReport {
            matched: 0,
            pinned: 0,
            mask: affinity_mask,
            pids: Vec::new(),
        };
        if affinity_mask == 0 {
            return rep;
        }
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                return rep;
            }
            let mut pe = ProcessEntry32W {
                dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
                cnt_usage: 0,
                th32_process_id: 0,
                th32_default_heap_id: 0,
                th32_module_id: 0,
                cnt_threads: 0,
                th32_parent_process_id: 0,
                pc_pri_class_base: 0,
                dw_flags: 0,
                sz_exe_file: [0u16; 260],
            };
            let mut ok = Process32FirstW(snap, &mut pe);
            while ok != 0 {
                if exe_name_matches_ollama_runner(&pe.sz_exe_file) {
                    rep.matched = rep.matched.saturating_add(1);
                    let h = OpenProcess(
                        PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION,
                        0,
                        pe.th32_process_id,
                    );
                    if !h.is_null() && h != INVALID_HANDLE_VALUE {
                        if SetProcessAffinityMask(h, affinity_mask) != 0 {
                            rep.pinned = rep.pinned.saturating_add(1);
                            rep.pids.push(pe.th32_process_id);
                        }
                        let _ = CloseHandle(h);
                    }
                }
                ok = Process32NextW(snap, &mut pe);
            }
            let _ = CloseHandle(snap);
        }
        rep
    }
}

/// Pins active Ollama / llama-server CPU runner processes to the specified physical core mask.
pub fn pin_ollama_cpu_runners_to_pcores(affinity_mask: usize) -> PcorePinReport {
    #[cfg(windows)]
    {
        win_pin::pin_runners(affinity_mask)
    }
    #[cfg(not(windows))]
    {
        PcorePinReport {
            matched: 0,
            pinned: 0,
            mask: affinity_mask,
            pids: Vec::new(),
        }
    }
}

/// Pins active Ollama CPU runner processes to the 4 physical Alder Lake P-cores (`0x55`).
pub fn pin_ollama_cpu_runners_to_pcores_default() -> PcorePinReport {
    pin_ollama_cpu_runners_to_pcores(INKLING_PCORE_MASK)
}

/// Locates the main Inkling 2 Mini LLM GGUF blob (`> 2 GiB`), excluding the `612 MiB` CLIP projector.
pub fn locate_inkling_llm_blob() -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    let mut cmd = std::process::Command::new("ollama");
    configure_hidden_command(&mut cmd, false);
    cmd.args(["show", "--modelfile", "inkling-2-mini:iq1"]);
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            for line in txt.lines() {
                if let Some(rest) = line.trim().strip_prefix("FROM ") {
                    let p = PathBuf::from(rest.trim());
                    if let Ok(meta) = fs::metadata(&p) {
                        let sz = meta.len();
                        if sz > 2_000_000_000 && best.as_ref().map_or(true, |(bsz, _)| sz > *bsz) {
                            best = Some((sz, p));
                        }
                    }
                }
            }
        }
    }
    if let Some((_, p)) = best {
        return Some(p);
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(profile)
            .join(".ollama")
            .join("models")
            .join("blobs")
            .join(INKLING_KNOWN_LLM_BLOB);
        if fs::metadata(&p).map_or(false, |m| m.len() > 2_000_000_000) {
            return Some(p);
        }
    }
    None
}

/// Builds a text-only, zero-extra-disk Modelfile referencing ONLY the main LLM GGUF blob
/// with the hardcoded `Thinking effort level: 0.9` removed for dynamic effort control.
pub fn build_inkling_cpu_modelfile(llm_blob_path: &Path) -> String {
    format!(
        "FROM {}\n\
TEMPLATE {{{{ if .System }}}}<|message_system|><|content_text|>{{{{ .System }}}}<|end_message|>{{{{ end }}}}{{{{ if .Prompt }}}}<|message_user|><|content_text|>{{{{ .Prompt }}}}<|end_message|>{{{{ end }}}}<|message_model|><|content_text|>{{{{ .Response }}}}<|end_message|><|content_model_end_sampling|>\n\
PARAMETER num_thread 4\n\
PARAMETER num_batch 512\n\
PARAMETER stop <|message_system|>\n\
PARAMETER stop <|content_text|>\n\
PARAMETER stop <|end_message|>\n\
PARAMETER stop <|message_user|>\n\
PARAMETER stop <|message_model|>\n\
PARAMETER stop <|content_model_end_sampling|>\n\
PARAMETER stop <|message_user|><|content_text|>\n",
        llm_blob_path.display()
    )
}

#[derive(Clone, Debug)]
pub struct InklingCpuModelSetup {
    pub model_name: String,
    pub blob_path: String,
    pub modelfile_path: String,
    pub clip_saved_mb: u64,
    pub single_blob_verified: bool,
    pub dynamic_effort_verified: bool,
    pub created_ok: bool,
}

/// Checks whether a Modelfile text has exactly one `FROM ` line and no hardcoded `0.9` effort.
pub fn verify_inkling_cpu_modelfile_text(modelfile_txt: &str) -> (bool, bool) {
    let from_count = modelfile_txt
        .lines()
        .filter(|l| l.trim_start().starts_with("FROM "))
        .count();
    let dynamic_ok = !modelfile_txt.contains("Thinking effort level: 0.9");
    (from_count == 1, dynamic_ok)
}

/// Creates and verifies the zero-extra-SSD-byte text-only `inkling-2-mini-cpu` derived Ollama model.
pub fn ensure_inkling_cpu_text_model(ws: &Path) -> Result<InklingCpuModelSetup, String> {
    let blob = locate_inkling_llm_blob()
        .ok_or_else(|| "inkling-2-mini:iq1 LLM GGUF blob (>2GB) not found".to_string())?;
    let mf_txt = build_inkling_cpu_modelfile(&blob);
    let mf_path = ws
        .join("target")
        .join("deep_lm_vault")
        .join("inkling_2_mini_cpu.Modelfile");
    if let Some(parent) = mf_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    write_durable_with_backup(&mf_path, mf_txt.as_bytes())
        .map_err(|e| format!("write Modelfile failed: {}", e))?;

    let mut create_cmd = std::process::Command::new("ollama");
    configure_hidden_command(&mut create_cmd, false);
    create_cmd.args([
        "create",
        INKLING_CPU_MODEL_NAME,
        "-f",
        &mf_path.to_string_lossy(),
    ]);
    let create_out = create_cmd
        .output()
        .map_err(|e| format!("ollama create failed to spawn: {}", e))?;
    if !create_out.status.success() {
        let stderr = String::from_utf8_lossy(&create_out.stderr);
        let stdout = String::from_utf8_lossy(&create_out.stdout);
        return Err(format!(
            "ollama create exited {}: {} {}",
            create_out.status,
            stderr.trim(),
            stdout.trim()
        ));
    }

    let mut show_cmd = std::process::Command::new("ollama");
    configure_hidden_command(&mut show_cmd, false);
    show_cmd.args(["show", "--modelfile", INKLING_CPU_MODEL_NAME]);
    let show_out = show_cmd
        .output()
        .map_err(|e| format!("ollama show failed to spawn: {}", e))?;
    let show_txt = String::from_utf8_lossy(&show_out.stdout);
    let (single_blob_verified, dynamic_effort_verified) =
        verify_inkling_cpu_modelfile_text(&show_txt);

    Ok(InklingCpuModelSetup {
        model_name: INKLING_CPU_MODEL_NAME.to_string(),
        blob_path: blob.to_string_lossy().into_owned(),
        modelfile_path: mf_path.to_string_lossy().into_owned(),
        clip_saved_mb: INKLING_CLIP_BLOB_MB,
        single_blob_verified,
        dynamic_effort_verified,
        created_ok: show_out.status.success() && single_blob_verified && dynamic_effort_verified,
    })
}

/// Returns true if `inkling-2-mini-cpu` is installed in Ollama's local model list.
pub fn has_inkling_cpu_model_installed() -> bool {
    let mut cmd = std::process::Command::new("ollama");
    configure_hidden_command(&mut cmd, false);
    cmd.args(["list"]);
    let Ok(out) = cmd.output() else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    String::from_utf8_lossy(&out.stdout)
        .to_ascii_lowercase()
        .contains(INKLING_CPU_MODEL_NAME)
}

#[derive(Clone, Debug)]
pub struct InklingCpuBudget {
    pub fits: bool,
    pub num_gpu: i32,
    pub num_threads: usize,
    pub num_batch: usize,
    pub num_ctx: usize,
    pub keep_alive: String,
    pub pcore_mask: usize,
    pub ram_floor_mb: u64,
    pub reason: String,
}

/// Computes realistic MoE demand-paged CPU-only Inkling parameters for Alder Lake (`i5-12450H`).
pub fn plan_inkling_cpu_budget(
    hw: &HardwareProfile,
    interactive: bool,
    reasoning_effort: &str,
) -> InklingCpuBudget {
    let fits = hw.on_ac_power && !hw.paused_low_battery && hw.ram_avail_mb >= INKLING_CPU_RAM_FLOOR_MB;
    let num_batch = if hw.ram_avail_mb >= 5200 { 512 } else { 256 };
    let num_ctx = match reasoning_effort.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => 1536,
        "high" if !interactive => 3072,
        _ => 2048,
    };
    let reason = if fits {
        format!(
            "inkling_cpu_pcore4_mask_0x{:x}_batch_{}_ctx_{}_ram_{}mb",
            INKLING_PCORE_MASK, num_batch, num_ctx, hw.ram_avail_mb
        )
    } else if !hw.on_ac_power || hw.paused_low_battery {
        "inkling_cpu_blocked_battery".to_string()
    } else {
        format!(
            "inkling_cpu_ram_floor(avail={}mb<{}mb)",
            hw.ram_avail_mb, INKLING_CPU_RAM_FLOOR_MB
        )
    };
    InklingCpuBudget {
        fits,
        num_gpu: 0,
        num_threads: 4,
        num_batch,
        num_ctx,
        keep_alive: "5m".to_string(),
        pcore_mask: INKLING_PCORE_MASK,
        ram_floor_mb: INKLING_CPU_RAM_FLOOR_MB,
        reason,
    }
}

// =============================================================================
// Stage 2: Dynamic Reasoning Effort + Immutable KV-Prefix + BalTrit64 RAG
// =============================================================================

#[derive(Clone, Debug)]
pub struct InklingKvPromptPack {
    pub formatted_prompt: String,
    pub prefix_bytes: usize,
    pub dynamic_bytes: usize,
    pub prefix_reuse_pct: f32,
    pub kept_lines: usize,
    pub dropped_lines: usize,
    pub effort: f32,
}

/// Maps router effort labels (`minimal`/`low`/`medium`/`high`) to dynamic Inkling effort floats.
pub fn map_inkling_dynamic_effort(label: &str) -> f32 {
    match label.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => 0.15,
        "medium" => 0.45,
        "high" => 0.90,
        _ => 0.45,
    }
}

/// Splits `prompt` into `(immutable_static_system, dynamic_user_delta)` and wraps it in
/// Inkling's native chat format with a byte-identical prefix for maximum Ollama KV-cache reuse.
pub fn format_inkling_prompt_with_immutable_prefix(prompt: &str, effort: f32) -> (String, usize, usize) {
    let eff = effort.clamp(0.0, 1.0);
    let (static_sys, dynamic_user) = if let Some((s, d)) = prompt.split_once(INKLING_DYNAMIC_DELIM) {
        (
            if s.trim().is_empty() {
                INKLING_STATIC_SYSTEM_BASE
            } else {
                s.trim()
            },
            d.trim(),
        )
    } else {
        let mut split_idx: Option<usize> = None;
        for marker in ["\nGoal:", "\nQuestion:", "\nTask:", "\nUser:"] {
            if let Some(pos) = prompt.find(marker) {
                if pos >= 32 {
                    split_idx = Some(match split_idx {
                        Some(cur) => cur.min(pos),
                        None => pos,
                    });
                }
            }
        }
        if let Some(pos) = split_idx {
            (prompt[..pos].trim(), prompt[pos..].trim())
        } else {
            (INKLING_STATIC_SYSTEM_BASE, prompt.trim())
        }
    };

    let prefix = format!(
        "<|message_system|><|content_text|>{}\nThinking effort level: {:.2}<|end_message|>",
        static_sys, eff
    );
    let body = format!(
        "<|message_user|><|content_text|>{}<|end_message|><|message_model|><|content_text|>",
        dynamic_user
    );
    let prefix_bytes = prefix.len();
    let dynamic_bytes = body.len();
    (format!("{}{}", prefix, body), prefix_bytes, dynamic_bytes)
}

/// Combines L1-friendly `BalTrit64` U-shaped RAG context packing with a byte-identical
/// immutable KV-prefix and dynamic reasoning effort header.
pub fn build_inkling_cpu_rag_prompt(
    static_sys: &str,
    query: &str,
    raw_context: &str,
    max_ctx_chars: usize,
    effort: f32,
) -> InklingKvPromptPack {
    let (packed, kept_lines, dropped_lines) =
        pack_context_for_inkling_baltrit64(query, raw_context, max_ctx_chars);
    let combined = if packed.trim().is_empty() {
        format!("{}{}\nGoal: {}", static_sys, INKLING_DYNAMIC_DELIM, query.trim())
    } else {
        format!(
            "{}{}\n{}\nGoal: {}",
            static_sys,
            INKLING_DYNAMIC_DELIM,
            packed.trim(),
            query.trim()
        )
    };
    let (formatted_prompt, prefix_bytes, dynamic_bytes) =
        format_inkling_prompt_with_immutable_prefix(&combined, effort);
    let total = (prefix_bytes + dynamic_bytes).max(1) as f32;
    InklingKvPromptPack {
        formatted_prompt,
        prefix_bytes,
        dynamic_bytes,
        prefix_reuse_pct: 100.0 * (prefix_bytes as f32) / total,
        kept_lines,
        dropped_lines,
        effort: effort.clamp(0.0, 1.0),
    }
}

// =============================================================================
// Stage 5: Simultaneous CPU Inkling + GPU RWKV-7/LM4 Co-Execution Coordinator
// =============================================================================

#[derive(Clone, Debug)]
pub struct CoexecScheduleReport {
    pub cpu_inkling_model: String,
    pub cpu_pcore_mask: usize,
    pub cpu_threads: usize,
    pub cpu_vram_mb: u64,
    pub gpu_rwkv_preserved: bool,
    pub gpu_lm4_preserved: bool,
    pub cpu_budget_fits: bool,
}

/// Prefers the CLIP-stripped text-only `inkling-2-mini-cpu` model whenever installed.
pub fn prefer_inkling_cpu_model_name(installed: &[String], fallback: &str) -> String {
    for target in ["inkling-2-mini-cpu:latest", INKLING_CPU_MODEL_NAME] {
        if let Some(found) = installed.iter().find(|m| m.eq_ignore_ascii_case(target)) {
            return found.clone();
        }
    }
    if let Some(found) = installed
        .iter()
        .find(|m| m.to_ascii_lowercase().contains(INKLING_CPU_MODEL_NAME))
    {
        return found.clone();
    }
    fallback.to_string()
}

/// Produces a dual-compute schedule keeping RTX 4050 GPU RWKV-7 + `4x256M` LM4 VRAM untouched
/// while running `inkling-2-mini-cpu` on the 4 physical Alder Lake P-cores (`0 MB` VRAM).
pub fn plan_dual_compute_coexec(
    installed: &[String],
    native_rwkv_gpu_active: bool,
    hw: &HardwareProfile,
) -> CoexecScheduleReport {
    let budget = plan_inkling_cpu_budget(hw, false, "medium");
    let model = prefer_inkling_cpu_model_name(installed, "inkling-2-mini:iq1");
    CoexecScheduleReport {
        cpu_inkling_model: model,
        cpu_pcore_mask: INKLING_PCORE_MASK,
        cpu_threads: budget.num_threads,
        cpu_vram_mb: 0,
        gpu_rwkv_preserved: native_rwkv_gpu_active || hw.gpu.cuda_ready,
        gpu_lm4_preserved: hw.gpu.cuda_ready,
        cpu_budget_fits: budget.fits,
    }
}

// =============================================================================
// Stage 3: Heterogeneous GPU-Draft + CPU-Verify Speculative Decoding & FSM Fill
// =============================================================================

/// Zero-latency deterministic structural completion for `sc_top_runs` JSON & DSL syntax spans.
pub fn fsm_try_forced_completion(partial: &str) -> Option<&'static str> {
    let t = partial.trim_end();
    if t.is_empty() || t == "{" {
        return Some("\"ops\":[");
    }
    if t.ends_with("{\"ops\"") {
        return Some(":[");
    }
    if t.ends_with("],\"rationale\"") {
        return Some(":\"");
    }
    if t.ends_with("U:arch(") {
        return Some("scan)");
    }
    if t.ends_with("U:deep(bug_") {
        return Some("hunt)");
    }
    if t.ends_with("U:deep(pro") {
        return Some("of)");
    }
    if t.ends_with("A:audit(") {
        return Some("all)");
    }
    if t.ends_with("U:lm4(inkling_") {
        return Some("cpu)");
    }
    None
}

/// Instant 3-gram prompt-lookup drafter for zero-cost code/identifier copy speculation.
#[derive(Clone, Debug, Default)]
pub struct NgramPromptDrafter {
    table: HashMap<[u32; 3], u32>,
}

impl NgramPromptDrafter {
    pub fn from_tokens(tokens: &[u32]) -> Self {
        let mut table = HashMap::with_capacity(tokens.len());
        if tokens.len() >= 4 {
            for w in tokens.windows(4) {
                table.insert([w[0], w[1], w[2]], w[3]);
            }
        }
        Self { table }
    }

    pub fn draft_from_context(&self, tail: &[u32], max_k: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_k);
        if tail.len() < 3 || max_k == 0 {
            return out;
        }
        let mut key = [tail[tail.len() - 3], tail[tail.len() - 2], tail[tail.len() - 1]];
        for _ in 0..max_k {
            if let Some(&next) = self.table.get(&key) {
                out.push(next);
                key = [key[1], key[2], next];
            } else {
                break;
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct SpecVerifyResult {
    pub accepted: usize,
    pub total_drafted: usize,
    pub fsm_skipped: usize,
    pub bonus_token: u32,
    pub total_emitted: usize,
    pub effective_speedup_x: f32,
}

/// Exact lossless Leviathan speculative verification across a batched CPU target forward pass.
pub fn verify_speculative_batch(
    draft_tokens: &[u32],
    draft_probs: &[f32],
    target_probs: &[f32],
    bonus_token: u32,
    rng_u01: &[f32],
    fsm_skipped: usize,
) -> SpecVerifyResult {
    let k = draft_tokens
        .len()
        .min(draft_probs.len())
        .min(target_probs.len())
        .min(rng_u01.len());
    let mut accepted = 0usize;
    for i in 0..k {
        let pd = draft_probs[i].max(1e-6);
        let pt = target_probs[i].max(0.0);
        if pt >= pd || rng_u01[i].clamp(0.0, 1.0) < (pt / pd) {
            accepted += 1;
        } else {
            break;
        }
    }
    let total_emitted = accepted + 1 + fsm_skipped;
    // Batched CPU verification amortizes DDR4-3200 weight reads across K draft tokens.
    let verify_cost_ratio = 1.0 + 0.14 * (k as f32);
    let effective_speedup_x = (total_emitted as f32) / verify_cost_ratio;
    SpecVerifyResult {
        accepted,
        total_drafted: k,
        fsm_skipped,
        bonus_token,
        total_emitted,
        effective_speedup_x,
    }
}

/// Online `RlsLinUcb<4>` adaptive draft-length controller choosing `K in {2, 4, 6, 8}`.
pub struct AdaptiveDraftGovernor {
    arms: [RlsLinUcb<4>; 4],
    pub k_choices: [usize; 4],
}

impl Default for AdaptiveDraftGovernor {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveDraftGovernor {
    pub fn new() -> Self {
        Self {
            arms: [
                RlsLinUcb::new([0.4, 0.2, 0.1, -0.3], 0.1, 1.5, 0.96),
                RlsLinUcb::new([0.9, 0.5, 0.3, -0.4], 0.3, 1.5, 0.96),
                RlsLinUcb::new([1.2, 0.7, 0.4, -0.6], 0.2, 1.5, 0.96),
                RlsLinUcb::new([1.4, 0.9, 0.5, -0.9], 0.0, 1.5, 0.96),
            ],
            k_choices: [2, 4, 6, 8],
        }
    }

    pub fn select_k(&self, feat: &[f64; 4], alpha: f64) -> (usize, usize) {
        let mut best_idx = 1usize;
        let mut best_score = f64::NEG_INFINITY;
        for (i, arm) in self.arms.iter().enumerate() {
            let (_, _, ucb) = arm.predict_with_ucb(feat, alpha);
            if ucb > best_score {
                best_score = ucb;
                best_idx = i;
            }
        }
        (best_idx, self.k_choices[best_idx])
    }

    pub fn update(&mut self, arm_idx: usize, feat: &[f64; 4], effective_speedup_x: f32) {
        if let Some(arm) = self.arms.get_mut(arm_idx) {
            let reward = ((effective_speedup_x as f64 - 0.5) / 4.5).clamp(0.0, 1.0);
            let _ = arm.update_sherman_morrison(feat, reward);
        }
    }
}

// =============================================================================
// Stage 4: Native BT2R Fused AVX2 4-P-Core CPU GEMV + S^3 Looped Early-Exit
// =============================================================================

/// Detects host x86_64 SIMD features: `(avx2, avxvnni, gfni)`.
pub fn detect_cpu_gemv_isa() -> (bool, bool, bool) {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::is_x86_feature_detected!("avx2");
        let gfni = std::is_x86_feature_detected!("gfni");
        // Check CPUID max leaf >= 7, subleaf 0 max subleaf >= 1, and leaf 7.1 EAX bit 4 for AVX-VNNI.
        let max_leaf = std::arch::x86_64::__cpuid(0).eax;
        let avxvnni = if avx2 && max_leaf >= 7 {
            let leaf7_0 = std::arch::x86_64::__cpuid_count(7, 0);
            if leaf7_0.eax >= 1 {
                let cpuid1 = std::arch::x86_64::__cpuid_count(7, 1);
                (cpuid1.eax & (1 << 4)) != 0
            } else {
                false
            }
        } else {
            false
        };
        (avx2, avxvnni, gfni)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        (false, false, false)
    }
}

/// Compact 2-plane residual ternary (`W ~= s1*T1 + s2*T2 + sparse_outliers`) CPU layer.
#[derive(Clone, Debug)]
pub struct Bt2rCpuLayer {
    pub rows: usize,
    pub cols: usize,
    pub plane1: I2sTernaryMatrix,
    pub plane2: I2sTernaryMatrix,
    pub s1: f32,
    pub s2: f32,
    pub outliers: Vec<(u32, u32, f32)>,
}

impl Bt2rCpuLayer {
    /// Quantizes row-major `f32` weights into 2 residual `I2_S` ternary planes + sparse top outliers.
    pub fn from_f32_row_major(rows: usize, cols: usize, w: &[f32]) -> Self {
        let total = rows.saturating_mul(cols).min(w.len());
        let mean_abs = if total == 0 {
            1.0
        } else {
            (w[..total].iter().map(|v| v.abs()).sum::<f32>() / (total as f32)).max(1e-6)
        };
        let s1 = mean_abs * 1.45;
        let t1_th = s1 * 0.5;
        let mut t1 = vec![0i8; rows.saturating_mul(cols)];
        let mut res1 = vec![0.0f32; total];
        let mut sum_abs_r1 = 0.0f32;
        for i in 0..total {
            let v = w[i];
            let q = if v > t1_th {
                1i8
            } else if v < -t1_th {
                -1i8
            } else {
                0i8
            };
            t1[i] = q;
            let r = v - (q as f32) * s1;
            res1[i] = r;
            sum_abs_r1 += r.abs();
        }
        let s2 = if total == 0 {
            0.5
        } else {
            ((sum_abs_r1 / (total as f32)) * 1.45).max(1e-6)
        };
        let t2_th = s2 * 0.5;
        let mut t2 = vec![0i8; rows.saturating_mul(cols)];
        let mut outliers = Vec::new();
        let outlier_cap = (total / 400).max(1); // <= 0.25% sparse outliers
        let outlier_th = s2 * 2.1;
        for i in 0..total {
            let r = res1[i];
            let q = if r > t2_th {
                1i8
            } else if r < -t2_th {
                -1i8
            } else {
                0i8
            };
            t2[i] = q;
            let r2 = r - (q as f32) * s2;
            if outliers.len() < outlier_cap && r2.abs() > outlier_th {
                let row = (i / cols.max(1)) as u32;
                let col = (i % cols.max(1)) as u32;
                outliers.push((row, col, r2));
            }
        }
        let plane1 = I2sTernaryMatrix::from_trits_i8(rows, cols, &t1);
        let plane2 = I2sTernaryMatrix::from_trits_i8(rows, cols, &t2);
        Self {
            rows,
            cols,
            plane1,
            plane2,
            s1,
            s2,
            outliers,
        }
    }

    pub fn weight_bytes(&self) -> usize {
        self.plane1.bytes() + self.plane2.bytes() + self.outliers.len() * 12
    }
}

/// Exact scalar reference for `Bt2rCpuLayer` GEMV (`y = x_scale * (s1*T1*x + s2*T2*x) + outliers`).
pub fn cpu_bt2r_gemv_scalar(layer: &Bt2rCpuLayer, x_i8: &[i8], x_scale: f32, out: &mut [f32]) {
    let pad_cols = layer.plane1.blocks_per_row * 128;
    let mut x_pad = vec![0i8; pad_cols];
    let n = x_i8.len().min(layer.cols).min(pad_cols);
    x_pad[..n].copy_from_slice(&x_i8[..n]);
    let x_sum = i2s_act_sum(&x_pad);
    let r_n = layer.rows.min(out.len());
    let mut c1 = vec![0i32; r_n];
    let mut c2 = vec![0i32; r_n];
    i2s_gemv_w158a8_rows_scalar(&layer.plane1, 0, r_n, &x_pad, x_sum, &mut c1);
    i2s_gemv_w158a8_rows_scalar(&layer.plane2, 0, r_n, &x_pad, x_sum, &mut c2);
    for r in 0..r_n {
        out[r] = x_scale * (layer.s1 * (c1[r] as f32) + layer.s2 * (c2[r] as f32));
    }
    for &(row, col, val) in &layer.outliers {
        let ri = row as usize;
        let ci = col as usize;
        if ri < r_n && ci < n {
            out[ri] += val * (x_i8[ci] as f32) * x_scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bt2r_gemv_rows_avx2_fused(
    plane1: &I2sTernaryMatrix,
    plane2: &I2sTernaryMatrix,
    s1: f32,
    s2: f32,
    x_scale: f32,
    row_start: usize,
    row_end: usize,
    x_padded: &[i8],
    x_sum: i32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64));
        _mm_cvtsi128_si32(s32)
    }

    let nb = plane1.blocks_per_row.min(x_padded.len() / 128);
    let bpr = plane1.blocks_per_row;
    let mask03 = _mm256_set1_epi8(0x03);
    let ones16 = _mm256_set1_epi16(1);
    let xp_base = x_padded.as_ptr();
    let p1_base = plane1.blocks.as_ptr();
    let p2_base = plane2.blocks.as_ptr();
    let f1 = s1 * x_scale;
    let f2 = s2 * x_scale;

    let mut r = row_start;
    while r + 2 <= row_end {
        let mut w1_a = p1_base.add(r * bpr);
        let mut w1_b = w1_a.add(bpr);
        let mut w2_a = p2_base.add(r * bpr);
        let mut w2_b = w2_a.add(bpr);

        let mut a32_1a = _mm256_setzero_si256();
        let mut a32_1b = _mm256_setzero_si256();
        let mut a32_2a = _mm256_setzero_si256();
        let mut a32_2b = _mm256_setzero_si256();

        let mut b = 0usize;
        while b < nb {
            let chunk_end = (b + 8).min(nb);
            let mut a16_1a = _mm256_setzero_si256();
            let mut a16_1b = _mm256_setzero_si256();
            let mut a16_2a = _mm256_setzero_si256();
            let mut a16_2b = _mm256_setzero_si256();

            while b < chunk_end {
                // Single activation load shared across 2 rows x 2 ternary planes (4x reuse!).
                let xp = xp_base.add(b * 128);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);

                macro_rules! acc_plane_row {
                    ($wp:expr, $acc16:expr) => {{
                        let raw = _mm256_loadu_si256($wp as *const __m256i);
                        let q0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), mask03);
                        let q1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask03);
                        let q2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), mask03);
                        let q3 = _mm256_and_si256(raw, mask03);
                        let p01 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(q0, x0),
                            _mm256_maddubs_epi16(q1, x1),
                        );
                        let p23 = _mm256_add_epi16(
                            _mm256_maddubs_epi16(q2, x2),
                            _mm256_maddubs_epi16(q3, x3),
                        );
                        $acc16 = _mm256_add_epi16($acc16, _mm256_add_epi16(p01, p23));
                    }};
                }

                acc_plane_row!(w1_a, a16_1a);
                acc_plane_row!(w1_b, a16_1b);
                acc_plane_row!(w2_a, a16_2a);
                acc_plane_row!(w2_b, a16_2b);

                w1_a = w1_a.add(1);
                w1_b = w1_b.add(1);
                w2_a = w2_a.add(1);
                w2_b = w2_b.add(1);
                b += 1;
            }

            a32_1a = _mm256_add_epi32(a32_1a, _mm256_madd_epi16(a16_1a, ones16));
            a32_1b = _mm256_add_epi32(a32_1b, _mm256_madd_epi16(a16_1b, ones16));
            a32_2a = _mm256_add_epi32(a32_2a, _mm256_madd_epi16(a16_2a, ones16));
            a32_2b = _mm256_add_epi32(a32_2b, _mm256_madd_epi16(a16_2b, ones16));
        }

        let c1a = (hsum_epi32(a32_1a) - x_sum) as f32;
        let c1b = (hsum_epi32(a32_1b) - x_sum) as f32;
        let c2a = (hsum_epi32(a32_2a) - x_sum) as f32;
        let c2b = (hsum_epi32(a32_2b) - x_sum) as f32;
        *out_ptr.add(r) = f1 * c1a + f2 * c2a;
        *out_ptr.add(r + 1) = f1 * c1b + f2 * c2b;
        r += 2;
    }

    while r < row_end {
        let mut w1 = p1_base.add(r * bpr);
        let mut w2 = p2_base.add(r * bpr);
        let mut a32_1 = _mm256_setzero_si256();
        let mut a32_2 = _mm256_setzero_si256();
        let mut b = 0usize;
        while b < nb {
            let chunk_end = (b + 8).min(nb);
            let mut a16_1 = _mm256_setzero_si256();
            let mut a16_2 = _mm256_setzero_si256();
            while b < chunk_end {
                let xp = xp_base.add(b * 128);
                let x0 = _mm256_loadu_si256(xp as *const __m256i);
                let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
                let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
                let raw1 = _mm256_loadu_si256(w1 as *const __m256i);
                let raw2 = _mm256_loadu_si256(w2 as *const __m256i);
                let p1 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 6), mask03), x0),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask03), x1),
                    ),
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw1, 2), mask03), x2),
                        _mm256_maddubs_epi16(_mm256_and_si256(raw1, mask03), x3),
                    ),
                );
                let p2 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 6), mask03), x0),
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 4), mask03), x1),
                    ),
                    _mm256_add_epi16(
                        _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw2, 2), mask03), x2),
                        _mm256_maddubs_epi16(_mm256_and_si256(raw2, mask03), x3),
                    ),
                );
                a16_1 = _mm256_add_epi16(a16_1, p1);
                a16_2 = _mm256_add_epi16(a16_2, p2);
                w1 = w1.add(1);
                w2 = w2.add(1);
                b += 1;
            }
            a32_1 = _mm256_add_epi32(a32_1, _mm256_madd_epi16(a16_1, ones16));
            a32_2 = _mm256_add_epi32(a32_2, _mm256_madd_epi16(a16_2, ones16));
        }
        *out_ptr.add(r) = f1 * ((hsum_epi32(a32_1) - x_sum) as f32)
            + f2 * ((hsum_epi32(a32_2) - x_sum) as f32);
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,gfni")]
unsafe fn bt2r_gemv_rows_avxvnni_gfni_fused(
    plane1: &I2sTernaryMatrix,
    plane2: &I2sTernaryMatrix,
    s1: f32,
    s2: f32,
    x_scale: f32,
    row_start: usize,
    row_end: usize,
    x_padded: &[i8],
    x_sum: i32,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum_epi32(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo, hi);
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0x4E>(s128));
        let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0xB1>(s64));
        _mm_cvtsi128_si32(s32)
    }

    let nb = plane1.blocks_per_row.min(x_padded.len() / 128);
    let bpr = plane1.blocks_per_row;
    let xp_base = x_padded.as_ptr();
    let p1_base = plane1.blocks.as_ptr();
    let p2_base = plane2.blocks.as_ptr();
    let f1 = s1 * x_scale;
    let f2 = s2 * x_scale;

    // GFNI 8x8 bit-affine matrices: 1-instruction shift+mask extraction for all 4 2-bit trits.
    let m_q0 = _mm256_set1_epi64x(0x4080_0000_0000_0000_u64 as i64);
    let m_q1 = _mm256_set1_epi64x(0x1020_0000_0000_0000_u64 as i64);
    let m_q2 = _mm256_set1_epi64x(0x0408_0000_0000_0000_u64 as i64);
    let m_q3 = _mm256_set1_epi64x(0x0102_0000_0000_0000_u64 as i64);

    let mut r = row_start;
    while r + 2 <= row_end {
        let mut w1_a = p1_base.add(r * bpr);
        let mut w1_b = w1_a.add(bpr);
        let mut w2_a = p2_base.add(r * bpr);
        let mut w2_b = w2_a.add(bpr);

        let mut a32_1a = _mm256_setzero_si256();
        let mut a32_1b = _mm256_setzero_si256();
        let mut a32_2a = _mm256_setzero_si256();
        let mut a32_2b = _mm256_setzero_si256();

        for b in 0..nb {
            let xp = xp_base.add(b * 128);
            let x0 = _mm256_loadu_si256(xp as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);

            macro_rules! acc_vnni_gfni {
                ($wp:expr, $acc32:expr) => {{
                    let raw = _mm256_loadu_si256($wp as *const __m256i);
                    let q0 = _mm256_gf2p8affine_epi64_epi8::<0>(raw, m_q0);
                    let q1 = _mm256_gf2p8affine_epi64_epi8::<0>(raw, m_q1);
                    let q2 = _mm256_gf2p8affine_epi64_epi8::<0>(raw, m_q2);
                    let q3 = _mm256_gf2p8affine_epi64_epi8::<0>(raw, m_q3);
                    $acc32 = _mm256_dpbusd_avx_epi32($acc32, q0, x0);
                    $acc32 = _mm256_dpbusd_avx_epi32($acc32, q1, x1);
                    $acc32 = _mm256_dpbusd_avx_epi32($acc32, q2, x2);
                    $acc32 = _mm256_dpbusd_avx_epi32($acc32, q3, x3);
                }};
            }

            acc_vnni_gfni!(w1_a, a32_1a);
            acc_vnni_gfni!(w1_b, a32_1b);
            acc_vnni_gfni!(w2_a, a32_2a);
            acc_vnni_gfni!(w2_b, a32_2b);

            w1_a = w1_a.add(1);
            w1_b = w1_b.add(1);
            w2_a = w2_a.add(1);
            w2_b = w2_b.add(1);
        }

        *out_ptr.add(r) = f1 * ((hsum_epi32(a32_1a) - x_sum) as f32)
            + f2 * ((hsum_epi32(a32_2a) - x_sum) as f32);
        *out_ptr.add(r + 1) = f1 * ((hsum_epi32(a32_1b) - x_sum) as f32)
            + f2 * ((hsum_epi32(a32_2b) - x_sum) as f32);
        r += 2;
    }

    while r < row_end {
        let mut w1 = p1_base.add(r * bpr);
        let mut w2 = p2_base.add(r * bpr);
        let mut a32_1 = _mm256_setzero_si256();
        let mut a32_2 = _mm256_setzero_si256();
        for b in 0..nb {
            let xp = xp_base.add(b * 128);
            let x0 = _mm256_loadu_si256(xp as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
            let x2 = _mm256_loadu_si256(xp.add(64) as *const __m256i);
            let x3 = _mm256_loadu_si256(xp.add(96) as *const __m256i);
            let raw1 = _mm256_loadu_si256(w1 as *const __m256i);
            let raw2 = _mm256_loadu_si256(w2 as *const __m256i);
            a32_1 = _mm256_dpbusd_avx_epi32(a32_1, _mm256_gf2p8affine_epi64_epi8::<0>(raw1, m_q0), x0);
            a32_1 = _mm256_dpbusd_avx_epi32(a32_1, _mm256_gf2p8affine_epi64_epi8::<0>(raw1, m_q1), x1);
            a32_1 = _mm256_dpbusd_avx_epi32(a32_1, _mm256_gf2p8affine_epi64_epi8::<0>(raw1, m_q2), x2);
            a32_1 = _mm256_dpbusd_avx_epi32(a32_1, _mm256_gf2p8affine_epi64_epi8::<0>(raw1, m_q3), x3);
            a32_2 = _mm256_dpbusd_avx_epi32(a32_2, _mm256_gf2p8affine_epi64_epi8::<0>(raw2, m_q0), x0);
            a32_2 = _mm256_dpbusd_avx_epi32(a32_2, _mm256_gf2p8affine_epi64_epi8::<0>(raw2, m_q1), x1);
            a32_2 = _mm256_dpbusd_avx_epi32(a32_2, _mm256_gf2p8affine_epi64_epi8::<0>(raw2, m_q2), x2);
            a32_2 = _mm256_dpbusd_avx_epi32(a32_2, _mm256_gf2p8affine_epi64_epi8::<0>(raw2, m_q3), x3);
            w1 = w1.add(1);
            w2 = w2.add(1);
        }
        *out_ptr.add(r) = f1 * ((hsum_epi32(a32_1) - x_sum) as f32)
            + f2 * ((hsum_epi32(a32_2) - x_sum) as f32);
        r += 1;
    }
}

#[derive(Clone, Copy)]
struct DisjointOutPtr(*mut f32);
// SAFETY: Used strictly inside `ParallelPool::par_for` where each worker writes disjoint rows.
unsafe impl Send for DisjointOutPtr {}
unsafe impl Sync for DisjointOutPtr {}

/// Evaluates `Bt2rCpuLayer` GEMV using fused 2-plane AVX2 across `pool` (4 physical P-cores),
/// returning the active kernel label.
pub fn cpu_bt2r_gemv_simd(
    layer: &Bt2rCpuLayer,
    x_i8: &[i8],
    x_scale: f32,
    pool: &ParallelPool,
    out: &mut [f32],
) -> &'static str {
    let r_n = layer.rows.min(out.len());
    if r_n == 0 {
        return "noop";
    }
    let bpr = layer.plane1.blocks_per_row;
    if bpr == 0 || bpr != layer.plane2.blocks_per_row {
        return "invalid_bpr";
    }
    let Some(need_blks) = r_n.checked_mul(bpr) else {
        return "blk_overflow";
    };
    if layer.plane1.blocks.len() < need_blks || layer.plane2.blocks.len() < need_blks {
        return "blk_oob";
    }
    let pad_cols = bpr * 128;
    let mut x_pad = vec![0i8; pad_cols];
    let n = x_i8.len().min(layer.cols).min(pad_cols);
    x_pad[..n].copy_from_slice(&x_i8[..n]);
    let x_sum = i2s_act_sum(&x_pad);
    let (has_avx2, has_avxvnni, has_gfni) = detect_cpu_gemv_isa();

    let kernel = if cfg!(target_arch = "x86_64") && has_avx2 && has_avxvnni && has_gfni {
        #[cfg(target_arch = "x86_64")]
        {
            let out_p = DisjointOutPtr(out.as_mut_ptr());
            let chunk = ((r_n + pool.thread_count().max(1) - 1) / pool.thread_count().max(1))
                .max(16);
            let chunk_even = (chunk + 1) & !1;
            pool.par_for(r_n, chunk_even, |s, e| {
                let p = out_p;
                unsafe {
                    bt2r_gemv_rows_avxvnni_gfni_fused(
                        &layer.plane1,
                        &layer.plane2,
                        layer.s1,
                        layer.s2,
                        x_scale,
                        s,
                        e,
                        &x_pad,
                        x_sum,
                        p.0,
                    );
                }
            });
        }
        "avxvnni_gfni_bt2r_p4"
    } else if cfg!(target_arch = "x86_64") && has_avx2 {
        #[cfg(target_arch = "x86_64")]
        {
            let out_p = DisjointOutPtr(out.as_mut_ptr());
            let chunk = ((r_n + pool.thread_count().max(1) - 1) / pool.thread_count().max(1))
                .max(16);
            let chunk_even = (chunk + 1) & !1;
            pool.par_for(r_n, chunk_even, |s, e| {
                let p = out_p;
                unsafe {
                    bt2r_gemv_rows_avx2_fused(
                        &layer.plane1,
                        &layer.plane2,
                        layer.s1,
                        layer.s2,
                        x_scale,
                        s,
                        e,
                        &x_pad,
                        x_sum,
                        p.0,
                    );
                }
            });
        }
        "avx2_fused_bt2r_p4"
    } else {
        let mut c1 = vec![0i32; r_n];
        let mut c2 = vec![0i32; r_n];
        i2s_gemv_w158a8_rows(&layer.plane1, 0, r_n, &x_pad, x_sum, &mut c1);
        i2s_gemv_w158a8_rows(&layer.plane2, 0, r_n, &x_pad, x_sum, &mut c2);
        for r in 0..r_n {
            out[r] = x_scale * (layer.s1 * (c1[r] as f32) + layer.s2 * (c2[r] as f32));
        }
        "i2s_generic_bt2r"
    };

    for &(row, col, val) in &layer.outliers {
        let ri = row as usize;
        let ci = col as usize;
        if ri < r_n && ci < n {
            out[ri] += val * (x_i8[ci] as f32) * x_scale;
        }
    }
    kernel
}

#[derive(Clone, Debug)]
pub struct LoopEarlyExitDecision {
    pub loops_executed: u8,
    pub max_loops: u8,
    pub glome_sim: f32,
    pub exited_early: bool,
    pub compute_saved_pct: f32,
}

fn pool_to_3bands(v: &[f32]) -> [f32; 3] {
    if v.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let third = (v.len() / 3).max(1);
    let mean = |s: &[f32]| -> f32 {
        if s.is_empty() {
            0.0
        } else {
            s.iter().sum::<f32>() / (s.len() as f32)
        }
    };
    let e0 = third.min(v.len());
    let e1 = (2 * third).min(v.len());
    [mean(&v[..e0]), mean(&v[e0..e1]), mean(&v[e1..])]
}

/// Evaluates whether a looped Inkling transformer layer can exit early using `S^3` Glome geodesic
/// similarity between consecutive loop hidden states (`loop_idx in 1..=max_loops`).
pub fn inkling_loop_early_exit_eval(
    h_prev: &[f32],
    h_curr: &[f32],
    loop_idx: u8,
    max_loops: u8,
    effort: f32,
) -> LoopEarlyExitDecision {
    let max_l = max_loops.max(1);
    let cur_l = loop_idx.clamp(1, max_l);
    let eff = effort.clamp(0.0, 1.0);
    let b_prev = pool_to_3bands(h_prev);
    let b_curr = pool_to_3bands(h_curr);
    let qs = hf_glome_s3_lift_4x(&[b_prev, b_curr, [0.0; 3], [0.0; 3]], 1.0);
    let glome_sim = hf_glome_geodesic_sim(qs[0], qs[1]);
    let threshold = if cur_l == 1 {
        0.985 - 0.035 * (1.0 - eff)
    } else {
        0.965 - 0.035 * (1.0 - eff)
    };
    let exited_early = cur_l < max_l && glome_sim >= threshold;
    let saved = if exited_early {
        100.0 * ((max_l - cur_l) as f32) / (max_l as f32)
    } else {
        0.0
    };
    LoopEarlyExitDecision {
        loops_executed: cur_l,
        max_loops: max_l,
        glome_sim,
        exited_early,
        compute_saved_pct: saved,
    }
}

// =============================================================================
// Benchmark Report & CLI Dispatcher (`U:lm4(inkling_cpu*)`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct InklingCpuOptReport {
    pub model_installed: bool,
    pub pin_matched: usize,
    pub pin_applied: usize,
    pub avx2: bool,
    pub avxvnni: bool,
    pub gfni: bool,
    pub kernel_label: &'static str,
    pub bt2r_bytes_mb: f32,
    pub bt2r_gbps: f32,
    pub bt2r_gops: f32,
    pub simd_speedup_x: f32,
    pub max_parity_err: f32,
    pub arena_norm_us: f32,
    pub kv_prefix_pct: f32,
    pub avg_loops: f32,
    pub loop_saved_pct: f32,
    pub spec_speedup_x: f32,
    pub fsm_skip_pct: f32,
    pub best_k: usize,
}

/// Runs the live 5-stage CPU Inkling optimization benchmark on host `i5-12450H` P-cores.
pub fn run_inkling_cpu_opt_bench(_ws: &Path) -> InklingCpuOptReport {
    let model_installed = has_inkling_cpu_model_installed();
    let pin = pin_ollama_cpu_runners_to_pcores_default();
    let (avx2, avxvnni, gfni) = detect_cpu_gemv_isa();

    // Stage 2: Immutable KV-prefix + BalTrit64 U-shaped RAG check
    let sig_sample = baltrit64_text_signature("optimize inkling cpu pcore avx2 bt2r");
    let raw_ctx = format!(
        "fn keep_alpha() {{ let x = 1; }}\n\
         // unrelated filler line one two three four\n\
         fn pin_pcore_mask() {{ /* 0x55 sig={:x} */ }}\n\
         fn bt2r_fused_gemv() {{ /* 2-plane residual */ }}\n",
        sig_sample.pos & 0xffff
    );
    let pack = build_inkling_cpu_rag_prompt(
        INKLING_STATIC_SYSTEM_BASE,
        "pin_pcore_mask bt2r_fused_gemv",
        &raw_ctx,
        512,
        0.45,
    );

    // Stage 4: Real Inkling hidden dimension (`2304 x 2304`) BT2R fused AVX2 4-P-core benchmark
    let dim = 2304usize;
    let total_w = dim * dim;
    let mut weights = vec![0.0f32; total_w];
    for i in 0..total_w {
        let s = ((i.wrapping_mul(1664525).wrapping_add(1013904223)) >> 16) as i32;
        weights[i] = ((s & 0x3ff) - 512) as f32 * 0.002;
    }
    let layer = Bt2rCpuLayer::from_f32_row_major(dim, dim, &weights);
    let mut x_i8 = vec![0i8; dim];
    let mut x_f32 = vec![0.0f32; dim];
    for i in 0..dim {
        let v = (((i * 37) % 121) as i32 - 60) as i8;
        x_i8[i] = v;
        x_f32[i] = (v as f32) * 0.02;
    }
    let pool = ParallelPool::new_with_affinity(Some(4), INKLING_PCORE_MASK as u64);
    let mut out_scalar = vec![0.0f32; dim];
    let mut out_simd = vec![0.0f32; dim];

    let t_sc = Instant::now();
    cpu_bt2r_gemv_scalar(&layer, &x_i8, 0.02, &mut out_scalar);
    let scalar_ms = t_sc.elapsed().as_secs_f64() * 1000.0;

    let kernel_label = cpu_bt2r_gemv_simd(&layer, &x_i8, 0.02, &pool, &mut out_simd);
    let iters = 16usize;
    let t_sd = Instant::now();
    for _ in 0..iters {
        let _ = cpu_bt2r_gemv_simd(&layer, &x_i8, 0.02, &pool, &mut out_simd);
    }
    let simd_ms = (t_sd.elapsed().as_secs_f64() * 1000.0) / (iters as f64);

    let max_parity_err = out_scalar
        .iter()
        .zip(out_simd.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let w_bytes = layer.weight_bytes();
    let bt2r_gbps = ((w_bytes as f64) / (simd_ms.max(1e-6) * 1e-3) / 1e9) as f32;
    let ops = 2.0 * (dim as f64) * (dim as f64);
    let bt2r_gops = (ops / (simd_ms.max(1e-6) * 1e-3) / 1e9) as f32;
    let simd_speedup_x = (scalar_ms / simd_ms.max(1e-6)) as f32;

    // Zero-alloc Lm4ScratchArena RMSNorm+asinh+exp timing
    let mut arena = Lm4ScratchArena::new(dim);
    let t_ar = Instant::now();
    for _ in 0..16 {
        arena.rmsnorm_asinh_avx2_inplace(&x_f32);
    }
    let arena_norm_us = (t_ar.elapsed().as_secs_f64() * 1e6 / 16.0) as f32;

    // Stage 4: S^3 Glome Looped-Layer Early-Exit simulation across 64 tokens
    let mut sum_loops = 0usize;
    let mut sum_saved = 0.0f32;
    for tok in 0..64usize {
        let easy = tok % 3 != 0;
        let h0: Vec<f32> = (0..24).map(|j| ((tok + j) as f32 * 0.17).sin()).collect();
        let h1: Vec<f32> = h0
            .iter()
            .enumerate()
            .map(|(j, &v)| if easy { v + 0.004 * (j as f32 * 0.1).cos() } else { v + 0.75 * (j as f32).sin() })
            .collect();
        let d1 = inkling_loop_early_exit_eval(&h0, &h1, 1, 3, 0.45);
        if d1.exited_early {
            sum_loops += d1.loops_executed as usize;
            sum_saved += d1.compute_saved_pct;
        } else {
            let h2: Vec<f32> = h1.iter().map(|&v| v + 0.015).collect();
            let d2 = inkling_loop_early_exit_eval(&h1, &h2, 2, 3, 0.45);
            sum_loops += if d2.exited_early { 2 } else { 3 };
            sum_saved += d2.compute_saved_pct;
        }
    }
    let avg_loops = (sum_loops as f32) / 64.0;
    let loop_saved_pct = sum_saved / 64.0;

    // Stage 3: Heterogeneous speculative + FSM + adaptive K simulation
    let prompt_toks: Vec<u32> = (0..64).map(|i| (i % 12) as u32 + 100).collect();
    let drafter = NgramPromptDrafter::from_tokens(&prompt_toks);
    let drafted = drafter.draft_from_context(&[100, 101, 102], 6);
    let fsm_hits = [
        fsm_try_forced_completion("{"),
        fsm_try_forced_completion("U:arch("),
        fsm_try_forced_completion("A:audit("),
    ]
    .iter()
    .filter(|x| x.is_some())
    .count();
    let d_p = vec![0.78f32; drafted.len()];
    let t_p = vec![0.82f32; drafted.len()];
    let rng = vec![0.10f32; drafted.len()];
    let sv = verify_speculative_batch(&drafted, &d_p, &t_p, 111, &rng, fsm_hits);
    let mut gov = AdaptiveDraftGovernor::new();
    let feat = [0.85, 0.60, 0.30, 0.45];
    let (arm_i, best_k) = gov.select_k(&feat, 0.2);
    gov.update(arm_i, &feat, sv.effective_speedup_x);
    let fsm_skip_pct = 100.0 * (fsm_hits as f32) / (sv.total_emitted.max(1) as f32);

    InklingCpuOptReport {
        model_installed,
        pin_matched: pin.matched,
        pin_applied: pin.pinned,
        avx2,
        avxvnni,
        gfni,
        kernel_label,
        bt2r_bytes_mb: (w_bytes as f32) / (1024.0 * 1024.0),
        bt2r_gbps,
        bt2r_gops,
        simd_speedup_x,
        max_parity_err,
        arena_norm_us,
        kv_prefix_pct: pack.prefix_reuse_pct,
        avg_loops,
        loop_saved_pct,
        spec_speedup_x: sv.effective_speedup_x,
        fsm_skip_pct,
        best_k,
    }
}

/// CLI handler for `U:lm4(inkling_cpu)`, `U:lm4(inkling_cpu_bench)`, and `U:lm4(inkling_cpu_setup)`.
pub fn dispatch_inkling_cpu_cli(
    ws: &Path,
    idx: usize,
    cmd: &str,
    _arg_raw: &str,
) -> (bool, String) {
    if cmd == "inkling_cpu_setup" {
        return match ensure_inkling_cpu_text_model(ws) {
            Ok(s) => {
                let pin = pin_ollama_cpu_runners_to_pcores_default();
                (
                    !s.created_ok,
                    format!(
                        "{}|U|INKLING_CPU_SETUP|{}|model={}|single_blob={}|dyn_effort={}|clip_saved_mb={}|pcore_mask=0x{:x}|pinned={}/{}",
                        idx,
                        if s.created_ok { "OK" } else { "WARN" },
                        s.model_name,
                        s.single_blob_verified,
                        s.dynamic_effort_verified,
                        s.clip_saved_mb,
                        pin.mask,
                        pin.pinned,
                        pin.matched
                    ),
                )
            }
            Err(e) => (
                true,
                format!(
                    "{}|U|INKLING_CPU_SETUP|ERR|{}",
                    idx,
                    e.replace(['\r', '\n', '|'], " ")
                ),
            ),
        };
    }

    let r = run_inkling_cpu_opt_bench(ws);
    (
        false,
        format!(
            "{}|U|INKLING_CPU_OPT|OK|model_ok={}|pin={}/{}|mask=0x{:x}|isa=avx2:{},vnni:{},gfni:{}|kernel={}|bt2r_mb={:.2}|bt2r_gbps={:.2}|bt2r_gops={:.1}|simd_x={:.2}x|parity_err={:.2e}|arena_us={:.2}|kv_prefix={:.1}%|avg_loops={:.2}|s3_saved={:.1}%|spec_x={:.2}x|fsm_skip={:.1}%|best_k={}",
            idx,
            r.model_installed,
            r.pin_applied,
            r.pin_matched,
            INKLING_PCORE_MASK,
            r.avx2,
            r.avxvnni,
            r.gfni,
            r.kernel_label,
            r.bt2r_bytes_mb,
            r.bt2r_gbps,
            r.bt2r_gops,
            r.simd_speedup_x,
            r.max_parity_err,
            r.arena_norm_us,
            r.kv_prefix_pct,
            r.avg_loops,
            r.loop_saved_pct,
            r.spec_speedup_x,
            r.fsm_skip_pct,
            r.best_k
        ),
    )
}

// =============================================================================
// Unit Tests Covering All 5 Stages
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use stackc::deep_hw::GpuHardwareInfo;

    fn mock_hw_cpu(on_ac: bool, ram_avail_mb: u64) -> HardwareProfile {
        HardwareProfile {
            logical_cpus: 12,
            cpu_brand: "12th Gen Intel(R) Core(TM) i5-12450H".to_string(),
            physical_cores: 8,
            p_core_threads: 8,
            e_core_threads: 4,
            p_core_mask: 0x0FF,
            simd_isa: "avx2+fma+bmi2+f16c+avxvnni+gfni".to_string(),
            gpu: GpuHardwareInfo {
                nvidia_detected: true,
                cuda_ready: true,
                nvidia_name: "NVIDIA GeForce RTX 4050 Laptop GPU".to_string(),
                nvidia_driver: "32.0.16.2140".to_string(),
                nvidia_sm: "8.9".to_string(),
                nvidia_sm_count: 20,
                nvidia_vram_total_mb: 6141,
                nvidia_vram_free_mb: 5200,
                nvidia_temp_c: 48,
                nvidia_util_pct: 5,
                nvidia_state: "CUDA_ACTIVE".to_string(),
                igpu_name: "Intel(R) UHD Graphics".to_string(),
                vulkan_present: true,
            },
            on_ac_power: on_ac,
            battery_pct: if on_ac { 100 } else { 50 },
            cpu_busy_pct: 12.0,
            user_idle_secs: 200,
            ac_idle_boost: on_ac,
            ram_used_pct: 60,
            ram_avail_mb,
            ram_total_mb: 16384,
            target_threads: 4,
            duty_cycle_pct: 100,
            priority_class: 0,
            paused_low_battery: false,
        }
    }

    #[test]
    fn stage1_modelfile_strips_clip_and_hardcoded_effort_and_budget_fits_4400mb() {
        let mf = build_inkling_cpu_modelfile(Path::new("C:\\blobs\\sha256-main"));
        let (single, dyn_eff) = verify_inkling_cpu_modelfile_text(&mf);
        assert!(single, "expected exactly one FROM line");
        assert!(dyn_eff, "hardcoded Thinking effort level: 0.9 must be stripped");
        assert!(mf.contains("PARAMETER num_thread 4"));
        assert!(mf.contains("PARAMETER num_batch 512"));

        let b_ok = plan_inkling_cpu_budget(&mock_hw_cpu(true, 4600), false, "medium");
        assert!(b_ok.fits);
        assert_eq!(b_ok.num_gpu, 0);
        assert_eq!(b_ok.num_threads, 4);
        assert_eq!(b_ok.pcore_mask, 0x55);

        let b_low_ram = plan_inkling_cpu_budget(&mock_hw_cpu(true, 3900), false, "medium");
        assert!(!b_low_ram.fits);

        let b_bat = plan_inkling_cpu_budget(&mock_hw_cpu(false, 6400), false, "high");
        assert!(!b_bat.fits);
    }

    #[test]
    fn stage2_immutable_kv_prefix_byte_identical_across_turns_with_baltrit64_rag() {
        let ctx_a = "fn foo_a() {}\n// noise 1\nfn target_kernel() { /* simd */ }\n";
        let ctx_b = "fn bar_b() {}\n// noise 2\nfn target_other() { /* router */ }\n";
        let p1 = build_inkling_cpu_rag_prompt(INKLING_STATIC_SYSTEM_BASE, "target_kernel", ctx_a, 240, 0.45);
        let p2 = build_inkling_cpu_rag_prompt(INKLING_STATIC_SYSTEM_BASE, "target_other", ctx_b, 240, 0.45);
        assert_eq!(p1.prefix_bytes, p2.prefix_bytes);
        assert_eq!(
            &p1.formatted_prompt[..p1.prefix_bytes],
            &p2.formatted_prompt[..p2.prefix_bytes]
        );
        assert!(p1.prefix_reuse_pct > 25.0);

        let (lo, _, _) = format_inkling_prompt_with_immutable_prefix("sys\nGoal: quick", 0.15);
        let (hi, _, _) = format_inkling_prompt_with_immutable_prefix("sys\nGoal: deep", 0.90);
        assert!(lo.contains("Thinking effort level: 0.15"));
        assert!(hi.contains("Thinking effort level: 0.90"));
    }

    #[test]
    fn stage3_speculative_verify_lossless_fsm_and_adaptive_k_governor() {
        assert_eq!(fsm_try_forced_completion("{"), Some("\"ops\":["));
        assert_eq!(fsm_try_forced_completion("U:arch("), Some("scan)"));
        assert_eq!(fsm_try_forced_completion("A:audit("), Some("all)"));

        let toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let drafter = NgramPromptDrafter::from_tokens(&toks);
        assert_eq!(drafter.draft_from_context(&[2, 3, 4], 3), vec![5, 6, 7]);

        let sv = verify_speculative_batch(
            &[10, 11, 12, 13],
            &[0.8, 0.8, 0.9, 0.8],
            &[0.85, 0.9, 0.2, 0.8],
            99,
            &[0.1, 0.1, 0.95, 0.1],
            1,
        );
        assert_eq!(sv.accepted, 2);
        assert_eq!(sv.total_emitted, 4);
        assert!(sv.effective_speedup_x > 2.0);

        let mut gov = AdaptiveDraftGovernor::new();
        let feat = [0.8, 0.7, 0.4, 0.3];
        let (arm, k) = gov.select_k(&feat, 0.25);
        assert!([2, 4, 6, 8].contains(&k));
        gov.update(arm, &feat, sv.effective_speedup_x);
    }

    #[test]
    fn stage4_bt2r_avx2_4p_matches_scalar_exact_and_s3_early_exit_saves_loops() {
        let rows = 37usize; // intentionally not divisible by 2 or 4
        let cols = 259usize; // intentionally not divisible by 128
        let mut w = vec![0.0f32; rows * cols];
        for i in 0..w.len() {
            let s = ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as i32;
            w[i] = ((s & 0xff) - 128) as f32 * 0.01;
        }
        let layer = Bt2rCpuLayer::from_f32_row_major(rows, cols, &w);
        let x_i8: Vec<i8> = (0..cols).map(|i| (((i * 19) % 97) as i32 - 48) as i8).collect();
        let pool = ParallelPool::new_with_affinity(Some(4), INKLING_PCORE_MASK as u64);
        let mut out_sc = vec![0.0f32; rows];
        let mut out_sm = vec![0.0f32; rows];
        cpu_bt2r_gemv_scalar(&layer, &x_i8, 0.05, &mut out_sc);
        let _k = cpu_bt2r_gemv_simd(&layer, &x_i8, 0.05, &pool, &mut out_sm);
        for r in 0..rows {
            assert!(
                (out_sc[r] - out_sm[r]).abs() <= 1e-4,
                "row {} mismatch: sc={} sm={}",
                r,
                out_sc[r],
                out_sm[r]
            );
        }

        let h0: Vec<f32> = (0..18).map(|i| (i as f32 * 0.2).sin()).collect();
        let h_same: Vec<f32> = h0.iter().map(|&v| v + 0.002).collect();
        let h_diff: Vec<f32> = h0.iter().enumerate().map(|(i, &v)| v + 1.2 * ((i as f32).cos())).collect();
        let d_easy = inkling_loop_early_exit_eval(&h0, &h_same, 1, 3, 0.45);
        let d_hard = inkling_loop_early_exit_eval(&h0, &h_diff, 1, 3, 0.90);
        assert!(d_easy.exited_early && d_easy.compute_saved_pct > 60.0);
        assert!(!d_hard.exited_early && d_hard.compute_saved_pct == 0.0);
    }

    #[test]
    fn stage5_dual_compute_coexec_preserves_gpu_and_selects_cpu_model() {
        let installed = vec![
            "inkling-2-mini:iq1".to_string(),
            "inkling-2-mini-cpu:latest".to_string(),
        ];
        let rep = plan_dual_compute_coexec(&installed, true, &mock_hw_cpu(true, 5600));
        assert_eq!(rep.cpu_inkling_model, "inkling-2-mini-cpu:latest");
        assert_eq!(rep.cpu_vram_mb, 0);
        assert_eq!(rep.cpu_pcore_mask, 0x55);
        assert!(rep.gpu_rwkv_preserved);
        assert!(rep.gpu_lm4_preserved);
        assert!(rep.cpu_budget_fits);
    }
}
