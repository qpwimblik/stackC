//! Small-Data `BalTrit64`-Indexed Neural Notes Engine (`DEEP_CALC_NEURAL_NOTES.txt`).
//!
//! Pure Rust `std` leaf module (`fan_out = 2`: `altbt_swar`, `deep_io`; `cycles = 0`).
//! Keeps an ultra-compact (`<= 64` atomic notes, `<= 16 KB` disk, `< 1 KB` RAM `BalTrit64` L1 index)
//! distilled working memory populated from user rules, KB lines, 8-Brain & 32-bit Coworker
//! directives, HF Conic guidance, SOTA deltas, and verified AlphaEvolve wins.

use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use stackc::altbt_swar::{baltrit64_text_signature, BalTrit64};
use stackc::deep_io::{now_secs, read_text_lossy, read_text_with_backup, sanitize_field, write_durable_with_backup};

pub const NEURAL_NOTES_FILE: &str = "DEEP_CALC_NEURAL_NOTES.txt";
pub const MAX_NEURAL_NOTES: usize = 64;
pub const MAX_NEURAL_NOTES_BYTES: usize = 16 * 1024;
pub const MAX_NOTE_BODY_CHARS: usize = 150;

#[derive(Clone, Debug)]
pub struct NeuralNote {
    pub id: String,
    pub domain: String,
    pub source: String,
    pub op: String,
    pub score: f32,
    pub uses: u32,
    pub pinned: bool,
    pub ts: u64,
    pub trit_sig: BalTrit64,
    pub body: String,
}

#[derive(Clone, Debug, Default)]
pub struct NeuralNotesSummary {
    pub count: usize,
    pub pinned: usize,
    pub bytes: usize,
    pub trit_covered: usize,
    pub distill_runs: u64,
}

#[derive(Default)]
struct CachedNotes {
    path_key: String,
    modified_ns: u128,
    file_len: u64,
    distill_runs: u64,
    notes: Vec<NeuralNote>,
}

static NOTES_CACHE: OnceLock<Mutex<CachedNotes>> = OnceLock::new();

fn fnv1a_hex12(s: &str) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    format!("{:012x}", h & 0xFFFF_FFFF_FFFF)
}

fn normalize_note_for_sig(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for tok in raw.split(|c: char| c.is_whitespace() || c == '|') {
        if tok.is_empty() {
            continue;
        }
        let low = tok.to_ascii_lowercase();
        let volatile = low.starts_with("ts=")
            || low.starts_with("upd_ts=")
            || low.starts_with("cycle=")
            || low.starts_with("runs=")
            || low.starts_with("evals=")
            || low.starts_with("scans=")
            || low.starts_with("steps=");
        if volatile {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

fn clean_note_text(s: &str, max_chars: usize) -> String {
    let clean = sanitize_field(s).replace(['|', '\r', '\n'], " ");
    let mut collapsed = String::with_capacity(clean.len().min(max_chars));
    let mut prev_ws = true;
    for ch in clean.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    collapsed.trim().chars().take(max_chars).collect()
}

fn file_stamp(p: &Path) -> (u128, u64) {
    let target = if p.is_file() {
        p.to_path_buf()
    } else {
        let bak = p.with_extension("txt.bak");
        if bak.is_file() {
            bak
        } else {
            return (0, 0);
        }
    };
    match fs::metadata(&target) {
        Ok(m) => {
            let mod_ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            (mod_ns, m.len())
        }
        Err(_) => (0, 0),
    }
}

fn parse_notes_text(txt: &str) -> (u64, Vec<NeuralNote>) {
    let mut distill_runs = 0u64;
    let mut notes = Vec::new();
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCNN1|") {
            for kv in rest.split('|') {
                if let Some(("distill", v)) = kv.split_once('=') {
                    distill_runs = v.parse().unwrap_or(0);
                }
            }
            continue;
        }
        let Some(rest) = tr.strip_prefix("NOTE|") else {
            continue;
        };
        let mut id = String::new();
        let mut domain = String::from("engine");
        let mut source = String::from("distill");
        let mut op = String::new();
        let mut score = 0.70_f32;
        let mut uses = 1_u32;
        let mut pinned = false;
        let mut ts = 0_u64;
        let mut tp = 0_u64;
        let mut tn = 0_u64;
        let mut body = String::new();
        for kv in rest.split('|') {
            if let Some((k, v)) = kv.split_once('=') {
                match k {
                    "id" => id = v.to_string(),
                    "dom" => domain = v.to_string(),
                    "src" => source = v.to_string(),
                    "op" => op = v.to_string(),
                    "sc" => score = v.parse().unwrap_or(0.70),
                    "u" => uses = v.parse().unwrap_or(1),
                    "pin" => pinned = v == "1" || v == "true",
                    "ts" => ts = v.parse().unwrap_or(0),
                    "tp" => tp = u64::from_str_radix(v, 16).unwrap_or(0),
                    "tn" => tn = u64::from_str_radix(v, 16).unwrap_or(0),
                    "body" => body = v.to_string(),
                    _ => {}
                }
            }
        }
        if !body.is_empty() {
            let sig = if tp == 0 && tn == 0 {
                baltrit64_text_signature(&normalize_note_for_sig(&format!("{} {} {}", domain, op, body)))
            } else {
                BalTrit64::new(tp, tn)
            };
            if id.is_empty() {
                id = fnv1a_hex12(&format!("{}|{}", domain, body));
            }
            notes.push(NeuralNote {
                id,
                domain,
                source,
                op,
                score: score.clamp(0.05, 1.0),
                uses,
                pinned,
                ts,
                trit_sig: sig,
                body,
            });
        }
    }
    (distill_runs, notes)
}

/// Invalidates the in-memory `DEEP_CALC_NEURAL_NOTES.txt` cache.
pub fn invalidate_notes_cache() {
    let mu = NOTES_CACHE.get_or_init(|| Mutex::new(CachedNotes::default()));
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    guard.modified_ns = 0;
    guard.file_len = 0;
    guard.notes.clear();
}

/// Loads all neural notes from `DEEP_CALC_NEURAL_NOTES.txt` using the mtime-keyed RAM cache.
pub fn load_neural_notes(ws: &Path) -> Vec<NeuralNote> {
    let p = ws.join(NEURAL_NOTES_FILE);
    let key = p.to_string_lossy().into_owned();
    let (mod_ns, file_len) = file_stamp(&p);
    let mu = NOTES_CACHE.get_or_init(|| Mutex::new(CachedNotes::default()));
    let mut guard = match mu.lock() {
        Ok(g) => g,
        Err(p_err) => p_err.into_inner(),
    };
    if guard.path_key == key && guard.modified_ns == mod_ns && guard.file_len == file_len && mod_ns != 0 {
        return guard.notes.clone();
    }
    let (distill_runs, notes) = match read_text_with_backup(&p, "DCNN1|") {
        Some((txt, _)) => parse_notes_text(&txt),
        None => (0, Vec::new()),
    };
    guard.path_key = key;
    guard.modified_ns = mod_ns;
    guard.file_len = file_len;
    guard.distill_runs = distill_runs;
    guard.notes = notes.clone();
    notes
}

fn serialize_notes(notes: &[NeuralNote], distill_runs: u64) -> String {
    let mut lines = Vec::with_capacity(notes.len() + 2);
    lines.push(format!(
        "DCNN1|ver=1|ts={}|count={}|distill={}",
        now_secs(),
        notes.len(),
        distill_runs
    ));
    for n in notes {
        lines.push(format!(
            "NOTE|id={}|dom={}|src={}|op={}|sc={:.3}|u={}|pin={}|ts={}|tp={:016x}|tn={:016x}|body={}",
            n.id,
            n.domain,
            n.source,
            n.op,
            n.score,
            n.uses,
            usize::from(n.pinned),
            n.ts,
            n.trit_sig.pos,
            n.trit_sig.neg,
            n.body
        ));
    }
    lines.join("\n") + "\n"
}

fn enforce_notes_budget(notes: &mut Vec<NeuralNote>, distill_runs: u64) -> String {
    notes.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| b.ts.cmp(&a.ts))
    });
    if notes.len() > MAX_NEURAL_NOTES {
        notes.truncate(MAX_NEURAL_NOTES);
    }
    loop {
        let ser = serialize_notes(notes, distill_runs);
        if ser.len() <= MAX_NEURAL_NOTES_BYTES || notes.len() <= 1 {
            return ser;
        }
        // Evict lowest-priority unpinned note first; fall back to tail if all pinned.
        if let Some(pos) = notes.iter().rposition(|n| !n.pinned) {
            notes.remove(pos);
        } else {
            notes.pop();
        }
    }
}

fn save_neural_notes(ws: &Path, notes: &mut Vec<NeuralNote>, distill_runs: u64) -> Result<usize, String> {
    let ser = enforce_notes_budget(notes, distill_runs);
    let bytes = ser.len();
    write_durable_with_backup(&ws.join(NEURAL_NOTES_FILE), ser.as_bytes())?;
    invalidate_notes_cache();
    Ok(bytes)
}

fn upsert_note_in_vec(
    notes: &mut Vec<NeuralNote>,
    domain: &str,
    source: &str,
    op: &str,
    body: &str,
    score: f32,
    pinned: bool,
    ts: u64,
) -> bool {
    let dom = clean_note_text(if domain.trim().is_empty() { "engine" } else { domain }, 24)
        .to_ascii_lowercase();
    let src = clean_note_text(if source.trim().is_empty() { "distill" } else { source }, 24);
    let op_c = clean_note_text(op, 44);
    let body_c = clean_note_text(body, MAX_NOTE_BODY_CHARS);
    if body_c.len() < 12 {
        return false;
    }
    let sig_input = normalize_note_for_sig(&format!("{} {} {}", dom, op_c, body_c));
    let sig = baltrit64_text_signature(&sig_input);
    let id = fnv1a_hex12(&format!("{}|{}", dom, normalize_note_for_sig(&body_c)));
    let sc = score.clamp(0.10, 1.0);

    let first_tok_c = body_c.split_whitespace().next().unwrap_or("");
    if let Some(pos) = notes.iter().position(|n| {
        let first_tok_n = n.body.split_whitespace().next().unwrap_or("");
        n.domain == dom
            && (n.id == id
                || (!pinned && !n.pinned && !op_c.is_empty() && n.source == src && n.op == op_c)
                || (!pinned
                    && !n.pinned
                    && n.source == src
                    && first_tok_c.starts_with("evo_")
                    && first_tok_c == first_tok_n)
                || (sig.active_count() >= 10
                    && n.trit_sig.active_count() >= 10
                    && n.trit_sig.cosine_f32(sig) >= 0.80))
    }) {
        let existing = &mut notes[pos];
        existing.id = id;
        existing.source = src;
        if !op_c.is_empty() {
            existing.op = op_c;
        }
        existing.score = existing.score.max(sc);
        existing.uses = existing.uses.saturating_add(1);
        existing.pinned |= pinned;
        existing.ts = ts;
        existing.trit_sig = sig;
        existing.body = body_c;
        return false;
    }

    notes.push(NeuralNote {
        id,
        domain: dom,
        source: src,
        op: op_c,
        score: sc,
        uses: 1,
        pinned,
        ts,
        trit_sig: sig,
        body: body_c,
    });
    true
}

/// Inserts or updates a single compact atomic Neural Note and persists within the `16 KB` budget.
pub fn record_neural_note(
    ws: &Path,
    domain: &str,
    source: &str,
    op: &str,
    body: &str,
    score: f32,
    pinned: bool,
) -> bool {
    let p = ws.join(NEURAL_NOTES_FILE);
    let (distill_runs, mut notes) = match read_text_with_backup(&p, "DCNN1|") {
        Some((txt, _)) => parse_notes_text(&txt),
        None => (0, Vec::new()),
    };
    let ts = now_secs();
    let _added = upsert_note_in_vec(&mut notes, domain, source, op, body, score, pinned, ts);
    save_neural_notes(ws, &mut notes, distill_runs).is_ok()
}

fn infer_domain_from_kv_tag(tag: &str) -> &'static str {
    match tag {
        "ENGINE|" | "HYPERFOCAL|" | "FIBER|" => "hyperfocal",
        "HF_CONIC|" => "hf_conic",
        "SOLVER|" => "solver",
        "ARCH|" | "BUGHUNT|" | "PROOF|" => "arch",
        "BRAINS|" | "COWORKERS32|" | "LM4_256M|" | "ALPHA_EVOLVE|" => "alpha_evolve",
        _ => "engine",
    }
}

/// Rejects empty questions and off-topic ASR noise so only real technical rules get pinned.
pub fn is_technical_work_signal(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 8 || trimmed.ends_with('?') {
        return false;
    }
    const KEYWORDS: &[&str] = &[
        "ecstatica", "spline", "simd", "avx", "cuda", "shader", "ray", "mesh", "limb",
        "render", "tile", "arch", "audit", "bug", "sat", "swar", "trit", "rans", "ptz",
        "rag", "lm4", "rwkv", "inkling", "hyperwin", "hyperdroid", "hyperdos", "hypersing",
        "itsec", "shamir", "aes", "fps", "vrr", "dlss", "audio", "midi", "compiler",
        "optimizer", "vm", "cache", "memory", "kernel", "gpu", "cpu", "wifi", "4g",
        "bluetooth", "sae", "conic", "hyperfocal", "particulate", "fiber", "engine",
        "triangle", "rule", "solver", "proof", "bench", "test", "build", "vision",
        "glome", "foveal", "monolith", "dedup",
    ];
    let low = trimmed.to_ascii_lowercase();
    KEYWORDS.iter().any(|k| low.contains(k))
}

/// Distills compact atomic notes (`<= 150` chars each, `<= 16 KB` total) from workspace telemetry,
/// user rules (`DEEP_CALC_BOT_WORK_SIGNALS.txt`), 8-Brain & 32-bit Coworker directives, HF Conic guidance,
/// SOTA research actions, and verified AlphaEvolve wins.
pub fn distill_neural_notes_from_workspace(ws: &Path) -> NeuralNotesSummary {
    let p = ws.join(NEURAL_NOTES_FILE);
    let (prev_distill, mut notes) = match read_text_with_backup(&p, "DCNN1|") {
        Some((txt, _)) => parse_notes_text(&txt),
        None => (0, Vec::new()),
    };
    notes.retain(|n| {
        !n.body.contains("VERIFIED MULTI-WEEK OPTIMIZATION GOOD RESULTS INBOX")
            && (!matches!(n.source.as_str(), "user_rule" | "bot_chat")
                || is_technical_work_signal(&n.body))
    });
    // Compact legacy duplicate notes keeping pinned/highest-score/newest canonical entry.
    notes.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.score.total_cmp(&a.score))
            .then_with(|| b.ts.cmp(&a.ts))
    });
    let mut compacted: Vec<NeuralNote> = Vec::with_capacity(notes.len());
    for note in notes {
        let note_evo = note
            .body
            .split_whitespace()
            .next()
            .filter(|t| t.starts_with("evo_"));
        let is_dup = compacted.iter().any(|kept| {
            if kept.domain != note.domain || kept.source != note.source {
                return false;
            }
            if !note.op.is_empty() && note.source == "alpha_evolve" && kept.op == note.op {
                return true;
            }
            if let Some(ev) = note_evo {
                let kept_evo = kept
                    .body
                    .split_whitespace()
                    .next()
                    .filter(|t| t.starts_with("evo_"));
                if kept_evo == Some(ev) {
                    return true;
                }
            }
            !note.pinned
                && !kept.pinned
                && note.trit_sig.active_count() >= 10
                && kept.trit_sig.active_count() >= 10
                && note.trit_sig.cosine_f32(kept.trit_sig) >= 0.85
        });
        if !is_dup {
            compacted.push(note);
        }
    }
    let mut notes = compacted;
    let ts = now_secs();

    // 1. Pinned user rules & work directives from SC Bot work signals
    if let Some(sig_txt) = read_text_lossy(&ws.join("DEEP_CALC_BOT_WORK_SIGNALS.txt")) {
        for line in sig_txt.lines().rev().take(8) {
            let mut sub = "engine";
            let mut op = "";
            let mut sum = "";
            for part in line.split('|') {
                if let Some(v) = part.strip_prefix("sub=") {
                    sub = v;
                } else if let Some(v) = part.strip_prefix("op=") {
                    op = v;
                } else if let Some(v) = part.strip_prefix("summary=") {
                    sum = v;
                }
            }
            if is_technical_work_signal(sum) {
                upsert_note_in_vec(&mut notes, sub, "user_rule", op, sum, 0.96, true, ts);
            }
        }
    }

    // 2. Live subsystem summaries from DEEP_CALC_KB.txt
    if let Some(kb_txt) = read_text_lossy(&ws.join("DEEP_CALC_KB.txt")) {
        for tag in ["ENGINE|", "HYPERFOCAL|", "SOLVER|", "ARCH|", "LM4_256M|", "PROOF|"] {
            if let Some(line) = kb_txt.lines().find(|l| l.starts_with(tag)) {
                upsert_note_in_vec(
                    &mut notes,
                    infer_domain_from_kv_tag(tag),
                    "kb",
                    tag.trim_end_matches('|'),
                    line,
                    0.82,
                    false,
                    ts,
                );
            }
        }
    }

    // 3. Top 8x16M Brain directives
    if let Some(br_txt) = read_text_lossy(&ws.join("DEEP_CALC_BRAINS_REPORT.txt")) {
        for line in br_txt.lines().filter(|l| l.starts_with("DIR|")).take(4) {
            let mut role = "brain";
            let mut dsl = "";
            let mut action = line;
            for kv in line.split('|') {
                if let Some(v) = kv.strip_prefix("role=") {
                    role = v;
                } else if let Some(v) = kv.strip_prefix("dsl=") {
                    dsl = v;
                } else if let Some(v) = kv.strip_prefix("action=") {
                    action = v;
                }
            }
            let msg = format!("{}: {}", role, action);
            upsert_note_in_vec(&mut notes, "alpha_evolve", "brain8", dsl, &msg, 0.85, false, ts);
        }
    }

    // 4. Top 2+2x32M Coworker directives
    if let Some(cw_txt) = read_text_lossy(&ws.join("DEEP_CALC_COWORKERS32_REPORT.txt")) {
        for line in cw_txt.lines().filter(|l| l.starts_with("DIR|")).take(2) {
            let mut sub = "engine";
            let mut dsl = "";
            let mut action = line;
            for kv in line.split('|') {
                if let Some(v) = kv.strip_prefix("sub=") {
                    sub = v;
                } else if let Some(v) = kv.strip_prefix("dsl=") {
                    dsl = v;
                } else if let Some(v) = kv.strip_prefix("action=") {
                    action = v;
                }
            }
            upsert_note_in_vec(&mut notes, sub, "coworker32", dsl, action, 0.86, false, ts);
        }
    }

    // 5. HF Conic guidance note
    if let Some(hf_txt) = read_text_lossy(&ws.join("DEEP_CALC_HF_CONIC_RESEARCH.txt")) {
        if let Some(g) = hf_txt.lines().find_map(|l| l.strip_prefix("GUIDANCE|")) {
            upsert_note_in_vec(&mut notes, "hf_conic", "conic", "Y:conic_opt(all)", g, 0.90, false, ts);
        }
    }

    // 6. Latest SOTA action note
    if let Some(sota_txt) = read_text_lossy(&ws.join("DEEP_CALC_SOTA_RESEARCH_LOG.txt")) {
        let mut latest_topic = "sota";
        let mut latest_action = "";
        for l in sota_txt.lines() {
            let tr = l.trim();
            if let Some(t) = tr.strip_prefix("TOPIC=") {
                latest_topic = t.split('|').next().unwrap_or("sota");
            } else if let Some(a) = tr.strip_prefix("ACTION:") {
                latest_action = a.trim();
            }
        }
        if !latest_action.is_empty() {
            upsert_note_in_vec(&mut notes, latest_topic, "sota", "U:evolve(run)", latest_action, 0.89, false, ts);
        }
    }

    // 7. Latest verified optimization wins (GOOD1| structured records only; skip header banners)
    if let Some(gr_txt) = read_text_lossy(&ws.join("DEEP_CALC_GOOD_RESULTS.txt")) {
        let wins: Vec<&str> = gr_txt
            .lines()
            .filter(|l| l.starts_with("GOOD1|"))
            .collect();
        for w in wins.into_iter().rev().take(2) {
            let (mut mission, mut imp, mut tgt, mut finding) = ("win", "", "", "");
            for kv in w.split('|') {
                if let Some(v) = kv.strip_prefix("mission=") { mission = v; }
                else if let Some(v) = kv.strip_prefix("imp_pct=") { imp = v; }
                else if let Some(v) = kv.strip_prefix("target=") { tgt = v; }
                else if let Some(v) = kv.strip_prefix("finding=") { finding = v; }
            }
            if !finding.is_empty() {
                let compact = format!("{} +{}% ({}): {}", mission, imp, tgt, finding);
                upsert_note_in_vec(&mut notes, mission, "good_result", "U:results(status)", &compact, 0.88, false, ts);
            }
        }
    }

    let distill_runs = prev_distill.saturating_add(1);
    let bytes = save_neural_notes(ws, &mut notes, distill_runs).unwrap_or(0);
    let pinned = notes.iter().filter(|n| n.pinned).count();
    let trit_covered = notes.iter().filter(|n| n.trit_sig.active_count() > 0).count();
    NeuralNotesSummary {
        count: notes.len(),
        pinned,
        bytes,
        trit_covered,
        distill_runs,
    }
}

fn note_query_terms(query: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for raw in query.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':') {
        if raw.len() < 3 {
            continue;
        }
        let low = raw.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "the" | "and" | "for" | "with" | "that" | "this" | "from" | "into" | "are" | "you"
        ) {
            continue;
        }
        if seen.insert(low.clone()) {
            terms.push(low);
            if terms.len() >= 14 {
                break;
            }
        }
    }
    terms
}

fn note_lex_score(note: &NeuralNote, terms: &[String]) -> f32 {
    if terms.is_empty() {
        return 0.0;
    }
    let hay = format!("{} {} {}", note.domain, note.op, note.body).to_ascii_lowercase();
    let mut w_sum = 0.0_f32;
    let mut w_hit = 0.0_f32;
    for t in terms {
        let w = if t.len() >= 6 || t.contains('_') || t.contains(':') {
            2.0_f32
        } else {
            1.0_f32
        };
        w_sum += w;
        if hay.contains(t.as_str()) {
            w_hit += w;
        }
    }
    if w_sum > 0.0 {
        (w_hit / w_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Retrieves top-`k` non-redundant compact Neural Notes via `BalTrit64` cosine + exact lexical match + MMR.
pub fn retrieve_neural_notes(
    ws: &Path,
    query: &str,
    domain_opt: Option<&str>,
    top_k: usize,
) -> Vec<NeuralNote> {
    if top_k == 0 {
        return Vec::new();
    }
    let notes = load_neural_notes(ws);
    if notes.is_empty() {
        return Vec::new();
    }
    let want_k = top_k.min(8);
    let q_sig = baltrit64_text_signature(&normalize_note_for_sig(query));
    let terms = note_query_terms(query);

    let mut scored: Vec<(usize, f32)> = notes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let cos = if q_sig.active_count() > 0 && n.trit_sig.active_count() > 0 {
                q_sig.cosine_f32(n.trit_sig).max(0.0)
            } else {
                0.0
            };
            let lex = note_lex_score(n, &terms);
            let dom_b = if domain_opt == Some(n.domain.as_str()) { 0.08_f32 } else { 0.0 };
            let pin_b = if n.pinned { 0.08_f32 } else { 0.0 };
            let raw = 0.42 * cos + 0.38 * lex + 0.10 * n.score + dom_b + pin_b;
            let adj = if !terms.is_empty() && lex <= 0.0 && !n.pinned {
                raw * 0.45
            } else {
                raw
            };
            (i, adj)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut out: Vec<NeuralNote> = Vec::with_capacity(want_k);
    for (idx, _) in scored {
        if out.len() >= want_k {
            break;
        }
        let cand = &notes[idx];
        let dup = out.iter().any(|prev| {
            prev.trit_sig.active_count() >= 10
                && cand.trit_sig.active_count() >= 10
                && prev.trit_sig.cosine_f32(cand.trit_sig) >= 0.88
        });
        if !dup {
            out.push(cand.clone());
        }
    }
    out
}

/// Formats compact Neural Notes into a character-budgeted block (supporting ascending recency order for RWKV).
pub fn format_neural_notes_block(
    ws: &Path,
    query: &str,
    domain_opt: Option<&str>,
    top_k: usize,
    max_chars: usize,
    rwkv_recency_order: bool,
) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut hits = retrieve_neural_notes(ws, query, domain_opt, top_k);
    if hits.is_empty() {
        return String::new();
    }
    if rwkv_recency_order {
        hits.reverse();
    }
    let mut out = String::new();
    for h in hits {
        let tag = if h.op.is_empty() {
            h.domain.clone()
        } else {
            format!("{} {}", h.domain, h.op)
        };
        let line = format!("- [N:{}]{} {}", tag, if h.pinned { "*" } else { "" }, h.body);
        let need = if out.is_empty() { line.chars().count() } else { 1 + line.chars().count() };
        if out.chars().count() + need > max_chars {
            if out.is_empty() {
                return line.chars().take(max_chars).collect();
            }
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&line);
    }
    out
}

/// Returns compact high-signal note samples for `deep_lm_corpus::sample_training_batch`.
pub fn sample_neural_notes_for_training(
    ws: &Path,
    domain_opt: Option<&str>,
    max_n: usize,
) -> Vec<(String, f32)> {
    if max_n == 0 {
        return Vec::new();
    }
    let notes = load_neural_notes(ws);
    if notes.is_empty() {
        return Vec::new();
    }
    let mut ranked: Vec<&NeuralNote> = notes.iter().collect();
    ranked.sort_by(|a, b| {
        let am = usize::from(domain_opt == Some(a.domain.as_str()));
        let bm = usize::from(domain_opt == Some(b.domain.as_str()));
        bm.cmp(&am)
            .then_with(|| b.pinned.cmp(&a.pinned))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    ranked
        .into_iter()
        .take(max_n)
        .map(|n| (format!("[NOTE:{} {}] {}", n.domain, n.op, n.body), n.score))
        .collect()
}

/// Returns live size, count, pinned count, and `BalTrit64` signature coverage for Neural Notes.
pub fn summarize_neural_notes(ws: &Path) -> NeuralNotesSummary {
    let p = ws.join(NEURAL_NOTES_FILE);
    let notes = load_neural_notes(ws);
    let bytes = fs::metadata(&p)
        .or_else(|_| fs::metadata(p.with_extension("txt.bak")))
        .map(|m| m.len() as usize)
        .unwrap_or(0);
    let mu = NOTES_CACHE.get_or_init(|| Mutex::new(CachedNotes::default()));
    let distill_runs = match mu.lock() {
        Ok(g) => g.distill_runs,
        Err(e) => e.into_inner().distill_runs,
    };
    NeuralNotesSummary {
        count: notes.len(),
        pinned: notes.iter().filter(|n| n.pinned).count(),
        bytes,
        trit_covered: notes.iter().filter(|n| n.trit_sig.active_count() > 0).count(),
        distill_runs,
    }
}

/// Dispatches `U:lm4(notes|notes_distill|notes_query=...|note=...)` CLI commands.
pub fn dispatch_neural_notes_cli(
    ws: &Path,
    idx: usize,
    cmd: &str,
    arg_raw: &str,
) -> (bool, String) {
    match cmd {
        "notes_distill" => {
            let s = distill_neural_notes_from_workspace(ws);
            (
                false,
                format!(
                    "{}|U|LM4_NOTES_DISTILL|OK|count={}|pinned={}|bytes={}/{}|trit={}/{}|runs={}",
                    idx,
                    s.count,
                    s.pinned,
                    s.bytes,
                    MAX_NEURAL_NOTES_BYTES,
                    s.trit_covered,
                    s.count,
                    s.distill_runs
                ),
            )
        }
        "note" => {
            let (dom, body) = if let Some((d, b)) = arg_raw.split_once(':') {
                let dt = d.trim();
                if !dt.is_empty() && !dt.contains(' ') && dt.len() <= 20 && !b.trim().is_empty() {
                    (dt, b.trim())
                } else {
                    ("engine", arg_raw.trim())
                }
            } else {
                ("engine", arg_raw.trim())
            };
            let ok = record_neural_note(ws, dom, "cli_note", "", body, 0.96, true);
            let s = summarize_neural_notes(ws);
            (
                false,
                format!(
                    "{}|U|LM4_NOTE|OK|saved={}|count={}|pinned={}|bytes={}/{}",
                    idx, ok, s.count, s.pinned, s.bytes, MAX_NEURAL_NOTES_BYTES
                ),
            )
        }
        "notes_query" => {
            let q = if arg_raw.trim().is_empty() {
                "ecstatica hyperfocal rules"
            } else {
                arg_raw.trim()
            };
            let hits = retrieve_neural_notes(ws, q, None, 4);
            let list: Vec<String> = hits
                .iter()
                .map(|n| {
                    format!(
                        "{}:{}({:.2}/p={}):{}",
                        n.domain,
                        n.id,
                        n.score,
                        u8::from(n.pinned),
                        clean_note_text(&n.body, 96)
                    )
                })
                .collect();
            (
                false,
                format!("{}|U|LM4_NOTES_QUERY|OK|hits={}|results=[{}]", idx, hits.len(), list.join("; ")),
            )
        }
        _ => {
            let mut s = summarize_neural_notes(ws);
            if s.count == 0 {
                s = distill_neural_notes_from_workspace(ws);
            }
            let top = retrieve_neural_notes(ws, "hyperfocal ecstatica arch lm4 solver", None, 4);
            let preview: Vec<String> = top
                .iter()
                .map(|n| format!("{}(p={}):{}", n.domain, u8::from(n.pinned), clean_note_text(&n.body, 72)))
                .collect();
            (
                false,
                format!(
                    "{}|U|LM4_NOTES|OK|count={}/{}|pinned={}|bytes={}/{}|trit={}/{}|top=[{}]",
                    idx,
                    s.count,
                    MAX_NEURAL_NOTES,
                    s.pinned,
                    s.bytes,
                    MAX_NEURAL_NOTES_BYTES,
                    s.trit_covered,
                    s.count,
                    preview.join("; ")
                ),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use stackc::deep_io::write_atomic_str;

    use super::{
        distill_neural_notes_from_workspace, format_neural_notes_block, is_technical_work_signal,
        load_neural_notes, record_neural_note, retrieve_neural_notes,
        sample_neural_notes_for_training, summarize_neural_notes, MAX_NEURAL_NOTES,
        MAX_NEURAL_NOTES_BYTES, NEURAL_NOTES_FILE,
    };

    #[test]
    fn test_neural_notes_budget_cap_dedup_and_recency_recall() {
        let dir = std::env::temp_dir().join(format!("stackc_neural_notes_t1_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert!(record_neural_note(
            &dir,
            "engine",
            "user_rule",
            "Y:ecstatica(profile)",
            "Never use triangle bodies or ray marching inside EcstaticaHF analytic passes.",
            0.98,
            true
        ));
        assert!(record_neural_note(
            &dir,
            "engine",
            "user_rule",
            "Y:ecstatica(profile)",
            "Never use triangle bodies or ray marching inside EcstaticaHF analytic passes ts=999.",
            0.98,
            true
        ));
        // Add > MAX_NEURAL_NOTES diverse notes to verify 64-note and 16 KB hard caps preserve pinned note.
        for i in 0..72usize {
            let body = format!(
                "Benchmark topic {} alpha_metric_{} conic eccentricity variance measurement record.",
                i, i
            );
            assert!(record_neural_note(&dir, "solver", "bench", "", &body, 0.40 + (i as f32) * 0.004, false));
        }

        let loaded = load_neural_notes(&dir);
        let sum = summarize_neural_notes(&dir);
        assert!(loaded.len() <= MAX_NEURAL_NOTES, "count={}", loaded.len());
        assert!(sum.bytes <= MAX_NEURAL_NOTES_BYTES, "bytes={}", sum.bytes);
        assert!(loaded.iter().any(|n| n.pinned && n.body.contains("triangle bodies")));

        let hits = retrieve_neural_notes(&dir, "EcstaticaHF triangle bodies ray marching rules", Some("engine"), 2);
        assert!(!hits.is_empty());
        assert!(hits[0].body.contains("triangle bodies"), "hit={}", hits[0].body);

        let block_rwkv = format_neural_notes_block(
            &dir,
            "EcstaticaHF triangle bodies ray marching rules",
            Some("engine"),
            2,
            320,
            true,
        );
        let pos_first = block_rwkv.find("alpha_metric_").unwrap_or(0);
        let pos_best = block_rwkv.find("triangle bodies").unwrap_or(0);
        assert!(pos_best >= pos_first, "recency order failed: {}", block_rwkv);

        let train_samples = sample_neural_notes_for_training(&dir, Some("engine"), 2);
        assert!(!train_samples.is_empty());
        assert!(train_samples[0].0.starts_with("[NOTE:"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_neural_notes_distill_from_workspace_artifacts() {
        let dir = std::env::temp_dir().join(format!("stackc_neural_notes_t2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        write_atomic_str(
            &dir.join("DEEP_CALC_KB.txt"),
            "DCKB1|cycle=100\nENGINE|res=720p|8T=14.0ms|models_avg=15.0ms\nHYPERFOCAL|best_gain=4.54x\nSOLVER|sat=rand150+xor120\n",
        )
        .unwrap();
        write_atomic_str(
            &dir.join("DEEP_CALC_BRAINS_REPORT.txt"),
            "DCBR1|cycles=10\nDIR|role=brain_coordinator|action=shift_to_low_latency_mode|conf=0.8|val=0.7|dsl=Y:ecstatica(models_profile)\n",
        )
        .unwrap();
        write_atomic_str(
            &dir.join("DEEP_CALC_BOT_WORK_SIGNALS.txt"),
            "2026-12-08|sub=engine|op=Y:ecstatica(profile)|summary=Keep zero-tessellation analytic T-splines for EcstaticaHF\n",
        )
        .unwrap();
        write_atomic_str(
            &dir.join("DEEP_CALC_HF_CONIC_RESEARCH.txt"),
            "HFCR1|best=106.2\nGUIDANCE|Conic HYPERBOLIC e=2.217 achieves 51.8% cone cull\n",
        )
        .unwrap();

        let sum = distill_neural_notes_from_workspace(&dir);
        assert!(sum.count >= 5, "count={}", sum.count);
        assert!(sum.pinned >= 1, "pinned={}", sum.pinned);
        assert!(sum.bytes <= MAX_NEURAL_NOTES_BYTES);
        assert_eq!(sum.trit_covered, sum.count);
        assert!(dir.join(NEURAL_NOTES_FILE).is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_neural_notes_filters_offtopic_asr_chatter() {
        assert!(!is_technical_work_signal("the grand national her mouth to mouth an innocuous enough"));
        assert!(!is_technical_work_signal("for a national hear more masculine and feminine"));
        assert!(!is_technical_work_signal("how is your research going?"));
        assert!(is_technical_work_signal("Optimize T-Spline tile speedup in Ecstatica using SIMD instructions."));
        assert!(is_technical_work_signal("tthe rules are for the ecstatica_hf engine you cant use triangle bodies"));
        assert!(is_technical_work_signal("arch audit (all)"));

        let dir = std::env::temp_dir().join(format!("stackc_neural_notes_asr_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert!(record_neural_note(&dir, "solver", "bot_chat", "Q:all", "the grand national her mouth to mouth", 0.95, true));
        assert!(record_neural_note(&dir, "arch", "user_rule", "Y:hfpart(all)", "arch audit (all)", 0.96, true));
        write_atomic_str(
            &dir.join("DEEP_CALC_BOT_WORK_SIGNALS.txt"),
            "2026-12-16|sub=solver|op=Q:all|summary=for a national hear more masculine\n2026-12-16|sub=arch|op=Y:hfpart(all)|summary=arch audit (all)\n",
        ).unwrap();

        let _sum = distill_neural_notes_from_workspace(&dir);
        let loaded = load_neural_notes(&dir);
        assert!(!loaded.iter().any(|n| n.body.contains("grand national")));
        assert!(!loaded.iter().any(|n| n.body.contains("masculine")));
        assert!(loaded.iter().any(|n| n.body.contains("arch audit")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_neural_notes_compacts_legacy_evo_duplicates() {
        let dir = std::env::temp_dir().join(format!("stackc_neural_notes_dup_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let seed = [
            "DCNN1|ver=1|ts=100|count=3|distill=1",
            "NOTE|id=a1|dom=hf_vision|src=good_result|op=Y:hfvision|sc=0.880|u=1|pin=0|ts=101|tp=00000000000000ff|tn=0000000000000f00|body=evo_hf_vision_optics score=75.61 improved optics",
            "NOTE|id=a2|dom=hf_vision|src=good_result|op=Y:hfvision|sc=0.880|u=1|pin=0|ts=100|tp=00000000000000ff|tn=0000000000000f00|body=evo_hf_vision_optics score=72.41 old optics",
            "NOTE|id=a3|dom=arch|src=user_rule|op=U:arch|sc=0.960|u=1|pin=1|ts=102|tp=000000000000ff00|tn=00000000000000f0|body=keep architecture audit clean and acyclic",
        ]
        .join("\n")
            + "\n";
        write_atomic_str(&dir.join(NEURAL_NOTES_FILE), &seed).unwrap();
        let _sum = distill_neural_notes_from_workspace(&dir);
        let loaded = load_neural_notes(&dir);
        let evo_hits: Vec<_> = loaded
            .iter()
            .filter(|n| n.body.starts_with("evo_hf_vision_optics"))
            .collect();
        assert_eq!(evo_hits.len(), 1, "expected 1 compacted evo note, got {:?}", evo_hits);
        assert!(evo_hits[0].body.contains("75.61"));
        let _ = fs::remove_dir_all(&dir);
    }
}
