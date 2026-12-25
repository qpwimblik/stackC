//! Daily Free SOTA AI Research Fetcher & Rolling Comparison Log for AlphaEvolve
//! (`DEEP_CALC_SOTA_RESEARCH_LOG.txt`, format `SOTA1`).
//!
//! Queries free, public, no-key research endpoints (`export.arxiv.org` and
//! `api.openalex.org`) via native Win32 `winhttp.dll` at most once per UTC day
//! (unless forced), compares live SOTA findings against `stackC`'s active tracks,
//! and writes actionable guidance back to `deep_alpha_evolve`.
//!
//! Pure Rust (`std` + Win32 `winhttp`), zero external crates, zero `.unwrap()`,
//! cycle-free DAG leaf above `deep_io` / `deep_weekly_digest`.

use std::fs;
use std::path::Path;

use stackc_lm::deep_ai_router::{prepare_vram_for_route, select_ai_route, AiRouteTier};
use stackc_lm::deep_alpha_evolve_tools::{
    extract_json_string_field, probe_desktop_ai, query_desktop_ai_opt, query_rwkv_assist_brief_hw,
};
use crate::deep_arch_audit::read_arch_audit_summary;
use crate::deep_brains::read_brains_summary;
use crate::deep_bug_hunt::read_bug_hunt_summary;
use crate::deep_hf_conic_research::read_hf_conic_summary;
use stackc::deep_io::{
    append_progress_log_entry, format_utc_datetime, now_secs, read_text_lossy,
    resolve_sae_lib_dir_for_digest, sanitize_field, write_atomic_str,
};
use stackc_lm::deep_neural_db::{
    ndb_complement_web_search, ndb_record_thought_or_fact, NeuralDbCategory, NeuralDbSource,
};
use stackc_lm::deep_rag::{
    format_neural_notes_block, format_rag_context_block, map_focus_to_rag_domain,
    pack_context_for_inkling_baltrit64, record_neural_note,
};

pub use stackc::deep_io::SOTA_RESEARCH_LOG_FILE;
pub const MAX_SOTA_LOG_ENTRIES: usize = 5;
pub const MAX_SOTA_LOG_BYTES: usize = 12 * 1024;
pub const NET_WINDOW_CADENCE_SECS: u64 = 7 * 3600; // 7 hours
pub const NET_WINDOW_DURATION_SECS: u64 = 20 * 60; // 20 minutes internet window
pub const NET_QUERY_MIN_SPACING_SECS: u64 = 180;
pub const MAX_QUERIES_PER_WINDOW: usize = 4;
const LOG_COL: usize = 76;

#[derive(Clone, Debug, Default)]
pub struct NetWindowStatus {
    pub open: bool,
    pub window_start: u64,
    pub window_end: u64,
    pub remaining_secs: u64,
    pub next_open_in_secs: u64,
    pub queries_in_window: usize,
}

/// Evaluates the periodic internet window (default: 20 minutes open every 7 hours).
pub fn eval_net_window(
    now_s: u64,
    prev_win_start: u64,
    prev_queries: usize,
    cadence_secs: u64,
    duration_secs: u64,
) -> NetWindowStatus {
    let cad = cadence_secs.max(60);
    let dur = duration_secs.clamp(30, cad);
    if prev_win_start == 0 || now_s >= prev_win_start.saturating_add(cad) {
        NetWindowStatus {
            open: true,
            window_start: now_s,
            window_end: now_s.saturating_add(dur),
            remaining_secs: dur,
            next_open_in_secs: 0,
            queries_in_window: 0,
        }
    } else if now_s < prev_win_start.saturating_add(dur) {
        let end = prev_win_start.saturating_add(dur);
        NetWindowStatus {
            open: true,
            window_start: prev_win_start,
            window_end: end,
            remaining_secs: end.saturating_sub(now_s),
            next_open_in_secs: 0,
            queries_in_window: prev_queries,
        }
    } else {
        let next = prev_win_start.saturating_add(cad);
        NetWindowStatus {
            open: false,
            window_start: prev_win_start,
            window_end: prev_win_start.saturating_add(dur),
            remaining_secs: 0,
            next_open_in_secs: next.saturating_sub(now_s),
            queries_in_window: prev_queries,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SotaPaper {
    pub source: String,
    pub title: String,
    pub year_or_date: String,
    pub metric_or_cat: String,
    pub url: String,
}

#[derive(Clone, Debug, Default)]
pub struct SotaResearchSummary {
    pub exists: bool,
    pub path: String,
    pub sae_lib_path: String,
    pub last_day_utc: String,
    pub last_epoch: u64,
    pub total_runs: usize,
    pub online_runs: usize,
    pub last_topic: String,
    pub last_papers_count: usize,
    pub last_status: String,
    pub latest_guidance: String,
    pub bytes: usize,
    pub win_start: u64,
    pub win_queries: usize,
    pub net_state: String,
    pub next_win_secs: u64,
}

#[derive(Clone, Debug, Default)]
struct LocalAlphaSnapshot {
    week_gen: usize,
    top_track: String,
    top_score: f64,
    verified_gains: usize,
    total_proposals: usize,
}

/// Converts UNIX epoch seconds into `YYYY-MM-DD` UTC.
pub fn utc_day_string(epoch_secs: u64) -> String {
    let ts = format_utc_datetime(epoch_secs);
    ts.split_whitespace().next().unwrap_or("1970-01-01").to_string()
}

fn select_daily_topic(slot_index: u64) -> (&'static str, &'static str, &'static str, &'static str) {
    match slot_index % 9 {
        0 => (
            "hyperfocal_conic_geometry",
            "Hyper-Focal & Conical Section Geometry (Elliptic / Parabolic / Hyperbolic)",
            "ti:%22conic%22+OR+ti:%22hyperbolic+geometry%22+OR+ti:%22rational+bezier%22",
            "conic+section+hyperbolic+geometry+rational+bezier+splines",
        ),
        1 => (
            "ecstatica_analytic_conic_sdf",
            "Ecstatica Analytic Implicit / T-Spline & Conic Ray-Surface Intersection",
            "ti:%22signed+distance%22+OR+ti:%22implicit+surface%22+OR+ti:%22ray+tracing%22",
            "analytic+implicit+surface+T-spline+conic+ray+intersection",
        ),
        2 => (
            "hyperfocal_simd_ecstatica_opt",
            "SIMD Conic Frustum Culling, Cone Tracing & Zero-Tessellation Rendering",
            "ti:%22cone+tracing%22+OR+ti:%22SIMD%22+OR+ti:%22bounding+volume%22",
            "cone+tracing+SIMD+ray+packet+frustum+culling+real+time+rendering",
        ),
        3 => (
            "conical_caustics_pbr_shading",
            "Confocal Caustics, Iridescence & Hyper-Focal Physically Based Shading",
            "ti:%22physically+based+rendering%22+OR+ti:%22caustics%22+OR+ti:%22subsurface+scattering%22",
            "physically+based+rendering+caustics+anisotropic+shading+BRDF",
        ),
        4 => (
            "rwkv7_goose_slm_recurrence",
            "RWKV-7 Goose Generalized Delta Rule & Constant-Memory SLM Recurrence",
            "ti:%22RWKV%22+OR+ti:%22linear+attention%22+OR+ti:%22delta+rule%22",
            "RWKV+linear+attention+recurrent+state+evolution",
        ),
        5 => (
            "bitnet_fisher_ties_merging",
            "BitNet b1.58 Ternary Quantization & Fisher/TIES-DARE Partial Model Merging",
            "ti:%22BitNet%22+OR+ti:%22ternary%22+OR+ti:%22TIES%22+OR+ti:%22model+merging%22",
            "ternary+quantization+BitNet+Fisher+model+merging",
        ),
        6 => (
            "fineweb_simhash_corpus_curation",
            "FineWeb-Edu Educational Filtering, Cosmopedia Blending & MinHash/SimHash",
            "ti:%22FineWeb%22+OR+ti:%22SimHash%22+OR+ti:%22MinHash%22+OR+ti:%22deduplication%22",
            "corpus+deduplication+MinHash+SimHash+language+model",
        ),
        7 => (
            "alphaevolve_rans_cdcl_opt",
            "AlphaEvolve MAP-Elites Code Discovery, rANS Coding & CDCL SAT Solvers",
            "ti:%22AlphaEvolve%22+OR+ti:%22MAP-Elites%22+OR+ti:%22asymmetric+numeral%22+OR+ti:%22CDCL%22",
            "MAP-Elites+evolutionary+code+optimization+rANS+CDCL",
        ),
        _ => (
            "hyperfocal_foveal_vision_alphaevolve",
            "Hyper-Focal Foveal Retinotopy, S^3 Conformal Vision & AlphaEvolve Visual Oracles",
            "ti:%22foveated%22+OR+ti:%22log-polar%22+OR+ti:%22visual+hashing%22+OR+ti:%22AlphaEvolve%22",
            "foveated+vision+retinotopic+ternary+hashing+visual+oracle",
        ),
    }
}

/// Shared WinHTTP HTTPS GET helper routed through the unified `<= 2 MB/s` gateway.
pub fn winhttp_https_get(host: &str, path: &str, max_bytes: usize) -> Result<String, String> {
    stackc_lm::deep_net::unified_https_get("sota_research", host, path, max_bytes)
}

/// Bandwidth-throttled WinHTTP HTTPS GET helper routed through the unified `<= 2 MB/s` gateway.
pub fn winhttp_https_get_throttled(
    host: &str,
    path: &str,
    max_bytes: usize,
    max_bytes_per_sec: u64,
) -> Result<String, String> {
    stackc_lm::deep_net::unified_https_get_with_cap(
        "sota_research",
        host,
        path,
        max_bytes,
        max_bytes_per_sec,
    )
}

fn clean_inline(s: &str, max_chars: usize) -> String {
    let flat: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for ch in flat.chars().take(max_chars) {
        out.push(ch);
    }
    out
}

fn xml_tag_text(block: &str, tag: &str) -> String {
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let Some(s0) = block.find(&open) else {
        return String::new();
    };
    let Some(gt_rel) = block[s0..].find('>') else {
        return String::new();
    };
    let start = s0 + gt_rel + 1;
    let Some(end_rel) = block[start..].find(&close) else {
        return String::new();
    };
    clean_inline(&block[start..start + end_rel], 140)
}

fn parse_arxiv_atom(xml: &str) -> Vec<SotaPaper> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("<entry>") {
        let after = &rest[pos + 7..];
        let Some(end_pos) = after.find("</entry>") else {
            break;
        };
        let entry = &after[..end_pos];
        let title = xml_tag_text(entry, "title");
        let published = xml_tag_text(entry, "published");
        let id_url = xml_tag_text(entry, "id");
        let year_or_date = published.chars().take(10).collect::<String>();
        let cat = if let Some(cpos) = entry.find("<category") {
            if let Some(tpos) = entry[cpos..].find("term=\"") {
                let tail = &entry[cpos + tpos + 6..];
                tail.split('"').next().unwrap_or("cs").to_string()
            } else {
                "cs".to_string()
            }
        } else {
            "cs".to_string()
        };
        if !title.is_empty() {
            out.push(SotaPaper {
                source: "arXiv".to_string(),
                title,
                year_or_date,
                metric_or_cat: cat,
                url: id_url,
            });
        }
        rest = &after[end_pos + 8..];
        if out.len() >= 3 {
            break;
        }
    }
    out
}

fn parse_openalex_json(json: &str) -> Vec<SotaPaper> {
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(pos) = rest.find("\"id\":") {
        let slice = &rest[pos..];
        let id_url = extract_json_string_field(slice, "id").unwrap_or_default();
        let title = extract_json_string_field(slice, "title").unwrap_or_default();
        let pub_yr = extract_json_num_field(slice, "publication_year").unwrap_or_default();
        let cited = extract_json_num_field(slice, "cited_by_count").unwrap_or_else(|| "0".into());
        if id_url.contains("openalex.org/W") && !title.is_empty() {
            out.push(SotaPaper {
                source: "OpenAlex".to_string(),
                title: clean_inline(&title, 130),
                year_or_date: pub_yr,
                metric_or_cat: format!("cites={}", cited),
                url: id_url,
            });
        }
        rest = &rest[pos + 5..];
        if out.len() >= 3 {
            break;
        }
    }
    out
}

fn extract_json_num_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":", key);
    let idx = json.find(&pat)?;
    let tail = json[idx + pat.len()..].trim_start();
    let digits: String = tail
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    if digits.is_empty() {
        None
    } else {
        Some(digits)
    }
}

fn load_alpha_snapshot_from_disk(ws: &Path) -> LocalAlphaSnapshot {
    let mut snap = LocalAlphaSnapshot::default();
    let Some(txt) = read_text_lossy(&ws.join("DEEP_CALC_ALPHA_EVOLVE.txt")) else {
        return snap;
    };
    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("DCAE1|") {
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    if k == "week_gen" {
                        snap.week_gen = v.parse().unwrap_or(1);
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("TRACK|") {
            let mut id = String::new();
            let mut best = 0.0_f64;
            let mut gains = 0usize;
            let mut props = 0usize;
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "id" => id = v.to_string(),
                        "best" => best = v.parse().unwrap_or(0.0),
                        "gains" => gains = v.parse().unwrap_or(0),
                        "proposals" => props = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
            snap.verified_gains += gains;
            snap.total_proposals += props;
            if best >= snap.top_score && !id.is_empty() {
                snap.top_score = best;
                snap.top_track = id;
            }
        }
    }
    snap
}

fn wrap_line_col(prefix: &str, text: &str, max_col: usize) -> Vec<String> {
    let indent = " ".repeat(prefix.chars().count());
    let limit = max_col.max(prefix.chars().count() + 18);
    let mut lines = Vec::new();
    let mut cur = prefix.to_string();
    let mut cur_len = prefix.chars().count();
    let mut first = true;
    for w in text.split_whitespace() {
        let wl = w.chars().count();
        if first {
            cur.push_str(w);
            cur_len += wl;
            first = false;
        } else if cur_len + 1 + wl <= limit {
            cur.push(' ');
            cur.push_str(w);
            cur_len += 1 + wl;
        } else {
            lines.push(cur);
            cur = format!("{}{}", indent, w);
            cur_len = indent.chars().count() + wl;
        }
    }
    if first || !cur.trim().is_empty() {
        lines.push(cur);
    }
    lines
}

/// Deterministic domain-specific optimization guidance for each rotating SOTA topic.
pub fn default_topic_action(topic_id: &str) -> &'static str {
    match topic_id {
        "hyperfocal_conic_geometry" => {
            "Integrate `hf_conic_from_eccentricity` & `eval_hf_rational_conic_arc` into `src/hf_tspline_core.rs` splines & confocal weights."
        }
        "ecstatica_analytic_conic_sdf" => {
            "Tighten 4-span frustum quadratics & conical cap bounds inside `src/hf_tspline_analytic.rs` for zero-march Ecstatica rendering."
        }
        "hyperfocal_simd_ecstatica_opt" => {
            "Combine `ray_bounding_cone_reject` with 4-wide SWAR/AVX2 packet masks in `src/ecstatica_tspline_pass.rs` to cut tail ms."
        }
        "rwkv7_goose_slm_recurrence" => {
            "Map RWKV-7 Goose generalized delta rule (`w_t`, `a_t`, `kappa_t`) onto `crates/stackc-lm/src/deep_lm4_256m.rs` O(1) state updates and `rwkv7:3b` distillation."
        }
        "bitnet_fisher_ties_merging" => {
            "Benchmark Fisher/TIES-DARE sparse slot merging (`crates/stackc-lm/src/deep_lm4_256m.rs`) and ternary coworker quantization (`crates/stackc-ai/src/deep_coworkers.rs`)."
        }
        "fineweb_simhash_corpus_curation" => {
            "Tune FineWeb-Edu pedagogical quality filters and 64-bit SimHash near-dedup (`crates/stackc-lm/src/deep_lm_corpus.rs`) across all 4 LM4 domains."
        }
        "alphaevolve_rans_cdcl_opt" => {
            "Feed AlphaEvolve MAP-Elites telemetry, rANS archive coding (`src/sae.rs`), and CDCL LBD clauses (`src/hypersat.rs`) into MSOP proof gates."
        }
        _ => {
            "Couple confocal dual-pole caustic convergence with `hf_conic_polar_radius` normal modulation inside `src/ecstatica_ray_shade.rs`."
        }
    }
}

fn build_comparison_and_action(
    ws: &Path,
    topic_id: &str,
    topic_title: &str,
    alpha: &LocalAlphaSnapshot,
    arch_health: usize,
    open_bugs: usize,
    brains_elo: f64,
    papers: &[SotaPaper],
    allow_ai: bool,
) -> (String, String) {
    let domain_gap = match topic_id {
        "hyperfocal_conic_geometry" => {
            "Map confocal dual-pole elliptic/hyperbolic metrics & rational quadratic conic weights onto `src/hyperfocal.rs` & `src/hf_tspline_core.rs`."
        }
        "ecstatica_analytic_conic_sdf" => {
            "Benchmark zero-tessellation RevolutionLathe & BicubicPatch O(1) conic solvers against SOTA analytic SDF & T-spline papers."
        }
        "hyperfocal_simd_ecstatica_opt" => {
            "Compare `ray_bounding_cone_reject` + 4-wide SIMD ray packets against SOTA cone tracing and bounding-frustum culling algorithms."
        }
        "conical_caustics_pbr_shading" => {
            "Benchmark confocal dual-pole caustics, Marschner fiber sheen, and 3-zone SSS inside `src/ecstatica_tspline_pass.rs` against recent PBR SOTA."
        }
        "rwkv7_goose_slm_recurrence" => {
            "Map RWKV-7 Goose generalized delta rule (`w_t`, `a_t`, `kappa_t`) onto `crates/stackc-lm/src/deep_lm4_256m.rs` O(1) state updates and `rwkv7:3b` distillation."
        }
        "bitnet_fisher_ties_merging" => {
            "Benchmark Fisher/TIES-DARE sparse slot merging (`crates/stackc-lm/src/deep_lm4_256m.rs`) and ternary coworker quantization (`crates/stackc-ai/src/deep_coworkers.rs`)."
        }
        "fineweb_simhash_corpus_curation" => {
            "Evaluate 64-bit SimHash near-dedup and FineWeb-Edu educational density scoring inside `crates/stackc-lm/src/deep_lm_corpus.rs`."
        }
        _ => {
            "Compare `stackC` AlphaEvolve tracks (`crates/stackc-ai/src/deep_alpha_evolve.rs`), rANS compression (`src/sae.rs`), and CDCL heuristics against SOTA search."
        }
    };

    let mut paper_list = String::new();
    for (idx, p) in papers.iter().take(4).enumerate() {
        if idx > 0 {
            paper_list.push_str(" | ");
        }
        paper_list.push_str(&format!("[{} {}] {}", p.source, p.year_or_date, p.title));
    }

    if allow_ai && !papers.is_empty() {
        let ai = probe_desktop_ai();
        if ai.reachable {
            let mut paper_summaries = String::new();
            for (idx, p) in papers.iter().take(4).enumerate() {
                if idx > 0 {
                    paper_summaries.push('\n');
                }
                paper_summaries.push_str(&format!(
                    "- [{} {}] {}: {}",
                    p.source,
                    p.year_or_date,
                    p.title,
                    p.metric_or_cat.chars().take(120).collect::<String>()
                ));
            }
            let route = select_ai_route(&ai, "plan", 7, false);
            prepare_vram_for_route(&ai, &route);
            let rwkv_delta = if ai.coop_active && route.assist_model.is_some() && papers.len() >= 2 && route.tier != AiRouteTier::NeuralLocal {
                let raw_ctx = format!(
                    "Topic={} ({})\nstackC: week={} top={} score={:.2} gains={} arch={}/100 bugs={} elo={:.1}\nPapers:\n{}",
                    topic_title,
                    topic_id,
                    alpha.week_gen,
                    alpha.top_track,
                    alpha.top_score,
                    alpha.verified_gains,
                    arch_health,
                    open_bugs,
                    brains_elo,
                    paper_summaries
                );
                query_rwkv_assist_brief_hw(
                    &ai,
                    "SOTA paper-to-stackC delta distiller",
                    &raw_ctx,
                    88,
                    22,
                    false,
                    route.num_threads,
                    route.num_gpu,
                    route.num_batch,
                    route.num_ctx.min(1536),
                )
                .map(|(b, _)| b)
                .unwrap_or_default()
            } else {
                String::new()
            };
            let rag_q = format!("{} {}", topic_title, topic_id);
            let rag_ctx = format_rag_context_block(
                ws,
                &rag_q,
                map_focus_to_rag_domain(&rag_q),
                2,
                140,
                300,
            );
            let notes_ctx = format_neural_notes_block(ws, &rag_q, None, 2, 220, false);
            let mut rag_block = if rag_ctx.is_empty() {
                String::new()
            } else {
                format!("\nLocal Vault Baseline (BalTrit64):\n{}", rag_ctx)
            };
            if !notes_ctx.is_empty() {
                rag_block.push_str(&format!("\nNeural Notes (<=16KB):\n{}", notes_ctx));
            }
            let delta_block = if rwkv_delta.is_empty() {
                format!("Latest free SOTA papers: {}.{}", paper_list, rag_block)
            } else {
                format!(
                    "Papers: {}\nRWKV-3B Distilled Delta:\n{}{}",
                    paper_list, rwkv_delta, rag_block
                )
            };
            let eff_delta = if route.tier == AiRouteTier::CoopInklingLooped {
                pack_context_for_inkling_baltrit64(topic_title, &delta_block, 1100).0
            } else {
                delta_block
            };
            let prompt = format!(
                "Topic: {} ({}). stackC metrics: week={} top_track={} score={:.2} gains={} arch_health={}/100 open_bugs={} brain_elo={:.1}.\n\
                 {}\n\
                 Output EXACTLY two concise plain-text lines under 180 chars each:\n\
                 COMPARISON: <how our work compares to these papers & concrete gap>\n\
                 ACTION: <single highest-ROI next code/architecture move for AlphaEvolve>",
                topic_title,
                topic_id,
                alpha.week_gen,
                alpha.top_track,
                alpha.top_score,
                alpha.verified_gains,
                arch_health,
                open_bugs,
                brains_elo,
                eff_delta
            );
            let parse_cmp_act = |resp: &str| -> Option<(String, String)> {
                let mut cmp = String::new();
                let mut act = String::new();
                for l in resp.lines() {
                    let tr = l.trim();
                    if let Some(rest) = tr.strip_prefix("COMPARISON:") {
                        cmp = clean_inline(rest, 220);
                    } else if let Some(rest) = tr.strip_prefix("ACTION:") {
                        act = clean_inline(rest, 180);
                    }
                }
                if !cmp.is_empty() && !act.is_empty() {
                    Some((cmp, act))
                } else {
                    None
                }
            };
            if route.tier != AiRouteTier::NeuralLocal {
                let sota_timeout = if route.tier == AiRouteTier::CoopInklingLooped { 90 } else { 28 };
                if let Ok(resp) = query_desktop_ai_opt(
                    &route.primary_model,
                    &prompt,
                    140,
                    sota_timeout,
                    &route.keep_alive_primary,
                    false,
                    route.num_threads,
                    route.num_gpu,
                    route.num_batch,
                    route.num_ctx,
                ) {
                    if let Some((cmp, act)) = parse_cmp_act(&resp) {
                        let _ = record_neural_note(ws, topic_id, "sota_research", "U:evolve(run)", &act, 0.88, false);
                        return (cmp, act);
                    }
                }
            }
            if let Some(ref rwkv_m) = ai.rwkv_model {
                if route.tier != AiRouteTier::NeuralLocal && route.tier != AiRouteTier::RwkvFast {
                    if let Ok(resp_r) = query_desktop_ai_opt(
                        rwkv_m,
                        &prompt,
                        140,
                        22,
                        "3m",
                        false,
                        route.num_threads,
                        route.num_gpu,
                        route.num_batch,
                        1536,
                    ) {
                        if let Some((cmp, act)) = parse_cmp_act(&resp_r) {
                            let _ = record_neural_note(ws, topic_id, "sota_research", "U:evolve(run)", &act, 0.88, false);
                            return (cmp, act);
                        }
                    }
                }
            }
        }
    }

    let lead_paper = papers
        .first()
        .map(|p| format!("\"{}\" ({} {})", p.title, p.source, p.year_or_date))
        .unwrap_or_else(|| "offline literature baseline (network unavailable)".to_string());

    let comparison = format!(
        "stackC (top={} {:.2}, arch={}/100, bugs={}, elo={:.1}) benchmarked vs {}: {}",
        if alpha.top_track.is_empty() { "ecstatica_real_gfx_phys" } else { alpha.top_track.as_str() },
        alpha.top_score,
        arch_health,
        open_bugs,
        brains_elo,
        lead_paper,
        domain_gap
    );
    let action = default_topic_action(topic_id).to_string();

    (comparison, action)
}

fn parse_sota_header_and_blocks(txt: &str) -> (SotaResearchSummary, Vec<String>) {
    let mut sum = SotaResearchSummary::default();
    let mut blocks = Vec::new();
    let mut cur_block: Vec<String> = Vec::new();
    let mut in_blocks = false;

    for line in txt.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("SOTA1|") {
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "day" => sum.last_day_utc = v.to_string(),
                        "ts" => sum.last_epoch = v.parse().unwrap_or(0),
                        "win_start" => sum.win_start = v.parse().unwrap_or(0),
                        "win_q" => sum.win_queries = v.parse().unwrap_or(0),
                        "net" => sum.net_state = v.to_string(),
                        "runs" => sum.total_runs = v.parse().unwrap_or(0),
                        "online" => sum.online_runs = v.parse().unwrap_or(0),
                        "topic" => sum.last_topic = v.to_string(),
                        "papers" => sum.last_papers_count = v.parse().unwrap_or(0),
                        "status" => sum.last_status = v.to_string(),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = tr.strip_prefix("GUIDANCE|") {
            sum.latest_guidance = rest.trim().to_string();
        } else if tr.starts_with("=== DAILY SOTA RESEARCH:") {
            in_blocks = true;
            if !cur_block.is_empty() {
                blocks.push(cur_block.join("\r\n"));
                cur_block.clear();
            }
            cur_block.push(line.trim_end().to_string());
        } else if in_blocks {
            cur_block.push(line.trim_end().to_string());
        }
    }
    if !cur_block.is_empty() {
        blocks.push(cur_block.join("\r\n"));
    }
    (sum, blocks)
}

fn mirror_sota_log_to_sae_lib(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
    content: &str,
) -> Result<String, String> {
    let dest_dir = match sae_lib_override {
        Some(d) => Some(d.to_path_buf()),
        None => {
            let is_real_ws = workspace.join("Cargo.toml").is_file()
                && workspace.join("src").join("lib.rs").is_file();
            if is_real_ws {
                let d = resolve_sae_lib_dir_for_digest();
                if d.is_dir() {
                    Some(d)
                } else {
                    None
                }
            } else {
                None
            }
        }
    };
    if let Some(dir) = dest_dir {
        fs::create_dir_all(&dir).map_err(|e| format!("sota_lib_mkdir:{}", e))?;
        let dest = dir.join(SOTA_RESEARCH_LOG_FILE);
        write_atomic_str(&dest, content)?;
        return Ok(dest.to_string_lossy().into_owned());
    }
    Ok(String::new())
}

/// Executes windowed internet research (20m open every 7h by default) focused on Hyper-Focal
/// mathematics, conical relationships, and optimal Ecstatica engine implementation.
pub fn run_windowed_sota_research(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
    now_s: u64,
    allow_network: bool,
    allow_ai: bool,
    force: bool,
    cadence_secs: u64,
    duration_secs: u64,
) -> Result<(SotaResearchSummary, bool), String> {
    stackc_lm::deep_net::set_unified_net_workspace(workspace);
    let ts = if now_s > 0 { now_s } else { now_secs() };
    let today = utc_day_string(ts);
    let log_path = workspace.join(SOTA_RESEARCH_LOG_FILE);
    let existing = read_text_lossy(&log_path).unwrap_or_default();
    let (mut prev_sum, mut blocks) = parse_sota_header_and_blocks(&existing);

    let offline_env = std::env::var("STACKC_DEEP_OFFLINE_RESEARCH")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let net_allowed = allow_network && !offline_env;
    let win = eval_net_window(
        ts,
        prev_sum.win_start,
        prev_sum.win_queries,
        cadence_secs,
        duration_secs,
    );
    if !force && log_path.is_file() {
        let spacing_ok = ts.saturating_sub(prev_sum.last_epoch) >= NET_QUERY_MIN_SPACING_SECS;
        if !spacing_ok {
            prev_sum.exists = true;
            prev_sum.path = log_path.to_string_lossy().into_owned();
            prev_sum.bytes = existing.len();
            prev_sum.net_state = if net_allowed {
                "UNIFIED_2MB/s"
            } else {
                "OFFLINE"
            }
            .to_string();
            prev_sum.next_win_secs = 0;
            return Ok((prev_sum, false));
        }
    }

    let topic_slot = (win.window_start / cadence_secs.max(1)).wrapping_add(win.queries_in_window as u64);
    let (topic_id, topic_title, arxiv_q, oa_q) = select_daily_topic(topic_slot);

    let mut papers: Vec<SotaPaper> = Vec::new();
    let mut fetch_notes: Vec<String> = Vec::new();
    let mut online_hit = false;

    if net_allowed {
        let arxiv_path = format!(
            "/api/query?search_query={}&sortBy=submittedDate&sortOrder=descending&max_results=3",
            arxiv_q
        );
        match stackc_lm::deep_net::unified_https_get(
            "sota_research",
            "export.arxiv.org",
            &arxiv_path,
            128 * 1024,
        ) {
            Ok(xml) => {
                let mut found = parse_arxiv_atom(&xml);
                if !found.is_empty() {
                    online_hit = true;
                    papers.append(&mut found);
                    fetch_notes.push("arXiv:OK".to_string());
                } else {
                    fetch_notes.push("arXiv:EMPTY".to_string());
                }
            }
            Err(e) => fetch_notes.push(format!("arXiv:{}", sanitize_field(&e))),
        }

        let cr_query = oa_q.replace('+', " ");
        let mut cr_added = false;
        let comp_res = ndb_complement_web_search(workspace, "sota_research", &cr_query, true, 3);
        for d in comp_res.items {
            if !papers.iter().any(|p| p.title == d.title) {
                if !d.from_db {
                    online_hit = true;
                }
                cr_added = true;
                papers.push(SotaPaper {
                    source: d.source,
                    title: clean_inline(&d.title, 130),
                    year_or_date: today.chars().take(4).collect(),
                    metric_or_cat: clean_inline(&d.summary, 64),
                    url: d.url,
                });
            }
        }
        if cr_added {
            fetch_notes.push(if comp_res.skipped_live_web {
                "8GB-DB:FAST_HIT".to_string()
            } else {
                "Crossref+8GB-DB:OK".to_string()
            });
            for p in papers.iter().take(3) {
                let body = format!("SOTA Paper ({}) | URL: {} | {}", p.source, p.url, p.metric_or_cat);
                let _ = ndb_record_thought_or_fact(
                    workspace,
                    NeuralDbCategory::CodebaseResearch,
                    NeuralDbSource::WebArxiv,
                    &p.title,
                    &body,
                    false,
                    true,
                );
            }
        } else if !stackc_lm::deep_net::is_host_rate_limited("api.openalex.org") {
            let oa_path = format!(
                "/works?search={}&sort=publication_date:desc&per-page=3&select=id,title,publication_year,cited_by_count",
                oa_q
            );
            match stackc_lm::deep_net::unified_https_get(
                "sota_research",
                "api.openalex.org",
                &oa_path,
                128 * 1024,
            ) {
                Ok(json) => {
                    let mut found = parse_openalex_json(&json);
                    if !found.is_empty() {
                        online_hit = true;
                        papers.append(&mut found);
                        fetch_notes.push("OpenAlex:OK".to_string());
                    } else {
                        fetch_notes.push("OpenAlex:EMPTY".to_string());
                    }
                }
                Err(e) => fetch_notes.push(format!("OpenAlex:{}", sanitize_field(&e))),
            }
        } else {
            fetch_notes.push("Crossref:EMPTY".to_string());
        }
    } else {
        fetch_notes.push("offline_policy".to_string());
    }

    let alpha = load_alpha_snapshot_from_disk(workspace);
    let arch = read_arch_audit_summary(workspace);
    let bug = read_bug_hunt_summary(workspace);
    let brains = read_brains_summary(workspace);
    let conic = read_hf_conic_summary(workspace);

    let (comparison, action) = build_comparison_and_action(
        workspace,
        topic_id,
        topic_title,
        &alpha,
        arch.arch_health,
        bug.open_total,
        brains.elo as f64,
        &papers,
        allow_ai,
    );

    let status_tag = if online_hit {
        "OK_ONLINE"
    } else if !net_allowed {
        "OK_OFFLINE"
    } else {
        "OFFLINE_FALLBACK"
    };

    let win_queries_next = win.queries_in_window + usize::from(online_hit || force);
    let net_state_str = if net_allowed {
        "UNIFIED_2MB/s"
    } else {
        "OFFLINE"
    }
    .to_string();

    let guidance = format!(
        "[{}|{}|{}] {}",
        today,
        topic_id,
        net_state_str,
        clean_inline(&action, 155)
    );

    let mut entry = Vec::new();
    entry.push(format!(
        "=== DAILY SOTA RESEARCH: {} {} | {} ===",
        today, net_state_str, topic_title
    ));
    entry.push(format!(
        "SourceStatus: {} ({}) | Papers: {} | WinQ={}/{}",
        status_tag,
        fetch_notes.join(", "),
        papers.len(),
        win_queries_next,
        MAX_QUERIES_PER_WINDOW
    ));
    for line in wrap_line_col(
        "OUR WORK:   ",
        &format!(
            "Week #{} | Conic={} best={:.2} (cull={:.1}%, e={:.3}) | Arch={}/100 | Bugs={} | Elo={:.1}",
            alpha.week_gen.max(1),
            conic.regime,
            conic.best_score,
            conic.best_cone_cull_pct,
            conic.best_ecc,
            arch.arch_health,
            bug.open_total,
            brains.elo
        ),
        LOG_COL,
    ) {
        entry.push(line);
    }
    if papers.is_empty() {
        entry.push("SOTA PAPERS: (window closed or offline baseline)".into());
    } else {
        entry.push("SOTA PAPERS:".into());
        for (i, p) in papers.iter().take(4).enumerate() {
            for line in wrap_line_col(
                &format!("  {}. [{} {} {}] ", i + 1, p.source, p.year_or_date, p.metric_or_cat),
                &format!("{} ({})", p.title, p.url),
                LOG_COL,
            ) {
                entry.push(line);
            }
        }
    }
    for line in wrap_line_col("COMPARISON: ", &comparison, LOG_COL) {
        entry.push(line);
    }
    for line in wrap_line_col("ACTION HINT:", &format!(" {}", action), LOG_COL) {
        entry.push(line);
    }
    let entry_block = entry.join("\r\n");

    let slot_hdr = format!("=== DAILY SOTA RESEARCH: {} ", today);
    if blocks.last().map(|b| b.starts_with(&slot_hdr) && !force).unwrap_or(false) {
        if let Some(last) = blocks.last_mut() {
            *last = entry_block;
        }
    } else {
        blocks.push(entry_block);
    }
    while blocks.len() > MAX_SOTA_LOG_ENTRIES {
        blocks.remove(0);
    }

    let total_runs = prev_sum.total_runs + 1;
    let online_runs = prev_sum.online_runs + usize::from(online_hit);
    let render_doc = |blks: &[String]| -> String {
        let mut out = Vec::new();
        out.push("============================================================================".into());
        out.push("HYPER-FOCAL & CONICAL ECSTATICA RESEARCH LOG (20m/7h WINDOWED INTERNET)".into());
        out.push("Free No-Key Feeds: export.arxiv.org + api.openalex.org (rolling <= 12 KB)".into());
        out.push("============================================================================".into());
        out.push(format!(
            "SOTA1|day={}|ts={}|win_start={}|win_q={}|net={}|runs={}|online={}|topic={}|papers={}|status={}",
            today,
            ts,
            win.window_start,
            win_queries_next,
            net_state_str,
            total_runs,
            online_runs,
            topic_id,
            papers.len(),
            status_tag
        ));
        out.push(format!("GUIDANCE|{}", sanitize_field(&guidance)));
        out.push(String::new());
        for (i, b) in blks.iter().enumerate() {
            if i > 0 {
                out.push("----------------------------------------------------------------------------".into());
            }
            out.push(b.clone());
        }
        out.join("\r\n") + "\r\n"
    };

    let mut content = render_doc(&blocks);
    while blocks.len() > 1 && content.len() > MAX_SOTA_LOG_BYTES {
        blocks.remove(0);
        content = render_doc(&blocks);
    }

    write_atomic_str(&log_path, &content)?;
    let sae_lib_path = mirror_sota_log_to_sae_lib(workspace, sae_lib_override, &content)?;
    let _ = append_progress_log_entry(
        workspace,
        "deep_sota_research",
        "SOTA_RESEARCH",
        &format!("day={}|net={}|topic={}|papers={}|status={}", today, net_state_str, topic_id, papers.len(), status_tag),
    );

    Ok((
        SotaResearchSummary {
            exists: true,
            path: log_path.to_string_lossy().into_owned(),
            sae_lib_path,
            last_day_utc: today,
            last_epoch: ts,
            total_runs,
            online_runs,
            last_topic: topic_id.to_string(),
            last_papers_count: papers.len(),
            last_status: status_tag.to_string(),
            latest_guidance: guidance,
            bytes: content.len(),
            win_start: win.window_start,
            win_queries: win_queries_next,
            net_state: net_state_str,
            next_win_secs: win.next_open_in_secs,
        },
        true,
    ))
}

/// Runs windowed Hyper-Focal/Conical research using default 20m-per-7h internet policy.
pub fn run_daily_sota_research(
    workspace: &Path,
    sae_lib_override: Option<&Path>,
    now_s: u64,
    allow_network: bool,
    allow_ai: bool,
    force: bool,
) -> Result<(SotaResearchSummary, bool), String> {
    run_windowed_sota_research(
        workspace,
        sae_lib_override,
        now_s,
        allow_network,
        allow_ai,
        force,
        NET_WINDOW_CADENCE_SECS,
        NET_WINDOW_DURATION_SECS,
    )
}

pub fn read_sota_research_summary(workspace: &Path) -> SotaResearchSummary {
    let p = workspace.join(SOTA_RESEARCH_LOG_FILE);
    let lib_p = resolve_sae_lib_dir_for_digest().join(SOTA_RESEARCH_LOG_FILE);
    let sae_lib_path = if lib_p.is_file() {
        lib_p.to_string_lossy().into_owned()
    } else {
        String::new()
    };
    let Some(txt) = read_text_lossy(&p) else {
        return SotaResearchSummary {
            path: p.to_string_lossy().into_owned(),
            sae_lib_path,
            ..SotaResearchSummary::default()
        };
    };
    let (mut sum, _) = parse_sota_header_and_blocks(&txt);
    sum.exists = true;
    sum.path = p.to_string_lossy().into_owned();
    sum.sae_lib_path = sae_lib_path;
    sum.bytes = txt.len();
    sum.net_state = "UNIFIED_2MB/s".to_string();
    sum.next_win_secs = 0;
    sum
}

pub fn read_latest_sota_guidance(workspace: &Path) -> String {
    read_sota_research_summary(workspace).latest_guidance
}

pub fn format_sota_research_compact(s: &SotaResearchSummary) -> String {
    if !s.exists {
        return "day=none|net=UNIFIED_2MB/s|status=PENDING|papers=0".to_string();
    }
    format!(
        "day={}|net={}(q={})|topic={}|papers={}|runs={}|online={}|status={}|bytes={}",
        s.last_day_utc,
        if s.net_state.is_empty() { "UNIFIED_2MB/s" } else { &s.net_state },
        s.win_queries,
        s.last_topic,
        s.last_papers_count,
        s.total_runs,
        s.online_runs,
        s.last_status,
        s.bytes
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{default_topic_action, select_daily_topic};

    #[test]
    fn all_eight_sota_topics_produce_distinct_guidance_actions() {
        let mut topics = HashSet::new();
        let mut actions = HashSet::new();
        for run_idx in 0..8u64 {
            let (tid, title, _, _) = select_daily_topic(run_idx);
            let act = default_topic_action(tid);
            assert!(!tid.is_empty() && !title.is_empty() && !act.is_empty());
            topics.insert(tid);
            actions.insert(act);
        }
        assert_eq!(topics.len(), 8);
        assert_eq!(actions.len(), 8);
    }
}
