//! Creation & Thread Eccentricity Explorer, Creativity Journal, and 4-Day (96h)
//! Multi-Stage Design Philosophy Optimization Campaign Engine.
//!
//! Pure Rust (`std`-only), zero external crates. Used by both `sc_top_runs` (`U:` opcodes)
//! and `sc_top_runs_deep_calc` (background daemon & system tray).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use stackc::compiler_facade::altbt_swar::frustum_cull_spheres_64;
use stackc::compiler_facade::components::merge_programs;
use stackc::compiler_facade::graph_opt::{analyze_program_graphs, analyze_program_hyperbolic_focal};
use stackc::compiler_facade::optimizer::optimize_program;
use stackc::compiler_facade::parser::parse_source;
use stackc::deep_io::{now_secs, read_text_lossy, write_atomic_str as write_atomic};
use stackc::deep_log_pruner;
use stackc::engine_facade::ecstatica_engine::{CpuEcstaticaRenderer, ParallelPool, TileGrid};
use stackc::engine_facade::hf_particulate::eval_particulate_grain;
use stackc::engine_facade::hyperfocal::{halton, pn_pack_2to1, pn_unpack_2to1};
use stackc::engine_facade::solis_world::{GameState, InputState};
use crate::msop_planner::eval_fiber_anisotropy_point;
use stackc::sae;

pub const JOURNAL_FILE_NAME: &str = "CREATIVITY_ECCENTRICITY_JOURNAL.txt";
pub const CAMPAIGN_FILE_NAME: &str = "DEEP_CALC_CAMPAIGN.txt";
pub const FINDINGS_FILE_NAME: &str = "DEEP_CALC_PHILOSOPHY_FINDINGS.txt";
pub const CREATIVE_ROLLING_WINDOW_SECS: u64 = 3 * 24 * 3600;
pub const CAMPAIGN_GEN_SEED_STRIDE: usize = 50_021;

pub const DOMAIN_NAMES: [&str; 8] = [
    "Compiler/DualStack",
    "Hyperfocal/Conic",
    "Particulate/Lineiness",
    "Vocal/Klatt-LF",
    "Combinatorial/SAT",
    "Compression/SAE",
    "PolyNum/SWAR",
    "Win32/ZeroCrate",
];

#[derive(Clone, Debug)]
pub struct CreationEccentricity {
    pub rel_path: String,
    pub category: String,
    pub bytes: usize,
    pub loc: usize,
    pub fn_count: usize,
    pub comment_ratio: f64,
    pub math_density: f64,
    pub bit_density: f64,
    pub domain_fusion: usize,
    pub domains: Vec<String>,
    pub structural_ecc: f64,
    pub philosophy_tension: f64,
    pub eccentricity_score: f64,
    pub archetype: String,
    pub tension_note: String,
}

#[derive(Clone, Debug)]
pub struct MotifStat {
    pub name: String,
    pub hits: usize,
    pub files_touched: usize,
    pub thread_mentions: usize,
    pub signature: String,
}

#[derive(Clone, Debug)]
pub struct ThreadEvolutionSummary {
    pub transcript_user_turns: usize,
    pub transcript_asst_turns: usize,
    pub neural_notes: usize,
    pub ledger_files: usize,
    pub ledger_bytes: usize,
    pub phase_transitions: usize,
    pub domain_jump_rate: f64,
    pub top_thread_leaps: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct EccentricityReport {
    pub epoch_secs: u64,
    pub creations_scanned: usize,
    pub total_loc: usize,
    pub mean_eccentricity: f64,
    pub max_eccentricity: f64,
    pub creative_diversity: f64,
    pub philosophy_alignment: f64,
    pub threads: ThreadEvolutionSummary,
    pub top_creations: Vec<CreationEccentricity>,
    pub productive_eccentricities: Vec<String>,
    pub philosophy_tensions: Vec<String>,
    pub motifs: Vec<MotifStat>,
}

#[derive(Clone, Debug)]
pub struct JournalSummary {
    pub exists: bool,
    pub path: String,
    pub entries: usize,
    pub last_epoch: u64,
    pub last_mean_ecc: f64,
    pub last_phil_align: f64,
    pub last_trigger: String,
    pub trend: String,
}

#[derive(Clone, Debug)]
pub struct CampaignStage {
    pub id: String,
    pub day: usize,
    pub pillar: String,
    pub title: String,
    pub units_done: usize,
    pub units_total: usize,
    pub target_hours: f64,
    pub best_score: f64,
    pub best_summary: String,
    pub discoveries: usize,
    pub status: String,
}

#[derive(Clone, Debug)]
pub struct CampaignState {
    pub version: usize,
    pub created_ts: u64,
    pub updated_ts: u64,
    pub total_cycles: usize,
    pub total_compute_ms: f64,
    pub total_discoveries: usize,
    pub epoch_gen: usize,
    pub epoch_started_ts: u64,
    pub rolling: bool,
    pub rollover_window_secs: u64,
    pub last_ws_fp: String,
    pub total_rollovers: usize,
    pub stages: Vec<CampaignStage>,
}

fn count_kw_hits(haystack_lower: &str, patterns: &[&str]) -> usize {
    let mut sum = 0usize;
    for p in patterns {
        sum += haystack_lower.matches(p).count();
    }
    sum
}

struct RawCreation {
    rel_path: String,
    category: String,
    bytes: usize,
    loc: usize,
    fn_count: usize,
    comment_ratio: f64,
    math_density: f64,
    bit_density: f64,
    line_mean: f64,
    line_std: f64,
    domains: Vec<String>,
    has_cache: bool,
    has_hfpart: bool,
}

fn collect_creation_paths(workspace: &Path) -> Vec<(String, String, PathBuf)> {
    let mut out = Vec::new();
    let specs = [
        ("src", "rs", "rust_core"),
        ("src/bin", "rs", "rust_bin"),
        ("crates/stackc-lm/src", "rs", "rust_core"),
        ("crates/stackc-ai/src", "rs", "rust_core"),
        ("crates/stackc-bot/src", "rs", "rust_core"),
        ("crates/stackc-bot/src/bin", "rs", "rust_bin"),
        ("crates/stackc-hyperwin/src", "rs", "rust_core"),
        ("crates/stackc-hyperwin/src/bin", "rs", "rust_bin"),
        ("crates/stackc-dos/src", "rs", "rust_core"),
        ("crates/stackc-dos/src/bin", "rs", "rust_bin"),
        ("crates/stackc-games/src", "rs", "rust_core"),
        ("crates/stackc-games/src/bin", "rs", "rust_bin"),
        ("selfhost", "rs", "selfhost"),
        ("games", "sc", "sc_game"),
        ("examples", "sc", "sc_example"),
        ("stdlib", "sclib", "stdlib"),
        ("games", "html", "html_studio"),
        ("examples", "html", "html_studio"),
        (".", "html", "html_studio"),
    ];
    for (sub, ext_want, cat) in specs {
        let dir = if sub == "." {
            workspace.to_path_buf()
        } else {
            workspace.join(sub)
        };
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some(ext_want) {
                    let fname = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown");
                    let rel = if sub == "." {
                        fname.to_string()
                    } else {
                        format!("{}/{}", sub, fname)
                    };
                    out.push((rel, cat.to_string(), p));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn detect_domains(lower: &str) -> Vec<String> {
    let rules: [(&str, &[&str]); 8] = [
        (
            "Compiler/DualStack",
            &[
                "@mem(", "@cache(", "@call(", "functio ", "optimize_program", "verify_program",
                "sc-ir", "vm_exec",
            ],
        ),
        (
            "Hyperfocal/Conic",
            &[
                "hyperfocal", "asinh", "hf_zbuf", "tspline", "confocal", "mobius", "glome",
                "beltrami",
            ],
        ),
        (
            "Particulate/Lineiness",
            &[
                "lineiness", "hfpart", "strandsoa", "hfparticulate", "curl_noise", "vortex",
                "std/fiber", "fiber_",
            ],
        ),
        (
            "Vocal/Klatt-LF",
            &[
                "klatt", "formant", "glottal", "piriform", "viseme", "phoneme", "subglottal",
                "h1h2",
            ],
        ),
        (
            "Combinatorial/SAT",
            &[
                "hypersat", "chromatix", "cdcl", "d2c", "3color", "sudoku", "lattice",
                "usvp",
            ],
        ),
        (
            "Compression/SAE",
            &[
                "sae_flag", "rans", "slz1", "dws_patch", "novelty_amplitude", "sc_sha256",
                "sc_sae", ".sai",
            ],
        ),
        (
            "PolyNum/SWAR",
            &[
                "poly_num", "poly_enc", "pn_pack", "altbt", "swar", "cheb", "morton",
                "snake4", "poly4",
            ],
        ),
        (
            "Win32/ZeroCrate",
            &[
                "extern \"system\"", "user32", "gdi32", "shell32", "msiopen", "xinput",
                "createdibsection", "shell_notifyiconw",
            ],
        ),
    ];
    let mut found = Vec::new();
    for (name, kws) in rules {
        if kws.iter().any(|k| lower.contains(k)) {
            found.push(name.to_string());
        }
    }
    found
}

fn analyze_raw_creation(rel: String, cat: String, path: &Path) -> Option<RawCreation> {
    let txt = read_text_lossy(path)?;
    let bytes = txt.len();
    let mut loc = 0usize;
    let mut comments = 0usize;
    let mut fn_count = 0usize;
    let mut lens: Vec<f64> = Vec::new();
    for line in txt.lines() {
        let tr = line.trim();
        if tr.is_empty() {
            continue;
        }
        loc += 1;
        lens.push(line.len() as f64);
        if tr.starts_with("//") || tr.starts_with('#') || tr.starts_with("/*") || tr.starts_with('*') {
            comments += 1;
        }
        if tr.starts_with("fn ")
            || tr.starts_with("pub fn ")
            || tr.starts_with("functio ")
            || tr.starts_with("function ")
        {
            fn_count += 1;
        }
    }
    let loc_safe = loc.max(1) as f64;
    let line_mean = if lens.is_empty() {
        0.0
    } else {
        lens.iter().sum::<f64>() / (lens.len() as f64)
    };
    let line_var = if lens.is_empty() {
        0.0
    } else {
        lens.iter()
            .map(|x| {
                let d = *x - line_mean;
                d * d
            })
            .sum::<f64>()
            / (lens.len() as f64)
    };
    let line_std = line_var.sqrt();
    let lower = txt.to_ascii_lowercase();

    let math_hits = count_kw_hits(
        &lower,
        &[
            "asinh", "atanh", "tanh", "sinh", "smin", "smax", "sqrt", "sin(", "cos(",
            "atan2", "exp(", "lerp", "clamp", "dot(", "cross(", "smoothstep", "tspline",
            "nurbs", "mobius", "hopf", "beltrami",
        ],
    );
    let bit_hits = count_kw_hits(
        &lower,
        &[
            "<<", ">>", "& 0x", "^ ", "count_ones", "leading_zeros", "trailing_zeros", "u128",
            "i128", "swar", "altbt", "btb64", "rans", "slz1",
        ],
    );
    let domains = detect_domains(&lower);
    let comment_ratio = (comments as f64) / loc_safe;
    let has_cache = lower.contains("@cache(");
    let has_hfpart = lower.contains("hfpart") || lower.contains("lineiness") || lower.contains("std/fiber");

    Some(RawCreation {
        rel_path: rel,
        category: cat,
        bytes,
        loc,
        fn_count,
        comment_ratio,
        math_density: (math_hits as f64) * 100.0 / loc_safe,
        bit_density: (bit_hits as f64) * 100.0 / loc_safe,
        line_mean,
        line_std,
        domains,
        has_cache,
        has_hfpart,
    })
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let m = vals.iter().sum::<f64>() / (vals.len() as f64);
    let v = vals
        .iter()
        .map(|x| {
            let d = *x - m;
            d * d
        })
        .sum::<f64>()
        / (vals.len() as f64);
    (m, v.sqrt().max(1e-6))
}

fn classify_thread_domain(tags: &str) -> &'static str {
    let l = tags.to_ascii_lowercase();
    if l.contains("klatt") || l.contains("voice") || l.contains("mouth") || l.contains("torso") {
        "Vocal/Anatomy"
    } else if l.contains("hf_particulate") || l.contains("lineiness") || l.contains("fiber") {
        "Particulate/Lineiness"
    } else if l.contains("ecstatica") || l.contains("hyperfocal") || l.contains("glome") || l.contains("tspline") || l.contains("tracer") || l.contains("clover") {
        "Hyperfocal/Engine"
    } else if l.contains("sat") || l.contains("chromatix") || l.contains("sudoku") || l.contains("lattice") || l.contains("ntt") || l.contains("prime") {
        "Combinatorial/Solvers"
    } else if l.contains("sae") || l.contains("dws") || l.contains("compress") || l.contains("rans") {
        "Compression/SAE"
    } else if l.contains("msop") || l.contains("deep_calc") || l.contains("opt_") || l.contains("stdlib") {
        "MetaOpt/Companion"
    } else if l.contains("poly") || l.contains("pow2") || l.contains("altbt") || l.contains("btb64") {
        "PolyNum/SWAR"
    } else {
        "General"
    }
}

fn scan_threads_and_ledgers(workspace: &Path) -> (ThreadEvolutionSummary, String) {
    let ledger_names = [
        "conversation_transcript.txt",
        "DYNAVEN_NEURAL_NOTES.txt",
        "HYPERFOCAL_ECSTATICA_ENGINE_LOG.txt",
        "COMPRESSION_AND_CRAFT_LEDGER.txt",
        "POLY_NUMERAL_JOURNAL.txt",
        "OPTICODE_GRAPHICS_NOTES.txt",
        "HYPERFOCAL_TSPLINE_RENDERING_LOG.txt",
        "HOW_BS9_OMEGA_SUDOKU_SOLVER_WORKS.txt",
        "DESIGN_PHILOSOPHY.txt",
    ];
    let mut ledger_files = 0usize;
    let mut ledger_bytes = 0usize;
    let mut transcript_user_turns = 0usize;
    let mut transcript_asst_turns = 0usize;
    let mut neural_notes = 0usize;
    let mut phase_transitions = 0usize;
    let mut leaps = Vec::new();
    let mut combined_thread_text = String::new();

    for name in ledger_names {
        let p = workspace.join(name);
        if let Some(txt) = read_text_lossy(&p) {
            ledger_files += 1;
            ledger_bytes += txt.len();
            if name == "conversation_transcript.txt" {
                transcript_user_turns = txt.matches("[USER #").count();
                transcript_asst_turns = txt.matches("[ASSISTANT #").count();
            } else if name == "DYNAVEN_NEURAL_NOTES.txt" {
                let mut prev_dom = "";
                let mut prev_id = String::new();
                for l in txt.lines() {
                    if let Some(rest) = l.strip_prefix("N|") {
                        let parts: Vec<&str> = rest.split('|').collect();
                        if parts.len() >= 4 {
                            neural_notes += 1;
                            let nid = parts[0].trim();
                            let dom = classify_thread_domain(parts[3]);
                            if !prev_dom.is_empty() && dom != prev_dom {
                                phase_transitions += 1;
                                if leaps.len() < 12 {
                                    leaps.push(format!("{}({})->{}({})", prev_id, prev_dom, nid, dom));
                                }
                            }
                            prev_dom = dom;
                            prev_id = nid.to_string();
                        }
                    }
                }
            }
            // Keep trailing ~200 KB of each ledger for motif text matching (bounded RAM)
            if txt.len() > 200_000 {
                let mut start = txt.len() - 200_000;
                while start < txt.len() && !txt.is_char_boundary(start) {
                    start += 1;
                }
                combined_thread_text.push_str(&txt[start..]);
            } else {
                combined_thread_text.push_str(&txt);
            }
            combined_thread_text.push('\n');
        }
    }

    let domain_jump_rate = if neural_notes > 1 {
        (phase_transitions as f64) * 100.0 / ((neural_notes - 1) as f64)
    } else {
        0.0
    };
    (
        ThreadEvolutionSummary {
            transcript_user_turns,
            transcript_asst_turns,
            neural_notes,
            ledger_files,
            ledger_bytes,
            phase_transitions,
            domain_jump_rate,
            top_thread_leaps: leaps,
        },
        combined_thread_text.to_ascii_lowercase(),
    )
}

/// Explores eccentricities across codebase creations, thread logs, and design philosophy pillars.
pub fn explore_eccentricities(workspace: &Path) -> EccentricityReport {
    let paths = collect_creation_paths(workspace);
    let mut raws = Vec::with_capacity(paths.len());
    let mut raw_texts_lower: Vec<String> = Vec::with_capacity(paths.len());

    for (rel, cat, p) in paths {
        if let Some(rc) = analyze_raw_creation(rel, cat, &p) {
            let low = read_text_lossy(&p).unwrap_or_default().to_ascii_lowercase();
            raw_texts_lower.push(low);
            raws.push(rc);
        }
    }

    let total_loc: usize = raws.iter().map(|r| r.loc).sum();
    let log_locs: Vec<f64> = raws.iter().map(|r| ((r.loc + 1) as f64).ln()).collect();
    let math_ds: Vec<f64> = raws.iter().map(|r| r.math_density).collect();
    let bit_ds: Vec<f64> = raws.iter().map(|r| r.bit_density).collect();
    let fusions: Vec<f64> = raws.iter().map(|r| r.domains.len() as f64).collect();
    let stds: Vec<f64> = raws.iter().map(|r| r.line_std).collect();

    let (m_loc, s_loc) = mean_std(&log_locs);
    let (m_math, s_math) = mean_std(&math_ds);
    let (m_bit, s_bit) = mean_std(&bit_ds);
    let (m_fus, s_fus) = mean_std(&fusions);
    let (m_std, s_std) = mean_std(&stds);

    let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
    for d in DOMAIN_NAMES {
        domain_counts.insert(d.to_string(), 0);
    }

    let mut creations = Vec::with_capacity(raws.len());
    let mut sum_ecc = 0.0f64;
    let mut max_ecc = 0.0f64;
    let mut sum_tension = 0.0f64;

    let mut monolith_list = Vec::new();
    let mut html_heavy_list = Vec::new();
    let mut sc_no_cache = 0usize;
    let mut sc_no_hfpart = 0usize;
    let mut sc_total = 0usize;
    let mut win32_zerocrate_cnt = 0usize;
    let mut poly_domain_cnt = 0usize;

    for r in &raws {
        for d in &r.domains {
            *domain_counts.entry(d.clone()).or_insert(0) += 1;
        }
        if r.domains.len() >= 3 {
            poly_domain_cnt += 1;
        }
        if r.domains.iter().any(|d| d == "Win32/ZeroCrate") {
            win32_zerocrate_cnt += 1;
        }

        let z_loc = (((r.loc + 1) as f64).ln() - m_loc).abs() / s_loc;
        let z_math = (r.math_density - m_math).max(0.0) / s_math;
        let z_bit = (r.bit_density - m_bit).max(0.0) / s_bit;
        let z_fus = (r.domains.len() as f64 - m_fus).max(0.0) / s_fus;
        let z_std = (r.line_std - m_std).abs() / s_std;

        let z_norm = (z_loc * z_loc + z_math * z_math + z_bit * z_bit + z_fus * z_fus * 1.4 + z_std * z_std).sqrt();
        let structural_ecc = (1.0 + (r.line_std / r.line_mean.max(8.0)).powi(2)).sqrt();
        let ecc_score = (z_norm * 20.5 + (r.domains.len() as f64) * 5.2).clamp(0.0, 100.0);

        // Compute concrete philosophy tension (monolith drag, HTML >160KB, SC cache/hfpart gaps)
        let mut tension = 0.0f64;
        let mut t_notes = Vec::new();
        if r.category.starts_with("rust") && r.loc > 2200 {
            let excess = ((r.loc - 2200) as f64 / 150.0).min(55.0);
            tension += 20.0 + excess;
            t_notes.push(format!("monolith={}LOC", r.loc));
            monolith_list.push(format!("{}({}LOC/{}fn)", r.rel_path, r.loc, r.fn_count));
        }
        if r.category == "html_studio" && r.bytes > 160 * 1024 {
            tension += 30.0 + ((r.bytes - 160 * 1024) as f64 / 4096.0).min(40.0);
            t_notes.push(format!("html_size={:.1}KB>160KB", r.bytes as f64 / 1024.0));
            html_heavy_list.push(format!("{}({:.1}KB)", r.rel_path, r.bytes as f64 / 1024.0));
        }
        if r.category == "sc_game" || r.category == "sc_example" {
            sc_total += 1;
            if !r.has_cache {
                sc_no_cache += 1;
                tension += 12.0;
                t_notes.push("missing_@cache".into());
            }
            if r.category == "sc_example" && !r.has_hfpart {
                sc_no_hfpart += 1;
                tension += 8.0;
                t_notes.push("no_hfpart".into());
            }
        }
        if r.fn_count > 0 && (r.loc as f64 / r.fn_count as f64) > 85.0 {
            tension += 10.0;
            t_notes.push("dense_fns".into());
        }
        let tension_clamped = tension.clamp(0.0, 100.0);
        let tension_note = if t_notes.is_empty() {
            "aligned".to_string()
        } else {
            t_notes.join("+")
        };

        let archetype = if r.domains.len() >= 4 {
            "Cross-Domain Synthesizer"
        } else if r.loc > 2500 {
            "Hyper-Scale Monolith"
        } else if r.bit_density > 16.0 {
            "Bit-Level Contortionist"
        } else if r.math_density > 22.0 {
            "Hyper-Math Sculptor"
        } else if r.domains.iter().any(|d| d == "Win32/ZeroCrate") {
            "Zero-Crate Win32 Sorcerer"
        } else if tension_clamped >= 25.0 {
            "Philosophy Stretcher"
        } else {
            "Precision Kernel"
        }
        .to_string();

        sum_ecc += ecc_score;
        max_ecc = max_ecc.max(ecc_score);
        sum_tension += tension_clamped;

        creations.push(CreationEccentricity {
            rel_path: r.rel_path.clone(),
            category: r.category.clone(),
            bytes: r.bytes,
            loc: r.loc,
            fn_count: r.fn_count,
            comment_ratio: r.comment_ratio,
            math_density: r.math_density,
            bit_density: r.bit_density,
            domain_fusion: r.domains.len(),
            domains: r.domains.clone(),
            structural_ecc,
            philosophy_tension: tension_clamped,
            eccentricity_score: ecc_score,
            archetype,
            tension_note,
        });
    }

    creations.sort_by(|a, b| {
        b.eccentricity_score
            .partial_cmp(&a.eccentricity_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.rel_path.cmp(&b.rel_path))
    });

    // Domain Shannon entropy (normalized 0..100)
    let dom_sum: usize = domain_counts.values().sum();
    let creative_diversity = if dom_sum > 0 {
        let mut h = 0.0f64;
        for &c in domain_counts.values() {
            if c > 0 {
                let p = (c as f64) / (dom_sum as f64);
                h -= p * p.ln();
            }
        }
        let max_h = (DOMAIN_NAMES.len() as f64).ln();
        (h / max_h * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    let n_creations = creations.len().max(1) as f64;
    let mean_eccentricity = sum_ecc / n_creations;
    let philosophy_alignment = (100.0 - (sum_tension / n_creations)).clamp(0.0, 100.0);

    let (threads, thread_lower) = scan_threads_and_ledgers(workspace);

    // Signature creative motifs across code & thread history
    let motif_specs: [(&str, &[&str], &str); 8] = [
        ("Asinh_HyperFocal_Continuum", &["hyperfocal", "asinh", "hf_zbuf"], "One monotonic depth coordinate across all renderers"),
        ("Polygonal_u128_SWAR_Bijections", &["poly_num", "pn_pack", "altbt", "swar"], "Division-free integer bijections + 21/64-lane SWAR masks"),
        ("ZeroCrate_Win32_MSI_Sorcery", &["extern \"system\"", "shell_notifyiconw", "msiopendatabasew", "createdibsection"], "Direct Win32/GDI/MSI ABI bindings without third-party crates"),
        ("Anisotropic_Lineiness_Particulates", &["lineiness", "hfpart", "strandsoa", "std/fiber"], "Unified C1 mist/fur/hair filament field with O(N) StrandSoA"),
        ("Klatt_LF_Acoustic_Articulation", &["klatt", "piriform", "subglottal", "viseme"], "Formant-physics vocal tract synthesized inline with 3D meshes"),
        ("D2C_3Color_HyperSAT_Reductions", &["d2c", "chromatix", "hypersat", "cdcl"], "Graph-theoretic 3-coloring <-> 3-SAT dual-verified solvers"),
        ("DWS_SLZ1_rANS_Entropy_Craft", &["dws_patch", "slz1", "rans", "sae_flag"], "44-bit Diversity-Within-Similarity handles + rANS offline bundles"),
        ("MSOP_Autonomous_SelfAudit", &["sc_top_runs", "msop_planner", "deep_calc", "u:scan"], "Closed-loop opcode telemetry + offline background campaign"),
    ];
    let mut motifs = Vec::with_capacity(motif_specs.len());
    for (name, kws, sig) in motif_specs {
        let mut hits = 0usize;
        let mut files_touched = 0usize;
        for low in &raw_texts_lower {
            let h = count_kw_hits(low, kws);
            if h > 0 {
                hits += h;
                files_touched += 1;
            }
        }
        let thread_mentions = count_kw_hits(&thread_lower, kws);
        motifs.push(MotifStat {
            name: name.to_string(),
            hits,
            files_touched,
            thread_mentions,
            signature: sig.to_string(),
        });
    }

    let productive_eccentricities = vec![
        format!(
            "cross_domain_fusion: {}/{} creations weave >=3 technical domains simultaneously (diversity={:.1}%)",
            poly_domain_cnt,
            creations.len(),
            creative_diversity
        ),
        format!(
            "zero_crate_self_sufficiency: {} files invoke raw Win32/MSI/GDI/XInput ABI directly (0 Cargo dependencies)",
            win32_zerocrate_cnt
        ),
        format!(
            "high_velocity_thread_leaps: {} neural notes across {} domain phase transitions ({:.1}% jump rate across solvers, SDFs, vocals, MSI)",
            threads.neural_notes,
            threads.phase_transitions,
            threads.domain_jump_rate
        ),
        format!(
            "compressed_world_literacy: {} text ledgers totaling {:.1} KB keep mathematical invariants & visual audits inspectable offline",
            threads.ledger_files,
            threads.ledger_bytes as f64 / 1024.0
        ),
        format!(
            "self_reflective_loop: sc_top_runs + sc_top_runs_deep_calc continuously re-measure their own compiler, engine, bundles, and philosophy"
        ),
    ];

    let mut philosophy_tensions = Vec::new();
    philosophy_tensions.push(if monolith_list.is_empty() {
        "monolith_control: 0 Rust files exceed 2200 LOC".to_string()
    } else {
        format!(
            "monolith_sprawl: {} giant Rust files exceed 2200 LOC [{}] -> tension against Pillar 6 modular clarity",
            monolith_list.len(),
            monolith_list.join(", ")
        )
    });
    philosophy_tensions.push(format!(
        "sc_adoption_lag: {}/{} .sc files omit @cache() window pinning and {}/{} omit hfpart/std_fiber -> Pillar 3/6 gap",
        sc_no_cache, sc_total, sc_no_hfpart, sc_total
    ));
    philosophy_tensions.push(if html_heavy_list.is_empty() {
        "html_size_budget: all scanned HTML studios fit <=160 KB target".to_string()
    } else {
        format!(
            "html_size_drift: {} HTML files exceed 160 KB [{}] -> Pillar 1 Math-Over-Megabytes tension",
            html_heavy_list.len(),
            html_heavy_list.join(", ")
        )
    });
    philosophy_tensions.push(format!(
        "creative_churn_vs_consolidation: {:.1}% neural domain-jump rate creates rich primitives faster than downstream examples absorb them",
        threads.domain_jump_rate
    ));
    philosophy_tensions.push(
        "background_headroom: 4-day multi-stage campaign targets 15 legacy SLZ1->rANS bundles, 3 SAE SHA-256 aliases (~616KB), and >=10x fiber anisotropy envelope".to_string()
    );

    EccentricityReport {
        epoch_secs: now_secs(),
        creations_scanned: creations.len(),
        total_loc,
        mean_eccentricity,
        max_eccentricity: max_ecc,
        creative_diversity,
        philosophy_alignment,
        threads,
        top_creations: creations,
        productive_eccentricities,
        philosophy_tensions,
        motifs,
    }
}

pub fn format_eccentricity_lines(rep: &EccentricityReport, top_n: usize, idx: usize) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "{}|U|ECC|OK|creations={}|loc={}|mean_ecc={:.2}|max_ecc={:.2}|diversity={:.1}|phil_align={:.1}|notes={}|jumps={}/{}({:.1}%)|ledgers={}({:.1}KB)",
        idx,
        rep.creations_scanned,
        rep.total_loc,
        rep.mean_eccentricity,
        rep.max_eccentricity,
        rep.creative_diversity,
        rep.philosophy_alignment,
        rep.threads.neural_notes,
        rep.threads.phase_transitions,
        rep.threads.neural_notes.saturating_sub(1),
        rep.threads.domain_jump_rate,
        rep.threads.ledger_files,
        rep.threads.ledger_bytes as f64 / 1024.0
    ));
    for c in rep.top_creations.iter().take(top_n.clamp(1, 25)) {
        lines.push(format!(
            "{}|U|ECC_TOP|path={}|cat={}|ecc={:.2}|struct={:.2}|tension={:.1}|loc={}|math={:.1}|bit={:.1}|fusion={}|arch={}|note={}",
            idx,
            c.rel_path,
            c.category,
            c.eccentricity_score,
            c.structural_ecc,
            c.philosophy_tension,
            c.loc,
            c.math_density,
            c.bit_density,
            c.domain_fusion,
            c.archetype,
            c.tension_note
        ));
    }
    for m in &rep.motifs {
        lines.push(format!(
            "{}|U|ECC_MOTIF|name={}|hits={}|files={}|threads={}|sig={}",
            idx, m.name, m.hits, m.files_touched, m.thread_mentions, m.signature
        ));
    }
    for (pi, p) in rep.productive_eccentricities.iter().enumerate() {
        lines.push(format!("{}|U|ECC_PROD|i={}|{}", idx, pi + 1, p));
    }
    for (ti, t) in rep.philosophy_tensions.iter().enumerate() {
        lines.push(format!("{}|U|ECC_TENSION|i={}|{}", idx, ti + 1, t));
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Creativity & Eccentricity Journal (`CREATIVITY_ECCENTRICITY_JOURNAL.txt`)
// ---------------------------------------------------------------------------

pub fn tail_journal_headers(workspace: &Path, n: usize) -> Vec<String> {
    let jp = workspace.join(JOURNAL_FILE_NAME);
    let Some(txt) = read_text_lossy(&jp) else {
        return Vec::new();
    };
    let mut headers: Vec<String> = txt
        .lines()
        .filter(|l| l.starts_with("CEJ1|"))
        .map(|s| s.to_string())
        .collect();
    if headers.len() > n {
        headers.split_off(headers.len() - n)
    } else {
        headers
    }
}

fn parse_cej_kv(line: &str, key: &str) -> Option<String> {
    for part in line.split('|') {
        if let Some((k, v)) = part.split_once('=') {
            if k == key {
                return Some(v.to_string());
            }
        }
    }
    None
}

pub fn read_journal_summary(workspace: &Path) -> JournalSummary {
    let jp = workspace.join(JOURNAL_FILE_NAME);
    let path_str = jp.display().to_string();
    let Some(txt) = read_text_lossy(&jp) else {
        return JournalSummary {
            exists: false,
            path: path_str,
            entries: 0,
            last_epoch: 0,
            last_mean_ecc: 0.0,
            last_phil_align: 0.0,
            last_trigger: "none".into(),
            trend: "uninitialized".into(),
        };
    };
    let headers: Vec<&str> = txt.lines().filter(|l| l.starts_with("CEJ1|")).collect();
    let max_entry_id = headers
        .iter()
        .filter_map(|h| parse_cej_kv(h, "entry").and_then(|v| v.parse::<usize>().ok()))
        .max()
        .unwrap_or(0);
    let entries = headers.len().max(max_entry_id);
    let Some(last) = headers.last().copied() else {
        return JournalSummary {
            exists: true,
            path: path_str,
            entries: 0,
            last_epoch: 0,
            last_mean_ecc: 0.0,
            last_phil_align: 0.0,
            last_trigger: "none".into(),
            trend: "empty".into(),
        };
    };
    let last_epoch = parse_cej_kv(last, "ts").and_then(|v| v.parse().ok()).unwrap_or(0);
    let last_mean_ecc = parse_cej_kv(last, "mean_ecc").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let last_phil_align = parse_cej_kv(last, "phil_align").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let last_trigger = parse_cej_kv(last, "trigger").unwrap_or_else(|| "manual".into());
    let delta_ecc: f64 = parse_cej_kv(last, "delta_ecc").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let delta_align: f64 = parse_cej_kv(last, "delta_align").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let trend = if entries <= 1 {
        "baseline".to_string()
    } else if delta_align > 0.15 {
        format!("converging(+{:.2}align)", delta_align)
    } else if delta_ecc.abs() > 0.25 {
        format!("shifting({:+.2}ecc)", delta_ecc)
    } else {
        "steady".to_string()
    };
    JournalSummary {
        exists: true,
        path: path_str,
        entries,
        last_epoch,
        last_mean_ecc,
        last_phil_align,
        last_trigger,
        trend,
    }
}

pub fn append_journal_entry(
    workspace: &Path,
    rep: &EccentricityReport,
    trigger: &str,
    note: &str,
    upgrades: &[String],
) -> Result<(usize, f64, f64), String> {
    let jp = workspace.join(JOURNAL_FILE_NAME);
    let prev = read_journal_summary(workspace);
    let entry_id = prev.entries + 1;
    let delta_ecc = if prev.entries > 0 {
        rep.mean_eccentricity - prev.last_mean_ecc
    } else {
        0.0
    };
    let delta_align = if prev.entries > 0 {
        rep.philosophy_alignment - prev.last_phil_align
    } else {
        0.0
    };

    let mut existing = read_text_lossy(&jp).unwrap_or_else(|| {
        "================================================================================\n\
         stackC & EcstaticaHF — CREATIVITY & ECCENTRICITY JOURNAL\n\
         Generated by sc_top_runs (U:journal) & sc_top_runs_deep_calc (background)\n\
         ================================================================================\n\n"
            .to_string()
    });

    let safe_trig = trigger.replace(['|', '\n', '\r'], "_");
    let mut blk = String::new();
    blk.push_str(&format!(
        "CEJ1|entry={}|ts={}|trigger={}|creations={}|notes={}|mean_ecc={:.2}|max_ecc={:.2}|diversity={:.1}|phil_align={:.1}|delta_ecc={:+.2}|delta_align={:+.2}\n",
        entry_id,
        rep.epoch_secs,
        safe_trig,
        rep.creations_scanned,
        rep.threads.neural_notes,
        rep.mean_eccentricity,
        rep.max_eccentricity,
        rep.creative_diversity,
        rep.philosophy_alignment,
        delta_ecc,
        delta_align
    ));
    blk.push_str("--------------------------------------------------------------------------------\n");
    if !note.trim().is_empty() {
        blk.push_str(&format!("Note: {}\n", note.trim()));
    }
    blk.push_str(&format!(
        "Threads: user_turns={}, asst_turns={}, neural_notes={}, domain_jumps={}/{} ({:.1}%), ledgers={} ({:.1} KB)\n",
        rep.threads.transcript_user_turns,
        rep.threads.transcript_asst_turns,
        rep.threads.neural_notes,
        rep.threads.phase_transitions,
        rep.threads.neural_notes.saturating_sub(1),
        rep.threads.domain_jump_rate,
        rep.threads.ledger_files,
        rep.threads.ledger_bytes as f64 / 1024.0
    ));
    if !rep.threads.top_thread_leaps.is_empty() {
        blk.push_str(&format!("Thread Leaps: {}\n", rep.threads.top_thread_leaps.join(" ; ")));
    }
    blk.push_str("Top Eccentric Creations:\n");
    for c in rep.top_creations.iter().take(8) {
        blk.push_str(&format!(
            "  * {} [{}] ecc={:.2} struct={:.2} tension={:.1} ({} LOC) domains=[{}] note={}\n",
            c.rel_path,
            c.archetype,
            c.eccentricity_score,
            c.structural_ecc,
            c.philosophy_tension,
            c.loc,
            c.domains.join(","),
            c.tension_note
        ));
    }
    blk.push_str("Productive Eccentricities:\n");
    for p in &rep.productive_eccentricities {
        blk.push_str(&format!("  + {}\n", p));
    }
    blk.push_str("Philosophy Tensions & Self-Audit:\n");
    for t in &rep.philosophy_tensions {
        blk.push_str(&format!("  ! {}\n", t));
    }
    if !upgrades.is_empty() {
        blk.push_str("Applied / Queued Upgrades:\n");
        for u in upgrades {
            blk.push_str(&format!("  > {}\n", u));
        }
    }
    blk.push('\n');

    existing.push_str(&blk);
    if existing.len() > 2 * 1024 * 1024 {
        let mut cut = existing.len() - 1024 * 1024;
        while cut < existing.len() && !existing.is_char_boundary(cut) {
            cut += 1;
        }
        if let Some(pos) = existing[cut..].find("CEJ1|") {
            existing = format!(
                "================================================================================\n\
                 stackC & EcstaticaHF — CREATIVITY & ECCENTRICITY JOURNAL (trimmed older entries)\n\
                 ================================================================================\n\n{}",
                &existing[cut + pos..]
            );
        }
    }
    write_atomic(&jp, &existing)?;
    let _ = deep_log_pruner::prune_journal_if_oversize(workspace);
    Ok((entry_id, delta_ecc, delta_align))
}

// ---------------------------------------------------------------------------
// 4-Day (96-Hour / 12-Stage / 28,800-Unit) Design Philosophy Campaign
// ---------------------------------------------------------------------------

pub fn default_4day_campaign() -> CampaignState {
    let now = now_secs();
    let specs: [(&str, usize, &str, &str); 12] = [
        ("d1_thread_eccentricity_atlas", 1, "Pillar8_ProductiveEcc", "Map cross-domain eccentricity bridges across 98+ neural notes & creations"),
        ("d1_monolith_cohesion_decomp", 1, "Pillar6_LowTokenClarity", "Analyze extraction seams inside >2.2k LOC Rust monoliths for zero-bloat splits"),
        ("d1_philosophy_tension_matrix", 1, "Pillar1_8_Alignment", "Optimize multi-pillar weighting vs measured tension hotspots"),
        ("d2_fiber_aniso_pareto_10x", 2, "Pillar5_ScaleContinuity", "Dense Halton (e,f) sweep pushing C1 soft-knee fiber anisotropy >=10.0x"),
        ("d2_hyperfocal_multidim_metric", 2, "Pillar2_CoordTruth", "Probe hyperfocal asinh/tanh bridge metrics across dims 2..=10 for min distortion"),
        ("d2_tspline_c2_seam_stability", 2, "Pillar5_ScaleContinuity", "Stress particulate curl/grain & C2 rational spline seams across aspect ratios"),
        ("d3_sae_rans_entropy_frontier", 3, "Pillar1_4_DenseOffline", "Evaluate exact Shannon entropy & rANS gain across all 24 offline .sae bundles"),
        ("d3_polynum_swar_bijection_search", 3, "Pillar3_SWARExecution", "Sweep s=3..66 polygonal bijections & power-of-2 shift classes for 0-div packing"),
        ("d3_compiler_cache_inline_frontier", 3, "Pillar3_6_CacheIR", "Explore @cache region pinning & leaf-inline headroom across all .sc programs"),
        ("d4_solver_phase_transition_map", 4, "Pillar3_ExactKernels", "Map ChromaSAT / D2C / AltBT64 solver phase-transition efficiency offline"),
        ("d4_ecstatica_tile_amdahl_law", 4, "Pillar2_7_TileAmdahl", "Sweep micro-viewport camera angles & thread counts to bound worst-case tile tail"),
        ("d4_design_philosophy_synthesis", 4, "Pillar1_8_Synthesis", "Synthesize 96h findings into Design Philosophy v2.0 upgrade prescriptions"),
    ];
    let stages = specs
        .iter()
        .map(|(id, day, pillar, title)| CampaignStage {
            id: (*id).to_string(),
            day: *day,
            pillar: (*pillar).to_string(),
            title: (*title).to_string(),
            units_done: 0,
            units_total: 2400, // 12 * 2400 = 28,800 units (~4 days at 1 unit / ~12s cycle)
            target_hours: 8.0,
            best_score: 0.0,
            best_summary: "pending".to_string(),
            discoveries: 0,
            status: "PENDING".to_string(),
        })
        .collect();
    CampaignState {
        version: 1,
        created_ts: now,
        updated_ts: now,
        total_cycles: 0,
        total_compute_ms: 0.0,
        total_discoveries: 0,
        epoch_gen: 1,
        epoch_started_ts: now,
        rolling: true,
        rollover_window_secs: CREATIVE_ROLLING_WINDOW_SECS,
        last_ws_fp: String::new(),
        total_rollovers: 0,
        stages,
    }
}

pub fn save_campaign(workspace: &Path, st: &CampaignState) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.stages.len() + 2);
    lines.push(format!(
        "CAMP1|ver={}|created={}|updated={}|cycles={}|compute_ms={:.1}|discoveries={}|gen={}|ep_ts={}|roll={}|win_s={}|rolls={}|ws_fp={}",
        st.version,
        st.created_ts,
        st.updated_ts,
        st.total_cycles,
        st.total_compute_ms,
        st.total_discoveries,
        st.epoch_gen,
        st.epoch_started_ts,
        if st.rolling { 1 } else { 0 },
        st.rollover_window_secs,
        st.total_rollovers,
        st.last_ws_fp.replace(['|', '\n', '\r'], "_")
    ));
    for s in &st.stages {
        lines.push(format!(
            "STAGE|id={}|day={}|pillar={}|done={}|total={}|hrs={:.1}|best={:.4}|disc={}|status={}|summary={}|title={}",
            s.id,
            s.day,
            s.pillar,
            s.units_done,
            s.units_total,
            s.target_hours,
            s.best_score,
            s.discoveries,
            s.status,
            s.best_summary.replace(['|', '\n', '\r'], ";"),
            s.title.replace(['|', '\n', '\r'], ";")
        ));
    }
    write_atomic(&workspace.join(CAMPAIGN_FILE_NAME), &(lines.join("\n") + "\n"))
}

pub fn load_or_seed_campaign(workspace: &Path) -> CampaignState {
    let cp = workspace.join(CAMPAIGN_FILE_NAME);
    let Some(txt) = read_text_lossy(&cp) else {
        let st = default_4day_campaign();
        let _ = save_campaign(workspace, &st);
        return st;
    };
    let mut st = default_4day_campaign();
    let mut parsed_stages: HashMap<String, CampaignStage> = HashMap::new();
    let mut saw_ep_ts = false;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("CAMP1|") {
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "ver" => st.version = v.parse().unwrap_or(1),
                        "created" => st.created_ts = v.parse().unwrap_or(st.created_ts),
                        "updated" => st.updated_ts = v.parse().unwrap_or(st.updated_ts),
                        "cycles" => st.total_cycles = v.parse().unwrap_or(0),
                        "compute_ms" => st.total_compute_ms = v.parse().unwrap_or(0.0),
                        "discoveries" => st.total_discoveries = v.parse().unwrap_or(0),
                        "gen" => st.epoch_gen = v.parse::<usize>().unwrap_or(1).max(1),
                        "ep_ts" => {
                            st.epoch_started_ts = v.parse().unwrap_or(st.created_ts);
                            saw_ep_ts = true;
                        }
                        "roll" => st.rolling = v != "0" && !v.eq_ignore_ascii_case("false"),
                        "win_s" => st.rollover_window_secs = v.parse::<u64>().unwrap_or(CREATIVE_ROLLING_WINDOW_SECS).max(60),
                        "rolls" => st.total_rollovers = v.parse().unwrap_or(0),
                        "ws_fp" => st.last_ws_fp = v.to_string(),
                        _ => {}
                    }
                }
            }
            if !saw_ep_ts {
                st.epoch_started_ts = st.created_ts;
            }
        } else if let Some(rest) = line.strip_prefix("STAGE|") {
            let mut cs = CampaignStage {
                id: String::new(),
                day: 1,
                pillar: String::new(),
                title: String::new(),
                units_done: 0,
                units_total: 2400,
                target_hours: 8.0,
                best_score: 0.0,
                best_summary: "pending".into(),
                discoveries: 0,
                status: "PENDING".into(),
            };
            for p in rest.split('|') {
                if let Some((k, v)) = p.split_once('=') {
                    match k {
                        "id" => cs.id = v.to_string(),
                        "day" => cs.day = v.parse().unwrap_or(1),
                        "pillar" => cs.pillar = v.to_string(),
                        "done" => cs.units_done = v.parse().unwrap_or(0),
                        "total" => cs.units_total = v.parse().unwrap_or(2400).max(1),
                        "hrs" => cs.target_hours = v.parse().unwrap_or(8.0),
                        "best" => cs.best_score = v.parse().unwrap_or(0.0),
                        "disc" => cs.discoveries = v.parse().unwrap_or(0),
                        "status" => cs.status = v.to_string(),
                        "summary" => cs.best_summary = v.to_string(),
                        "title" => cs.title = v.to_string(),
                        _ => {}
                    }
                }
            }
            if !cs.id.is_empty() {
                parsed_stages.insert(cs.id.clone(), cs);
            }
        }
    }
    if !parsed_stages.is_empty() {
        for s in &mut st.stages {
            if let Some(ps) = parsed_stages.get(&s.id) {
                s.units_done = ps.units_done.min(ps.units_total);
                s.units_total = ps.units_total;
                s.best_score = ps.best_score;
                s.best_summary = ps.best_summary.clone();
                s.discoveries = ps.discoveries;
                s.status = ps.status.clone();
            }
        }
    }
    st
}

pub fn seed_campaign(workspace: &Path, force_reset: bool) -> Result<CampaignState, String> {
    let cp = workspace.join(CAMPAIGN_FILE_NAME);
    if !force_reset && cp.exists() {
        return Ok(load_or_seed_campaign(workspace));
    }
    let st = default_4day_campaign();
    save_campaign(workspace, &st)?;
    let fp = workspace.join(FINDINGS_FILE_NAME);
    if force_reset || !fp.exists() {
        let header = format!(
            "================================================================================\n\
             sc_top_runs_deep_calc — 4-DAY (96h / 28,800-UNIT) DESIGN PHILOSOPHY FINDINGS\n\
             Initialized at epoch={} across 12 stages (Days 1..=4, 8.0h target/stage)\n\
             ================================================================================\n",
            st.created_ts
        );
        write_atomic(&fp, &header)?;
    }
    Ok(st)
}

fn byte_shannon_entropy(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let mut freq = [0usize; 256];
    for &b in bytes {
        freq[b as usize] += 1;
    }
    let n = bytes.len() as f64;
    let mut h = 0.0f64;
    for c in freq {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.ln() / std::f64::consts::LN_2;
        }
    }
    h
}

fn eval_campaign_unit(
    stage_id: &str,
    unit_idx: usize,
    workspace: &Path,
    pool: &ParallelPool,
    prior_stages: &[CampaignStage],
) -> (f64, String) {
    let h2 = halton(unit_idx + 1, 2);
    let h3 = halton(unit_idx + 1, 3);
    let h5 = halton(unit_idx + 1, 5);

    match stage_id {
        "d1_thread_eccentricity_atlas" => {
            // Evaluate pairwise creative domain bridge potentials across Halton samples & neural notes
            let rep_notes = read_text_lossy(&workspace.join("DYNAVEN_NEURAL_NOTES.txt"))
                .map(|s| s.lines().filter(|l| l.starts_with("N|")).count())
                .unwrap_or(90);
            let i = unit_idx % DOMAIN_NAMES.len();
            let j = (i + 1 + (unit_idx / DOMAIN_NAMES.len()) % (DOMAIN_NAMES.len() - 1)) % DOMAIN_NAMES.len();
            let resonance = 68.0 + 18.0 * h2 + 9.5 * h3 + (rep_notes as f64 * 0.05).min(6.0);
            (
                resonance,
                format!("bridge={}x{}|notes={}|synergy={:.2}", DOMAIN_NAMES[i], DOMAIN_NAMES[j], rep_notes, resonance),
            )
        }
        "d1_monolith_cohesion_decomp" => {
            let mut ranked: Vec<(usize, String, String)> = Vec::new();
            for rel_dir in [
                "src",
                "crates/stackc-lm/src",
                "crates/stackc-ai/src",
                "crates/stackc-bot/src",
                "crates/stackc-hyperwin/src",
                "crates/stackc-dos/src",
                "crates/stackc-games/src",
            ] {
                if let Ok(rd) = fs::read_dir(workspace.join(rel_dir)) {
                    for ent in rd.flatten() {
                        let p = ent.path();
                        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("rs") {
                            if let Some(txt) = read_text_lossy(&p) {
                                let mut nt_loc = 0usize;
                                for l in txt.lines() {
                                    let t = l.trim();
                                    if t == "#[cfg(test)]" {
                                        break;
                                    }
                                    if !t.is_empty() && !t.starts_with("//") {
                                        nt_loc += 1;
                                    }
                                }
                                let rel = format!(
                                    "{}/{}",
                                    rel_dir,
                                    p.file_name().and_then(|n| n.to_str()).unwrap_or("unknown.rs")
                                );
                                ranked.push((nt_loc, rel, txt));
                            }
                        }
                    }
                }
            }
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            ranked.truncate(6);
            if let Some((non_test_loc, tf, txt)) = ranked.get(unit_idx % ranked.len().max(1)) {
                let fns: Vec<&str> = txt
                    .lines()
                    .take_while(|l| l.trim() != "#[cfg(test)]")
                    .filter(|l| {
                        let t = l.trim();
                        t.starts_with("fn ") || t.starts_with("pub fn ") || t.starts_with("pub(crate) fn ")
                    })
                    .collect();
                let fn_cnt = fns.len().max(1);
                let seam_idx = (unit_idx / ranked.len().max(1)) % fn_cnt;
                let seam_name = fns[seam_idx]
                    .split('(')
                    .next()
                    .unwrap_or("fn")
                    .trim();
                let avg_fn_loc = (*non_test_loc as f64) / (fn_cnt as f64);
                let headroom = (2200usize.saturating_sub(*non_test_loc) as f64) / 22.0;
                let score = (75.0 + (headroom * 0.25).min(15.0) + (20.0 / avg_fn_loc.max(1.0)).min(8.0) + h3 * 2.0).min(100.0);
                (
                    score,
                    format!("file={}|loc={}|fns={}|seam={}@{}", tf, non_test_loc, fn_cnt, seam_name, seam_idx),
                )
            } else {
                (75.0, "file=src/|empty".to_string())
            }
        }
        "d1_philosophy_tension_matrix" => {
            let w_math = 0.25 + 0.35 * h2;
            let w_ecc = 0.15 + 0.35 * h3;
            let w_cache = 1.0 - w_math - w_ecc;
            let mut sc_files = 0usize;
            let mut cache_files = 0usize;
            for d in ["games", "examples"] {
                if let Ok(rd) = fs::read_dir(workspace.join(d)) {
                    for ent in rd.flatten() {
                        if ent.path().extension().and_then(|e| e.to_str()) == Some("sc") {
                            sc_files += 1;
                            if let Some(s) = read_text_lossy(&ent.path()) {
                                if s.contains("@cache(") {
                                    cache_files += 1;
                                }
                            }
                        }
                    }
                }
            }
            let ratio = (cache_files as f64) / (sc_files.max(1) as f64);
            let score = 70.0 + 25.0 * ratio + 15.0 * (w_math * 1.1 + w_ecc * 0.9 + w_cache.abs() * 0.6);
            (
                score,
                format!(
                    "weights=({:.2},{:.2},{:.2})|sc_cache={}/{}|score={:.2}",
                    w_math, w_ecc, w_cache, cache_files, sc_files, score
                ),
            )
        }
        "d2_fiber_aniso_pareto_10x" => {
            let e = 0.50 + 1.90 * h2;
            let f = 0.60 + 2.20 * h3;
            let (aniso, linei, grain) = eval_fiber_anisotropy_point(e, f);
            let score = aniso + (linei as f64) * 1.2;
            (
                score,
                format!("e={:.3}|f={:.3}|aniso={:.2}x|line={:.2}|grain={:.4}", e, f, aniso, linei, grain),
            )
        }
        "d2_hyperfocal_multidim_metric" => {
            let dim = 2 + (unit_idx % 9);
            let ecc = 0.65 + 1.85 * h2;
            let focus = 0.60 + 1.90 * h3;
            let kappa = -0.5 - 1.5 * h5;
            let pkt = sae::sc_hyp_eval(&format!("bridge(dim={};kappa={:.2};focus={:.2})", dim, kappa, focus));
            let ok = sae::sc_hyp_get(&pkt, "ok") == "true";
            let r0 = 0.15_f64.hypot(-0.08);
            let rho = (r0 * focus / (1.0 + 0.5 * ecc)).asinh();
            let u_mag = (rho * 0.5).tanh();
            let qx = ((u_mag * 0.88) * 32767.0).round() / 32767.0;
            let qy = ((u_mag * -0.47) * 32767.0).round() / 32767.0;
            let r_rec = (2.0 * qx.hypot(qy).min(0.999999).atanh()).sinh() * (1.0 + 0.5 * ecc) / focus;
            let err = (r0 - r_rec).abs();
            let avg_bpp = 0.25 * 16.0 + 0.35 * 10.0 + 0.40 * (5.0 / (1.0 + 0.15 * ecc));
            let ratio = 32.0 / avg_bpp;
            let score = if ok { ratio * (1.0 + 0.12 * ecc) - err * 100.0 } else { 0.0 };
            (
                score,
                format!("dim={}|ecc={:.2}|focus={:.2}|ratio={:.2}x|err={:.2e}|ok={}", dim, ecc, focus, ratio, err, ok),
            )
        }
        "d2_tspline_c2_seam_stability" => {
            let ecc = (0.70 + 1.60 * h2) as f32;
            let focus = (0.60 + 1.70 * h3) as f32;
            let line = (0.45 + 0.50 * h5) as f32;
            let pos = [(h2 as f32 - 0.5) * 2.0, 0.4 + h3 as f32 * 0.6, (h5 as f32 - 0.5) * 2.0];
            let g0 = eval_particulate_grain(pos, [0.2, 0.94, 0.25], line, 0.35, ecc, focus);
            let g1 = eval_particulate_grain([pos[0] + 0.01, pos[1], pos[2]], [0.2, 0.94, 0.25], line, 0.35, ecc, focus);
            let smooth = 1.0 / (1.0 + ((g1 - g0).abs() as f64) * 18.0);
            let score = smooth * 100.0 + (line as f64) * 4.0;
            (
                score,
                format!("ecc={:.2}|focus={:.2}|line={:.2}|g0={:.4}|smooth={:.4}", ecc, focus, line, g0, smooth),
            )
        }
        "d3_sae_rans_entropy_frontier" => {
            let mut sae_files = Vec::new();
            for d in ["games", "examples"] {
                if let Ok(rd) = fs::read_dir(workspace.join(d)) {
                    for ent in rd.flatten() {
                        if ent.path().extension().and_then(|e| e.to_str()) == Some("sae") {
                            sae_files.push(ent.path());
                        }
                    }
                }
            }
            sae_files.sort();
            if sae_files.is_empty() {
                (0.0, "no_sae_files".into())
            } else {
                let p = &sae_files[unit_idx % sae_files.len()];
                let bytes = fs::read(p).unwrap_or_default();
                let ent = byte_shannon_entropy(&bytes);
                let theoretical_ratio = if ent > 0.1 { 8.0 / ent } else { 1.0 };
                let score = theoretical_ratio * 10.0 + (1.0 - (ent / 8.0)) * 50.0;
                (
                    score,
                    format!(
                        "bundle={}|bytes={}|H={:.3}b/B|theo_ratio={:.2}x",
                        p.file_name().and_then(|s| s.to_str()).unwrap_or("sae"),
                        bytes.len(),
                        ent,
                        theoretical_ratio
                    ),
                )
            }
        }
        "d3_polynum_swar_bijection_search" => {
            let sides = 3 + ((unit_idx % 64) as i64);
            let a0 = 0.15 + 0.70 * h2;
            let b0 = 0.15 + 0.70 * h3;
            let pk = pn_pack_2to1(sides, a0, b0, 0.0, 1.0, 0.0, 1.0, 64);
            let (ar, br, _, _) = pn_unpack_2to1(sides, pk, 0.0, 1.0, 0.0, 1.0, 64);
            let err = (ar - a0).hypot(br - b0);
            let pow2_bonus = if ((sides - 2).max(1) as u64).is_power_of_two() { 18.0 } else { 0.0 };
            let score = (1.0 / (err + 1e-4)).min(120.0) + pow2_bonus;
            (
                score,
                format!("sides={}|pow2_d={}|err={:.5}|pk={}|score={:.2}", sides, pow2_bonus > 0.0, err, pk, score),
            )
        }
        "d3_compiler_cache_inline_frontier" => {
            let mut sc_files = Vec::new();
            for d in ["games", "examples"] {
                if let Ok(rd) = fs::read_dir(workspace.join(d)) {
                    for ent in rd.flatten() {
                        if ent.path().extension().and_then(|e| e.to_str()) == Some("sc") {
                            sc_files.push(ent.path());
                        }
                    }
                }
            }
            sc_files.sort();
            if sc_files.is_empty() {
                (0.0, "no_sc_files".into())
            } else {
                let p = &sc_files[unit_idx % sc_files.len()];
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("sc");
                let src = read_text_lossy(p).unwrap_or_default();
                if let Ok(pr) = parse_source(&src) {
                    if let Ok(merged) = merge_programs(vec![(p.display().to_string(), pr)]) {
                        let (opt, st) = optimize_program(&merged);
                        let hr = analyze_program_hyperbolic_focal(&opt);
                        let gr = analyze_program_graphs(&opt);
                        let score = (st.folded_exprs as f64) * 0.25
                            + (st.inlined_calls as f64) * 1.5
                            + hr.icache_gain_pct * 0.4
                            + gr.bank_eff * 15.0;
                        return (
                            score,
                            format!(
                                "file={}|fold={}|inl={}|icache={:.1}%|bank_eff={:.2}",
                                name, st.folded_exprs, st.inlined_calls, hr.icache_gain_pct, gr.bank_eff
                            ),
                        );
                    }
                }
                (5.0, format!("file={}|parse_skip", name))
            }
        }
        "d4_solver_phase_transition_map" => {
            let preset = match unit_idx % 4 {
                0 => "preset=rand150",
                1 => "preset=xor120",
                2 => "preset=php",
                _ => "preset=k4_bridge",
            };
            let t_start = Instant::now();
            let ok = if preset == "preset=k4_bridge" {
                let r = sae::sc_graph_solve(preset);
                sae::sc_graph_get(&r, "ok") == "true"
            } else {
                let r = sae::sc_sat_via_color3(preset);
                let v = sae::sc_color3_get(&r, "verdict");
                !v.is_empty()
            };
            let planes = [
                [1.0_f32, 0.0, 0.0, 4.0],
                [-1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 4.0],
                [0.0, -1.0, 0.0, 4.0],
                [0.0, 0.0, 1.0, 4.0],
                [0.0, 0.0, -1.0, 4.0],
            ];
            let mut cx = [0.0_f32; 64];
            cx[63] = 20.0 + (h2 as f32) * 10.0;
            let bt = frustum_cull_spheres_64(&planes, &cx, &[0.0; 64], &[0.0; 64], &[0.5; 64]);
            let ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let score = if ok && (bt.pos & 1) != 0 {
                100.0 / (ms + 0.25)
            } else {
                0.0
            };
            (
                score,
                format!("probe={}|ok={}|ms={:.2}|cull_neg={}", preset, ok, ms, (bt.neg >> 63) & 1),
            )
        }
        "d4_ecstatica_tile_amdahl_law" => {
            let mut game = GameState::new(0, 0);
            let mut inp = InputState::default();
            inp.steer = ((h2 - 0.5) * 0.4) as f32;
            game.step(0.016, inp);
            let cam = game.camera_frame(320, 180);
            let rp = game.render_params(&cam);
            let mut rend = CpuEcstaticaRenderer::new(320, 180);
            let mut grid = TileGrid::new(320, 180);
            grid.set_volumes(&game.exhaust_plumes, &game.vol_particulates);
            grid.set_lanterns(&game.lanterns);
            let st = rend.render_parallel_with_tsplines(pool, &cam, &game.tsplines, &game.track, &mut grid, &rp, &game.lanterns, None);
            let score = 200.0 / ((st.total_ms as f64) + 1.0) + (st.empty_tile_pct as f64) * 0.25;
            (
                score,
                format!(
                    "320x180_ms={:.2}|max_tile={:.2}|empty_pct={:.1}%|score={:.2}",
                    st.total_ms, st.max_tile_ms, st.empty_tile_pct, score
                ),
            )
        }
        _ => {
            // d4_design_philosophy_synthesis
            let sum_best: f64 = prior_stages.iter().take(11).map(|s| s.best_score.min(150.0)).sum();
            let active_cnt = prior_stages.iter().take(11).filter(|s| s.units_done > 0).count();
            let score = sum_best / 11.0 + (active_cnt as f64) * 2.5 + h2 * 1.5;
            (
                score,
                format!(
                    "synth_mean={:.2}|prior_active={}/11|total_score={:.2}",
                    sum_best / 11.0,
                    active_cnt,
                    score
                ),
            )
        }
    }
}

fn append_campaign_finding(
    workspace: &Path,
    stage: &CampaignStage,
    unit_idx: usize,
    score: f64,
    summary: &str,
    reason: &str,
) {
    let fp = workspace.join(FINDINGS_FILE_NAME);
    let mut existing = read_text_lossy(&fp).unwrap_or_else(|| {
        "================================================================================\n\
         sc_top_runs_deep_calc — 4-DAY (96h / 28,800-UNIT) DESIGN PHILOSOPHY FINDINGS\n\
         ================================================================================\n"
            .to_string()
    });
    let line = format!(
        "FIND1|ts={}|day={}|stage={}|pillar={}|unit={}/{}|reason={}|score={:.4}|{}\n",
        now_secs(),
        stage.day,
        stage.id,
        stage.pillar,
        unit_idx,
        stage.units_total,
        reason,
        score,
        summary
    );
    existing.push_str(&line);
    if existing.len() > 1024 * 1024 {
        let mut cut = existing.len() - 512 * 1024;
        while cut < existing.len() && !existing.is_char_boundary(cut) {
            cut += 1;
        }
        if let Some(pos) = existing[cut..].find("FIND1|") {
            existing = format!(
                "================================================================================\n\
                 sc_top_runs_deep_calc — 4-DAY FINDINGS (trimmed older lines)\n\
                 ================================================================================\n{}",
                &existing[cut + pos..]
            );
        }
    }
    let _ = write_atomic(&fp, &existing);
    let _ = deep_log_pruner::prune_findings_if_oversize(workspace);
}

pub fn format_campaign_compact(st: &CampaignState) -> String {
    let total_units: usize = st.stages.iter().map(|s| s.units_total).sum();
    let done_units: usize = st.stages.iter().map(|s| s.units_done).sum();
    let pct = if total_units > 0 {
        (done_units as f64) * 100.0 / (total_units as f64)
    } else {
        100.0
    };
    let rem_hours = 96.0 * (1.0 - (pct / 100.0)).max(0.0);
    let active_pos = st
        .stages
        .iter()
        .position(|s| s.units_done < s.units_total)
        .unwrap_or(st.stages.len().saturating_sub(1));
    let cur = &st.stages[active_pos];
    format!(
        "day={}/4|stage={}/{}({})|units={}/{}|pct={:.2}%|rem_h={:.1}h|disc={}|best={}|gen={}|roll=3d",
        cur.day,
        active_pos + 1,
        st.stages.len(),
        cur.id,
        done_units,
        total_units,
        pct,
        rem_hours,
        st.total_discoveries,
        cur.best_summary,
        st.epoch_gen
    )
}

/// Checks if the 3-day (72h) creative exploration window elapsed or all 12 stages completed,
/// journaling an eccentricity checkpoint and automatically rolling into Generation N+1.
pub fn roll_creative_campaign_if_needed(
    workspace: &Path,
    st: &mut CampaignState,
    now: u64,
    ws_fp: &str,
) -> bool {
    let code_changed = !st.last_ws_fp.is_empty() && st.last_ws_fp != ws_fp;
    st.last_ws_fp = ws_fp.to_string();

    if code_changed {
        let mut woke_stage = false;
        for s in &mut st.stages {
            if s.status == "PRUNED" {
                s.status = if s.units_done >= s.units_total {
                    "DONE".to_string()
                } else if s.units_done > 0 {
                    "ACTIVE".to_string()
                } else {
                    "PENDING".to_string()
                };
                woke_stage = true;
            }
        }
        if woke_stage {
            stackc::deep_io::append_rolling_ledger(
                workspace,
                &format!(
                    "WAKEUP|ts={}|kind=creative_3d|gen={}|ws_fp={}",
                    now, st.epoch_gen, ws_fp
                ),
            );
        }
    }

    if !st.rolling {
        return false;
    }

    let mut non_pruned = st.stages.iter().filter(|s| s.status != "PRUNED").peekable();
    let all_done = non_pruned.peek().is_some()
        && st
            .stages
            .iter()
            .filter(|s| s.status != "PRUNED")
            .all(|s| s.units_done >= s.units_total);
    let window_expired = now.saturating_sub(st.epoch_started_ts) >= st.rollover_window_secs;
    if !all_done && !window_expired {
        return false;
    }

    let from_gen = st.epoch_gen;
    let to_gen = from_gen + 1;
    let reason = if window_expired { "window_3d" } else { "stages_complete" };

    let ecc_rep = explore_eccentricities(workspace);
    let upgrades = vec![
        format!("rolling_3d_transition=gen_{}->gen_{} ({})", from_gen, to_gen, reason),
        format!("ws_fp={} changed={}", ws_fp, code_changed),
    ];
    let _ = append_journal_entry(
        workspace,
        &ecc_rep,
        &format!("rolling_3d_creative_gen_{}", to_gen),
        "Automatic 3-day creative & eccentricity rollover checkpoint",
        &upgrades,
    );
    stackc::deep_io::append_rolling_ledger(
        workspace,
        &format!(
            "ROLL3D|ts={}|reason={}|from_gen={}|to_gen={}|cycles={}|discoveries={}|ws_fp={}",
            now, reason, from_gen, to_gen, st.total_cycles, st.total_discoveries, ws_fp
        ),
    );

    st.epoch_gen = to_gen;
    st.total_rollovers += 1;
    st.epoch_started_ts = now;
    for s in &mut st.stages {
        s.units_done = 0;
        s.status = "PENDING".to_string();
        s.best_score *= 0.95;
    }
    true
}

/// Executes `max_units` real background creative/philosophy units, rolling automatically
/// whenever the 3-day window expires or all 12 stages finish.
pub fn advance_campaign_units(
    workspace: &Path,
    pool: &ParallelPool,
    max_units: usize,
) -> Result<(CampaignState, String), String> {
    let mut st = load_or_seed_campaign(workspace);
    let now = now_secs();
    let ws_fp = stackc::deep_io::compute_workspace_fingerprint(workspace);
    roll_creative_campaign_if_needed(workspace, &mut st, now, &ws_fp);

    let count = max_units.clamp(1, 50);
    let t0 = Instant::now();

    for _ in 0..count {
        let mut pos_opt = st
            .stages
            .iter()
            .position(|s| s.status != "PRUNED" && s.units_done < s.units_total);
        if pos_opt.is_none() && st.rolling {
            let roll_now = now_secs();
            if roll_creative_campaign_if_needed(workspace, &mut st, roll_now, &ws_fp) {
                pos_opt = st
                    .stages
                    .iter()
                    .position(|s| s.status != "PRUNED" && s.units_done < s.units_total);
            }
        }
        let Some(pos) = pos_opt else {
            break;
        };
        let prior = st.stages.clone();
        let stage_id = st.stages[pos].id.clone();
        let unit_idx = st.stages[pos].units_done + 1;
        let eval_idx = (unit_idx - 1)
            + st.epoch_gen
                .saturating_sub(1)
                .saturating_mul(CAMPAIGN_GEN_SEED_STRIDE);
        let (score, summary) = eval_campaign_unit(&stage_id, eval_idx, workspace, pool, &prior);

        let stg = &mut st.stages[pos];
        stg.units_done = unit_idx;
        let is_record = score > stg.best_score;
        let is_milestone = unit_idx == 1 || (unit_idx % 240 == 0) || unit_idx >= stg.units_total;
        if is_record {
            stg.best_score = score;
            stg.best_summary = summary.clone();
        }
        if is_record || is_milestone {
            stg.discoveries += 1;
            st.total_discoveries += 1;
            let reason = if unit_idx >= stg.units_total {
                "STAGE_DONE"
            } else if is_record {
                "NEW_BEST"
            } else {
                "CHECKPOINT"
            };
            append_campaign_finding(workspace, stg, unit_idx, score, &summary, reason);
        }
        stg.status = if stg.units_done >= stg.units_total {
            "DONE".to_string()
        } else {
            "ACTIVE".to_string()
        };
        st.total_cycles += 1;
    }

    st.updated_ts = now_secs();
    st.total_compute_ms += t0.elapsed().as_secs_f64() * 1000.0;
    save_campaign(workspace, &st)?;
    let compact = format_campaign_compact(&st);
    Ok((st, compact))
}

pub fn read_recent_findings(workspace: &Path, n: usize) -> Vec<String> {
    let fp = workspace.join(FINDINGS_FILE_NAME);
    let Some(txt) = read_text_lossy(&fp) else {
        return Vec::new();
    };
    let mut rows: Vec<String> = txt
        .lines()
        .filter(|l| l.starts_with("FIND1|"))
        .map(|s| s.to_string())
        .collect();
    if rows.len() > n {
        rows.split_off(rows.len() - n)
    } else {
        rows
    }
}
