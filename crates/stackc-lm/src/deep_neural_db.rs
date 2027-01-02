//! 8 GiB Evolved Neuralized SSD Knowledge & Web-Complement DB (`target/deep_neural_db/`).
//!
//! Stores compressed (`PTZ-LZ2`) knowledge packs alongside a compact binary `NDBX0001`
//! index containing `BalTrit64` signatures, quantized `S^3` 64-D `i8` conformal glome
//! embeddings, coder utility/novelty/focus scores, an mtime-keyed hot SoA + LRU body cache,
//! web-search acceleration (`ndb_complement_web_search`), reasoning bundle collection
//! (`ndb_collect_reasoning_bundle`), and atomic `.bak` crash recovery.
//!
//! Acyclic (`fan_out = 7`, `cycles = 0`, zero `.unwrap()` in non-test code).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};

use stackc::altbt_swar::BalTrit64;
use crate::deep_aisat_encoder::{
    aisat_encode_knowledge_packet, aisat_train_from_neural_packets, AISAT_STATE_DIM,
};
use stackc::deep_entropy_stream::DeepEntropyStream;
use stackc::deep_io::{
    backup_sibling_path, now_secs, read_text_lossy, sanitize_field, splitmix64,
    write_durable_with_backup,
};
use crate::deep_mem_lsh::{BalTritLshIndex, FastBloomFilter};
use crate::deep_net::{unified_fetch_coding_knowledge, unified_fetch_oeis_snippet};
use stackc::hyperfocal::hf_asinh_fast_f32;
use stackc::ptz_codecs::{
    ptz_crans_decode, ptz_crans_encode, ptz_lz2_decode, ptz_lz2_encode, ptz_o1rans_decode,
    ptz_o1rans_encode,
};
use stackc::sae::sc_sha256_str;

pub const NEURAL_DB_REL: &str = "target/deep_neural_db";
pub const NEURAL_DB_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8.0 GiB strict SSD cap
pub const NEURAL_DB_HIGH_WATER: u64 = (NEURAL_DB_MAX_BYTES * 92) / 100;
pub const NEURAL_DB_TARGET_WATER: u64 = (NEURAL_DB_MAX_BYTES * 86) / 100;
pub const NEURAL_DB_PACK_MAX_BYTES: u64 = 16 * 1024 * 1024; // 16 MiB pack roll threshold
const NDB_BODY_CACHE_CAP: usize = 128;

static NDB_DELTA_QUERIES: AtomicU64 = AtomicU64::new(0);
static NDB_DELTA_INDEX_HITS: AtomicU64 = AtomicU64::new(0);
static NDB_DELTA_BODY_HITS: AtomicU64 = AtomicU64::new(0);
static NDB_DELTA_WEB_SAVED: AtomicU64 = AtomicU64::new(0);
static NDB_DELTA_WEB_ENRICHED: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct NdbTelemetry {
    queries: u64,
    index_hits: u64,
    body_hits: u64,
    web_saved: u64,
    web_enriched: u64,
}

struct NdbSoaSnapshot {
    sigs: Vec<BalTrit64>,
    glomes: Vec<[i8; AISAT_STATE_DIM]>,
    entries: Vec<NeuralDbEntry>,
    lsh: BalTritLshIndex,
    id_bloom: FastBloomFilter,
}

#[derive(Default)]
struct NdbHotCache {
    index_key: String,
    modified_ns: u128,
    file_len: u64,
    snap: Option<Arc<NdbSoaSnapshot>>,
    bodies: Vec<(u64, String)>,
}

static NDB_HOT_CACHE: OnceLock<Mutex<NdbHotCache>> = OnceLock::new();

pub fn ndb_invalidate_cache() {
    let mu = NDB_HOT_CACHE.get_or_init(|| Mutex::new(NdbHotCache::default()));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    g.modified_ns = 0;
    g.file_len = 0;
    g.snap = None;
    g.bodies.clear();
}

fn ndb_stats_path(ws: &Path) -> PathBuf {
    ndb_dir(ws).join("ndb_stats.txt")
}

fn ndb_load_telemetry(ws: &Path) -> NdbTelemetry {
    let mut t = NdbTelemetry::default();
    let Some(raw) = read_text_lossy(&ndb_stats_path(ws)) else {
        return t;
    };
    for line in raw.lines() {
        if let Some(rest) = line.trim().strip_prefix("NDBSTATS1|") {
            for kv in rest.split('|') {
                let Some((k, v)) = kv.split_once('=') else { continue; };
                match k {
                    "queries" => t.queries = v.parse().unwrap_or(0),
                    "index_hits" => t.index_hits = v.parse().unwrap_or(0),
                    "body_hits" => t.body_hits = v.parse().unwrap_or(0),
                    "web_saved" => t.web_saved = v.parse().unwrap_or(0),
                    "web_enriched" => t.web_enriched = v.parse().unwrap_or(0),
                    _ => {}
                }
            }
            break;
        }
    }
    t
}

fn ndb_flush_telemetry(ws: &Path) {
    let dq = NDB_DELTA_QUERIES.swap(0, Ordering::Relaxed);
    let di = NDB_DELTA_INDEX_HITS.swap(0, Ordering::Relaxed);
    let db = NDB_DELTA_BODY_HITS.swap(0, Ordering::Relaxed);
    let dw = NDB_DELTA_WEB_SAVED.swap(0, Ordering::Relaxed);
    let de = NDB_DELTA_WEB_ENRICHED.swap(0, Ordering::Relaxed);
    if dq == 0 && di == 0 && db == 0 && dw == 0 && de == 0 {
        return;
    }
    let mut t = ndb_load_telemetry(ws);
    t.queries = t.queries.saturating_add(dq);
    t.index_hits = t.index_hits.saturating_add(di);
    t.body_hits = t.body_hits.saturating_add(db);
    t.web_saved = t.web_saved.saturating_add(dw);
    t.web_enriched = t.web_enriched.saturating_add(de);
    let content = format!(
        "NDBSTATS1|queries={}|index_hits={}|body_hits={}|web_saved={}|web_enriched={}\n",
        t.queries, t.index_hits, t.body_hits, t.web_saved, t.web_enriched
    );
    if let Err(e) = fs::create_dir_all(ndb_dir(ws)) {
        eprintln!("ndb_stats_mkdir: {}", e);
        return;
    }
    if let Err(e) = fs::write(ndb_stats_path(ws), content.as_bytes()) {
        eprintln!("ndb_stats_write: {}", e);
    }
}

fn ndb_compress_best(raw: &[u8]) -> (u8, Vec<u8>) {
    let mut best_codec = 0u8;
    let mut best_bytes: Vec<u8> = raw.to_vec();
    let thresh = raw.len().saturating_sub(1);

    let lz2 = ptz_lz2_encode(raw, 2);
    if lz2.len() < thresh && lz2.len() < best_bytes.len() {
        best_codec = 1;
        best_bytes = lz2;
    }
    if let Some(o1r) = ptz_o1rans_encode(raw) {
        if o1r.len() < thresh && o1r.len() < best_bytes.len() {
            best_codec = 2;
            best_bytes = o1r;
        }
    }
    let cr = ptz_crans_encode(raw);
    if cr.len() < thresh && cr.len() < best_bytes.len() {
        best_codec = 3;
        best_bytes = cr;
    }
    (best_codec, best_bytes)
}

fn ndb_decompress_payload(codec: u8, buf: &[u8], raw_len: usize) -> Option<Vec<u8>> {
    let max_out = raw_len.saturating_add(64);
    match codec {
        1 => ptz_lz2_decode(buf, max_out).ok(),
        2 => ptz_o1rans_decode(buf, max_out).ok(),
        3 => ptz_crans_decode(buf, max_out).ok(),
        _ => Some(buf.to_vec()),
    }
}

const NEURAL_DB_MAGIC: &[u8; 8] = b"NDBX0001";
const NDB_PACK_REC_MAGIC: u32 = 0x4E44_4250; // "NDBP"
const NDB_HEADER_LEN: usize = 48;
const NDB_ENTRY_LEN: usize = 144;
const NDB_FLAG_ANCHOR: u8 = 1;
const NDB_FLAG_VERIFIED: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NeuralDbCategory {
    CodebaseResearch = 0,
    UltraCoderAgent = 1,
    WebHtmlAppCraft = 2,
    GeneralChatReasoning = 3,
    NeuralThoughtTrace = 4,
    EncoderSatProof = 5,
}

impl NeuralDbCategory {
    pub fn ndb_category_from_u8(v: u8) -> Self {
        match v {
            0 => Self::CodebaseResearch,
            1 => Self::UltraCoderAgent,
            2 => Self::WebHtmlAppCraft,
            3 => Self::GeneralChatReasoning,
            4 => Self::NeuralThoughtTrace,
            _ => Self::EncoderSatProof,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CodebaseResearch => "codebase_research",
            Self::UltraCoderAgent => "ultra_coder",
            Self::WebHtmlAppCraft => "web_html_craft",
            Self::GeneralChatReasoning => "chat_reasoning",
            Self::NeuralThoughtTrace => "neural_thought",
            Self::EncoderSatProof => "encoder_sat_proof",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NeuralDbSource {
    WebWiki = 0,
    WebArxiv = 1,
    WebCrossref = 2,
    WebOeis = 3,
    CodebaseLocal = 4,
    RwkvThought = 5,
    Lm4Distill = 6,
    AiSatEncoder = 7,
    ChatDistill = 8,
    HtmlForge = 9,
}

#[derive(Clone, Debug)]
pub struct NeuralDbEntry {
    pub id: u64,
    pub category: u8,
    pub source: u8,
    pub flags: u8,
    pub pack_id: u16,
    pub pack_offset: u32,
    pub comp_bytes: u32,
    pub raw_bytes: u32,
    pub codec: u8,
    pub simhash: u64,
    pub trit_sig: BalTrit64,
    pub glome_q8: [i8; AISAT_STATE_DIM],
    pub utility_q16: u16,
    pub novelty_q16: u16,
    pub coder_focus_q16: u16,
    pub uses: u32,
    pub created_ts: u64,
    pub title_hash: u64,
}

#[derive(Clone, Debug, Default)]
pub struct NeuralDbState {
    pub version: u32,
    pub evolve_cycles: u64,
    pub evictions_total: u64,
    pub web_bytes_fetched: u64,
    pub active_pack_id: u16,
    pub updated_ts: u64,
    pub used_backup: bool,
    pub entries: Vec<NeuralDbEntry>,
}

#[derive(Clone, Debug)]
pub struct NeuralDbHit {
    pub id: u64,
    pub category: NeuralDbCategory,
    pub source: u8,
    pub score: f32,
    pub verified: bool,
    pub anchor: bool,
    pub title: String,
    pub snippet: String,
    pub glome_q8: [i8; AISAT_STATE_DIM],
}

#[derive(Clone, Debug, Default)]
pub struct NeuralDbSummary {
    pub exists: bool,
    pub entries: usize,
    pub web_entries: usize,
    pub coder_entries: usize,
    pub thought_entries: usize,
    pub disk_bytes: u64,
    pub raw_bytes: u64,
    pub comp_ratio: f64,
    pub evolve_cycles: u64,
    pub evictions_total: u64,
    pub web_bytes_fetched: u64,
    pub packs: usize,
    pub web_saved: u64,
    pub index_hits: u64,
    pub compact_line: String,
}

#[derive(Clone, Debug)]
pub struct NdbWebItem {
    pub source: String,
    pub title: String,
    pub url: String,
    pub summary: String,
    pub from_db: bool,
    pub score: f32,
}

#[derive(Clone, Debug, Default)]
pub struct NdbWebComplementResult {
    pub items: Vec<NdbWebItem>,
    pub local_hits: usize,
    pub live_web_hits: usize,
    pub ingested_new: usize,
    pub skipped_live_web: bool,
    pub latency_ms: f64,
}

#[derive(Clone, Debug)]
pub struct NdbReasoningBundle {
    pub items: Vec<NdbWebItem>,
    pub consensus_glome64: [f32; AISAT_STATE_DIM],
    pub prompt_block: String,
    pub local_hits: usize,
    pub live_web_hits: usize,
    pub skipped_live_web: bool,
    pub latency_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct NeuralDbEvolveReport {
    pub added_web: usize,
    pub added_local: usize,
    pub evicted: usize,
    pub encoder_trained: usize,
    pub encoder_loss: f32,
    pub web_bytes_cycle: u64,
    pub summary: NeuralDbSummary,
}

/// Curated 80-topic evolving curriculum spanning codebase research, ultra-coder engineering,
/// formal reasoning/verification, single-file HTML5 app craft, and general chat understanding.
const NDB_CURRICULUM_TOPICS: [(NeuralDbCategory, &str, &str); 80] = [
    // 0..16: Codebase Research
    (NeuralDbCategory::CodebaseResearch, "RWKV linear attention generalized delta rule", "Recurrent_neural_network"),
    (NeuralDbCategory::CodebaseResearch, "BitNet 1.58 ternary quantization LLM", "Quantization_(signal_processing)"),
    (NeuralDbCategory::CodebaseResearch, "3-sphere Hopf fibration stereographic conformal", "3-sphere"),
    (NeuralDbCategory::CodebaseResearch, "T-spline NURBS analytic ray surface", "T-spline"),
    (NeuralDbCategory::CodebaseResearch, "CDCL SAT solver conflict driven clause learning", "Conflict-driven_clause_learning"),
    (NeuralDbCategory::CodebaseResearch, "asymmetric numeral systems rANS entropy coding", "Asymmetric_numeral_systems"),
    (NeuralDbCategory::CodebaseResearch, "LZ77 sliding window lossless compression", "LZ77_and_LZ78"),
    (NeuralDbCategory::CodebaseResearch, "Burrows-Wheeler transform compression", "Burrows%E2%80%93Wheeler_transform"),
    (NeuralDbCategory::CodebaseResearch, "elastic weight consolidation Fisher information", "Elastic_weight_consolidation"),
    (NeuralDbCategory::CodebaseResearch, "e-graph equality saturation compiler optimization", "E-graph"),
    (NeuralDbCategory::CodebaseResearch, "MAP-Elites quality diversity evolutionary search", "Evolutionary_algorithm"),
    (NeuralDbCategory::CodebaseResearch, "SIMD AVX2 vectorized dot product", "Single_instruction,_multiple_data"),
    (NeuralDbCategory::CodebaseResearch, "CUDA kernel parallel reduction warp", "CUDA"),
    (NeuralDbCategory::CodebaseResearch, "MinHash SimHash locality sensitive hashing", "MinHash"),
    (NeuralDbCategory::CodebaseResearch, "reinforcement learning verifiable rewards", "Reinforcement_learning"),
    (NeuralDbCategory::CodebaseResearch, "knowledge distillation neural compression", "Knowledge_distillation"),
    // 16..36: Ultra Coder Agent Mastery
    (NeuralDbCategory::UltraCoderAgent, "Rust borrow checker ownership lifetimes", "Rust_(programming_language)"),
    (NeuralDbCategory::UltraCoderAgent, "Rust memory safety zero-cost abstractions", "Memory_safety"),
    (NeuralDbCategory::UltraCoderAgent, "static single assignment compiler intermediate representation", "Static_single-assignment_form"),
    (NeuralDbCategory::UltraCoderAgent, "LLVM optimizing compiler pipeline", "LLVM"),
    (NeuralDbCategory::UltraCoderAgent, "lock-free non-blocking atomic concurrency", "Non-blocking_algorithm"),
    (NeuralDbCategory::UltraCoderAgent, "compare-and-swap atomic memory ordering", "Compare-and-swap"),
    (NeuralDbCategory::UltraCoderAgent, "software transactional memory race freedom", "Race_condition"),
    (NeuralDbCategory::UltraCoderAgent, "Dijkstra shortest path priority queue graph", "Dijkstra%27s_algorithm"),
    (NeuralDbCategory::UltraCoderAgent, "A-star heuristic search algorithm", "A*_search_algorithm"),
    (NeuralDbCategory::UltraCoderAgent, "dynamic programming memoization optimal substructure", "Dynamic_programming"),
    (NeuralDbCategory::UltraCoderAgent, "B-tree balanced search index database", "B-tree"),
    (NeuralDbCategory::UltraCoderAgent, "trie radix prefix tree lookup", "Trie"),
    (NeuralDbCategory::UltraCoderAgent, "recursive descent Pratt parser AST", "Recursive_descent_parser"),
    (NeuralDbCategory::UltraCoderAgent, "property based testing QuickCheck invariants", "QuickCheck"),
    (NeuralDbCategory::UltraCoderAgent, "fuzzing coverage guided bug finding", "Fuzzing"),
    (NeuralDbCategory::UltraCoderAgent, "formal verification Hoare logic invariant", "Formal_verification"),
    (NeuralDbCategory::UltraCoderAgent, "hash table open addressing Robin Hood", "Open_addressing"),
    (NeuralDbCategory::UltraCoderAgent, "memory allocator arena slab pool", "Region-based_memory_management"),
    (NeuralDbCategory::UltraCoderAgent, "cache locality data oriented design", "Data-oriented_design"),
    (NeuralDbCategory::UltraCoderAgent, "type inference Hindley-Milner generics", "Hindley%E2%80%93Milner_type_system"),
    // 36..52: Web & Single-File HTML5 App Craft
    (NeuralDbCategory::WebHtmlAppCraft, "HTML5 Canvas 2D interactive rendering", "Canvas_element"),
    (NeuralDbCategory::WebHtmlAppCraft, "WebGL shader pipeline interactive 3D", "WebGL"),
    (NeuralDbCategory::WebHtmlAppCraft, "GLSL fragment shader signed distance field", "OpenGL_Shading_Language"),
    (NeuralDbCategory::WebHtmlAppCraft, "CSS Grid layout responsive web design", "CSS_grid_layout"),
    (NeuralDbCategory::WebHtmlAppCraft, "CSS Flexible Box layout alignment", "CSS_Flexible_Box_Layout"),
    (NeuralDbCategory::WebHtmlAppCraft, "Web Audio API real-time synthesis oscillator", "Web_Audio_API"),
    (NeuralDbCategory::WebHtmlAppCraft, "Scalable Vector Graphics SVG procedural art", "SVG"),
    (NeuralDbCategory::WebHtmlAppCraft, "JavaScript event loop async promises", "JavaScript"),
    (NeuralDbCategory::WebHtmlAppCraft, "Document Object Model DOM events accessibility", "Document_Object_Model"),
    (NeuralDbCategory::WebHtmlAppCraft, "finite state machine UI architecture", "Finite-state_machine"),
    (NeuralDbCategory::WebHtmlAppCraft, "game loop fixed timestep physics simulation", "Game_programming"),
    (NeuralDbCategory::WebHtmlAppCraft, "bezier spline curve interactive drawing", "B%C3%A9zier_curve"),
    (NeuralDbCategory::WebHtmlAppCraft, "Mandelbrot fractal zoom visualization", "Mandelbrot_set"),
    (NeuralDbCategory::WebHtmlAppCraft, "Web accessibility ARIA keyboard navigation", "WAI-ARIA"),
    (NeuralDbCategory::WebHtmlAppCraft, "color theory HSL contrast typography", "Color_theory"),
    (NeuralDbCategory::WebHtmlAppCraft, "particle system physics canvas animation", "Particle_system"),
    // 52..64: General Chat, Math, Science & Architecture Reasoning
    (NeuralDbCategory::GeneralChatReasoning, "mathematical logic propositional predicate proof", "Mathematical_logic"),
    (NeuralDbCategory::GeneralChatReasoning, "linear algebra eigenvalues singular value decomposition", "Singular_value_decomposition"),
    (NeuralDbCategory::GeneralChatReasoning, "Bayesian inference probability distributions", "Bayesian_inference"),
    (NeuralDbCategory::GeneralChatReasoning, "information theory Shannon entropy mutual information", "Information_theory"),
    (NeuralDbCategory::GeneralChatReasoning, "Fourier transform spectral signal analysis", "Fourier_transform"),
    (NeuralDbCategory::GeneralChatReasoning, "numerical integration Runge-Kutta ODE solver", "Runge%E2%80%93Kutta_methods"),
    (NeuralDbCategory::GeneralChatReasoning, "computational complexity P NP reduction", "Computational_complexity_theory"),
    (NeuralDbCategory::GeneralChatReasoning, "graph theory strongly connected components DAG", "Directed_acyclic_graph"),
    (NeuralDbCategory::GeneralChatReasoning, "software architecture modularity separation concerns", "Modular_programming"),
    (NeuralDbCategory::GeneralChatReasoning, "design patterns observer strategy command", "Software_design_pattern"),
    (NeuralDbCategory::GeneralChatReasoning, "human computer interaction usability heuristics", "Human%E2%80%93computer_interaction"),
    (NeuralDbCategory::GeneralChatReasoning, "technical writing clarity problem decomposition", "Systems_engineering"),
    // 64..80: Reasoning, Formal Proofs, WebGL/Audio Math & Algorithmic Verification
    (NeuralDbCategory::EncoderSatProof, "SMT satisfiability modulo theories solver", "Satisfiability_modulo_theories"),
    (NeuralDbCategory::EncoderSatProof, "Tseitin transformation CNF boolean circuit", "Tseitin_transformation"),
    (NeuralDbCategory::EncoderSatProof, "Hoare logic loop invariant correctness proof", "Hoare_logic"),
    (NeuralDbCategory::UltraCoderAgent, "A-star admissible heuristic graph search", "Heuristic_(computer_science)"),
    (NeuralDbCategory::UltraCoderAgent, "red-black tree self-balancing binary search", "Red%E2%80%93black_tree"),
    (NeuralDbCategory::UltraCoderAgent, "persistent immutable data structure path copying", "Persistent_data_structure"),
    (NeuralDbCategory::WebHtmlAppCraft, "raymarching signed distance function WebGL", "Ray_marching"),
    (NeuralDbCategory::WebHtmlAppCraft, "fast Fourier transform audio spectrum analyzer", "Fast_Fourier_transform"),
    (NeuralDbCategory::WebHtmlAppCraft, "NURBS curve surface curvature geometry", "Non-uniform_rational_B-spline"),
    (NeuralDbCategory::GeneralChatReasoning, "numerical analysis condition number stability", "Condition_number"),
    (NeuralDbCategory::GeneralChatReasoning, "chaos theory symplectic integrator physics", "Symplectic_integrator"),
    (NeuralDbCategory::EncoderSatProof, "type soundness progress preservation theorem", "Type_safety"),
    (NeuralDbCategory::EncoderSatProof, "property-based test shrinking counterexample", "Software_testing"),
    (NeuralDbCategory::CodebaseResearch, "dependency graph topological sort acyclic", "Topological_sorting"),
    (NeuralDbCategory::CodebaseResearch, "conflict-free replicated data type CRDT", "Conflict-free_replicated_data_type"),
    (NeuralDbCategory::UltraCoderAgent, "circular buffer lock-free ring queue", "Circular_buffer"),
];

pub fn ndb_dir(ws: &Path) -> PathBuf {
    ws.join(NEURAL_DB_REL)
}

fn ndb_packs_dir(ws: &Path) -> PathBuf {
    ndb_dir(ws).join("packs")
}

fn ndb_index_path(ws: &Path) -> PathBuf {
    ndb_dir(ws).join("ndb_index.bin")
}

fn ndb_pack_path(ws: &Path, pack_id: u16) -> PathBuf {
    ndb_packs_dir(ws).join(format!("ndb_pack_{:04}.bin", pack_id))
}

#[inline]
fn ndb_fnv64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3_u64);
    }
    h
}

fn ndb_simhash64(text: &str) -> u64 {
    let low = text.to_ascii_lowercase();
    let toks: Vec<&str> = low.split_whitespace().take(320).collect();
    if toks.is_empty() {
        return 0;
    }
    let mut acc = [0i32; 64];
    for (i, t0) in toks.iter().enumerate() {
        if t0.len() >= 3 {
            let h = ndb_fnv64(t0.as_bytes());
            for (bit, a) in acc.iter_mut().enumerate() {
                *a += if (h >> bit) & 1 == 1 { 1 } else { -1 };
            }
        }
        if i + 1 < toks.len() {
            let mut h = ndb_fnv64(t0.as_bytes());
            h ^= ndb_fnv64(toks[i + 1].as_bytes()).rotate_left(13);
            for (bit, a) in acc.iter_mut().enumerate() {
                *a += if (h >> bit) & 1 == 1 { 2 } else { -2 };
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
fn ndb_glome_cos_q8(a: &[i8; AISAT_STATE_DIM], b: &[i8; AISAT_STATE_DIM]) -> f32 {
    let mut dot = 0i32;
    let mut na = 0i32;
    let mut nb = 0i32;
    for i in 0..AISAT_STATE_DIM {
        let x = a[i] as i32;
        let y = b[i] as i32;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f32) / (((na as f32) * (nb as f32)).sqrt().max(1.0))
}

#[inline]
fn ndb_entry_fitness(e: &NeuralDbEntry) -> f32 {
    let cf = (e.coder_focus_q16 as f32) / 65535.0;
    let nov = (e.novelty_q16 as f32) / 65535.0;
    let util = (e.utility_q16 as f32) / 65535.0;
    let ver = if (e.flags & NDB_FLAG_VERIFIED) != 0 { 1.0 } else { 0.0 };
    let use_t = (1.0 + e.uses as f32).ln().min(4.0) * 0.25;
    0.35 * cf + 0.25 * nov + 0.20 * util + 0.10 * ver + 0.10 * use_t
}

pub fn ndb_compute_total_bytes(ws: &Path) -> u64 {
    let sum_dir = |d: &Path| -> u64 {
        let Ok(rd) = fs::read_dir(d) else {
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
    };
    sum_dir(&ndb_dir(ws)).saturating_add(sum_dir(&ndb_packs_dir(ws)))
}

fn ndb_parse_index_bytes(bytes: &[u8]) -> Option<NeuralDbState> {
    if bytes.len() < NDB_HEADER_LEN + 8 || &bytes[..8] != NEURAL_DB_MAGIC {
        return None;
    }
    let body_end = bytes.len() - 8;
    let stored_chk = u64::from_le_bytes(bytes[body_end..].try_into().ok()?);
    if ndb_fnv64(&bytes[..body_end]) != stored_chk {
        return None;
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let count = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let evolve_cycles = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
    let evictions_total = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let web_bytes_fetched = u64::from_le_bytes(bytes[32..40].try_into().ok()?);
    let active_pack_id = u16::from_le_bytes(bytes[40..42].try_into().ok()?);
    let updated_ts = u64::from_le_bytes(bytes[40..48].try_into().ok()?) >> 16;
    if NDB_HEADER_LEN + count * NDB_ENTRY_LEN != body_end {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    let mut off = NDB_HEADER_LEN;
    for _ in 0..count {
        let s = &bytes[off..off + NDB_ENTRY_LEN];
        let mut gq = [0i8; AISAT_STATE_DIM];
        for (i, dst) in gq.iter_mut().enumerate() {
            *dst = s[56 + i] as i8;
        }
        let tp = u64::from_le_bytes(s[40..48].try_into().ok()?);
        let tn = u64::from_le_bytes(s[48..56].try_into().ok()?);
        entries.push(NeuralDbEntry {
            id: u64::from_le_bytes(s[0..8].try_into().ok()?),
            category: s[8],
            source: s[9],
            flags: s[10],
            codec: s[11],
            pack_id: u16::from_le_bytes(s[12..14].try_into().ok()?),
            pack_offset: u32::from_le_bytes(s[16..20].try_into().ok()?),
            comp_bytes: u32::from_le_bytes(s[20..24].try_into().ok()?),
            raw_bytes: u32::from_le_bytes(s[24..28].try_into().ok()?),
            uses: u32::from_le_bytes(s[28..32].try_into().ok()?),
            simhash: u64::from_le_bytes(s[32..40].try_into().ok()?),
            trit_sig: BalTrit64::new(tp, tn),
            glome_q8: gq,
            utility_q16: u16::from_le_bytes(s[120..122].try_into().ok()?),
            novelty_q16: u16::from_le_bytes(s[122..124].try_into().ok()?),
            coder_focus_q16: u16::from_le_bytes(s[124..126].try_into().ok()?),
            created_ts: u64::from_le_bytes(s[128..136].try_into().ok()?),
            title_hash: u64::from_le_bytes(s[136..144].try_into().ok()?),
        });
        off += NDB_ENTRY_LEN;
    }
    Some(NeuralDbState {
        version,
        evolve_cycles,
        evictions_total,
        web_bytes_fetched,
        active_pack_id,
        updated_ts,
        used_backup: false,
        entries,
    })
}

pub fn ndb_load_or_init(ws: &Path) -> NeuralDbState {
    let idx = ndb_index_path(ws);
    if let Ok(b) = fs::read(&idx) {
        if let Some(st) = ndb_parse_index_bytes(&b) {
            return st;
        }
    }
    let bak = backup_sibling_path(&idx);
    if let Ok(b) = fs::read(&bak) {
        if let Some(mut st) = ndb_parse_index_bytes(&b) {
            st.used_backup = true;
            return st;
        }
    }
    NeuralDbState {
        version: 1,
        updated_ts: now_secs(),
        ..NeuralDbState::default()
    }
}

pub fn ndb_save_index(ws: &Path, st: &mut NeuralDbState) -> Result<(), String> {
    fs::create_dir_all(ndb_packs_dir(ws)).map_err(|e| format!("ndb_mkdir: {}", e))?;
    st.updated_ts = now_secs();
    st.version = st.version.max(1);
    let mut buf = Vec::with_capacity(NDB_HEADER_LEN + st.entries.len() * NDB_ENTRY_LEN + 8);
    buf.extend_from_slice(NEURAL_DB_MAGIC);
    buf.extend_from_slice(&st.version.to_le_bytes());
    buf.extend_from_slice(&(st.entries.len() as u32).to_le_bytes());
    buf.extend_from_slice(&st.evolve_cycles.to_le_bytes());
    buf.extend_from_slice(&st.evictions_total.to_le_bytes());
    buf.extend_from_slice(&st.web_bytes_fetched.to_le_bytes());
    let pack_ts = (st.active_pack_id as u64) | (st.updated_ts << 16);
    buf.extend_from_slice(&pack_ts.to_le_bytes());
    for e in &st.entries {
        let mut rec = [0u8; NDB_ENTRY_LEN];
        rec[0..8].copy_from_slice(&e.id.to_le_bytes());
        rec[8] = e.category;
        rec[9] = e.source;
        rec[10] = e.flags;
        rec[11] = e.codec;
        rec[12..14].copy_from_slice(&e.pack_id.to_le_bytes());
        rec[16..20].copy_from_slice(&e.pack_offset.to_le_bytes());
        rec[20..24].copy_from_slice(&e.comp_bytes.to_le_bytes());
        rec[24..28].copy_from_slice(&e.raw_bytes.to_le_bytes());
        rec[28..32].copy_from_slice(&e.uses.to_le_bytes());
        rec[32..40].copy_from_slice(&e.simhash.to_le_bytes());
        rec[40..48].copy_from_slice(&e.trit_sig.pos.to_le_bytes());
        rec[48..56].copy_from_slice(&e.trit_sig.neg.to_le_bytes());
        for (i, &v) in e.glome_q8.iter().enumerate() {
            rec[56 + i] = v as u8;
        }
        rec[120..122].copy_from_slice(&e.utility_q16.to_le_bytes());
        rec[122..124].copy_from_slice(&e.novelty_q16.to_le_bytes());
        rec[124..126].copy_from_slice(&e.coder_focus_q16.to_le_bytes());
        rec[128..136].copy_from_slice(&e.created_ts.to_le_bytes());
        rec[136..144].copy_from_slice(&e.title_hash.to_le_bytes());
        buf.extend_from_slice(&rec);
    }
    let chk = ndb_fnv64(&buf);
    buf.extend_from_slice(&chk.to_le_bytes());
    let res = write_durable_with_backup(&ndb_index_path(ws), &buf);
    if res.is_ok() {
        ndb_invalidate_cache();
        ndb_flush_telemetry(ws);
    }
    res
}

fn ndb_append_pack_payload(
    ws: &Path,
    st: &mut NeuralDbState,
    id: u64,
    raw: &[u8],
) -> Result<(u16, u32, u32, u8), String> {
    fs::create_dir_all(ndb_packs_dir(ws)).map_err(|e| format!("ndb_packs_mkdir: {}", e))?;
    let (codec, payload) = ndb_compress_best(raw);
    let rec_total = 21u64 + payload.len() as u64;
    let mut cur_path = ndb_pack_path(ws, st.active_pack_id);
    let cur_len = fs::metadata(&cur_path).map(|m| m.len()).unwrap_or(0);
    if cur_len > 0 && cur_len.saturating_add(rec_total) > NEURAL_DB_PACK_MAX_BYTES {
        st.active_pack_id = st.active_pack_id.saturating_add(1);
        cur_path = ndb_pack_path(ws, st.active_pack_id);
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&cur_path)
        .map_err(|e| format!("ndb_pack_open: {}", e))?;
    let offset = f
        .metadata()
        .map(|m| m.len())
        .map_err(|e| format!("ndb_pack_meta: {}", e))?;
    if offset > (u32::MAX as u64) {
        return Err("ndb_pack_offset_overflow".to_string());
    }
    let mut hdr = [0u8; 21];
    hdr[0..4].copy_from_slice(&NDB_PACK_REC_MAGIC.to_le_bytes());
    hdr[4..12].copy_from_slice(&id.to_le_bytes());
    hdr[12] = codec;
    hdr[13..17].copy_from_slice(&(raw.len() as u32).to_le_bytes());
    hdr[17..21].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    f.write_all(&hdr).map_err(|e| format!("ndb_pack_hdr: {}", e))?;
    f.write_all(&payload).map_err(|e| format!("ndb_pack_body: {}", e))?;
    Ok((st.active_pack_id, offset as u32, payload.len() as u32, codec))
}

fn ndb_read_pack_record(ws: &Path, e: &NeuralDbEntry) -> Option<String> {
    let mut f = File::open(ndb_pack_path(ws, e.pack_id)).ok()?;
    f.seek(SeekFrom::Start(e.pack_offset as u64)).ok()?;
    let mut hdr = [0u8; 21];
    f.read_exact(&mut hdr).ok()?;
    if u32::from_le_bytes(hdr[0..4].try_into().ok()?) != NDB_PACK_REC_MAGIC {
        return None;
    }
    let rec_id = u64::from_le_bytes(hdr[4..12].try_into().ok()?);
    if rec_id != e.id {
        return None;
    }
    let codec = hdr[12];
    let raw_len = u32::from_le_bytes(hdr[13..17].try_into().ok()?) as usize;
    let comp_len = u32::from_le_bytes(hdr[17..21].try_into().ok()?) as usize;
    if comp_len > 8 * 1024 * 1024 || raw_len > 8 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; comp_len];
    f.read_exact(&mut buf).ok()?;
    let decoded = ndb_decompress_payload(codec, &buf, raw_len)?;
    Some(String::from_utf8_lossy(&decoded).into_owned())
}

/// Encodes, deduplicates, compresses (`PTZ-LZ2`), and appends a neuralized record to the 6 GiB DB.
#[allow(clippy::too_many_arguments)]
pub fn ndb_ingest_record(
    ws: &Path,
    st: &mut NeuralDbState,
    category: NeuralDbCategory,
    source: NeuralDbSource,
    title: &str,
    body: &str,
    anchor: bool,
    verified: bool,
) -> bool {
    let t_clean = sanitize_field(title);
    let b_clean = body.trim();
    if b_clean.len() < 36 {
        return false;
    }
    let full = format!("{}\n{}", t_clean, b_clean.chars().take(12_000).collect::<String>());
    let sha_hex = sc_sha256_str(&full);
    let id = u64::from_str_radix(&sha_hex[..sha_hex.len().min(16)], 16)
        .unwrap_or_else(|_| ndb_fnv64(full.as_bytes()));
    if st.entries.iter().any(|e| e.id == id) {
        return false;
    }
    let is_code_hint = matches!(
        category,
        NeuralDbCategory::UltraCoderAgent
            | NeuralDbCategory::WebHtmlAppCraft
            | NeuralDbCategory::CodebaseResearch
    );
    let enc = aisat_encode_knowledge_packet(&full, is_code_hint);
    let shash = ndb_simhash64(&full);
    let mut max_cos = 0.0_f32;
    if !anchor {
        for e in st.entries.iter().rev().take(2048) {
            if shash != 0 && e.simhash != 0 && (e.simhash ^ shash).count_ones() <= 7 {
                return false;
            }
            if enc.trit_sig.active_count() >= 16
                && e.trit_sig.active_count() >= 16
                && e.trit_sig.cosine_f32(enc.trit_sig) >= 0.87
            {
                return false;
            }
            let gc = ndb_glome_cos_q8(&e.glome_q8, &enc.glome_q8);
            if gc >= 0.94 {
                return false;
            }
            if gc > max_cos {
                max_cos = gc;
            }
        }
    }
    let novelty = (1.0 - max_cos.clamp(0.0, 1.0)).clamp(0.05, 1.0);
    let coder_focus = (0.55 * enc.coder_utility
        + 0.25 * enc.structural_score
        + if enc.is_codebase_relevant { 0.20 } else { 0.0 }
        + if enc.is_html_app { 0.12 } else { 0.0 })
    .clamp(0.05, 1.0);

    let raw_bytes = full.as_bytes();
    let Ok((pack_id, pack_offset, comp_bytes, codec)) =
        ndb_append_pack_payload(ws, st, id, raw_bytes)
    else {
        return false;
    };
    let mut flags = 0u8;
    if anchor {
        flags |= NDB_FLAG_ANCHOR;
    }
    if verified {
        flags |= NDB_FLAG_VERIFIED;
    }
    st.entries.push(NeuralDbEntry {
        id,
        category: category as u8,
        source: source as u8,
        flags,
        pack_id,
        pack_offset,
        comp_bytes,
        raw_bytes: raw_bytes.len() as u32,
        codec,
        simhash: shash,
        trit_sig: enc.trit_sig,
        glome_q8: enc.glome_q8,
        utility_q16: (enc.coder_utility.clamp(0.0, 1.0) * 65535.0) as u16,
        novelty_q16: (novelty * 65535.0) as u16,
        coder_focus_q16: (coder_focus * 65535.0) as u16,
        uses: 0,
        created_ts: now_secs(),
        title_hash: ndb_fnv64(t_clean.as_bytes()),
    });
    true
}

/// Convenience helper for logging a single verified thought, chat insight, or HTML pattern into the DB.
pub fn ndb_record_thought_or_fact(
    ws: &Path,
    category: NeuralDbCategory,
    source: NeuralDbSource,
    title: &str,
    body: &str,
    anchor: bool,
    verified: bool,
) -> bool {
    let mut st = ndb_load_or_init(ws);
    let ok = ndb_ingest_record(ws, &mut st, category, source, title, body, anchor, verified);
    if ok {
        let _ = ndb_save_index(ws, &mut st);
    }
    ok
}

fn ndb_rewrite_packs_atomic(
    ws: &Path,
    st: &mut NeuralDbState,
    drop_mask: &[bool],
    only_if_smaller: bool,
) -> Result<(usize, u64, u64), String> {
    let packs_dir = ndb_packs_dir(ws);
    let tmp_dir = ndb_dir(ws).join("packs_compact_tmp");
    if tmp_dir.exists() {
        fs::remove_dir_all(&tmp_dir).map_err(|e| format!("ndb_tmp_clean: {}", e))?;
    }
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("ndb_tmp_mkdir: {}", e))?;

    let mut old_total = 0u64;
    let mut new_total = 0u64;
    let mut upgraded = 0usize;
    let mut staged: Vec<(NeuralDbEntry, u8, Vec<u8>)> = Vec::with_capacity(st.entries.len());
    for (i, e) in st.entries.iter().enumerate() {
        if drop_mask.get(i).copied().unwrap_or(false) {
            continue;
        }
        let Some(txt) = ndb_read_pack_record(ws, e) else {
            continue;
        };
        let raw = txt.as_bytes();
        let (codec, payload) = ndb_compress_best(raw);
        old_total = old_total.saturating_add(e.comp_bytes as u64);
        new_total = new_total.saturating_add(payload.len() as u64);
        if payload.len() < (e.comp_bytes as usize) {
            upgraded += 1;
        }
        let mut ne = e.clone();
        ne.raw_bytes = raw.len() as u32;
        ne.comp_bytes = payload.len() as u32;
        ne.codec = codec;
        staged.push((ne, codec, payload));
    }
    if only_if_smaller && (upgraded == 0 || new_total >= old_total) {
        if let Err(e) = fs::remove_dir_all(&tmp_dir) {
            eprintln!("ndb_repack_tmp_rm: {}", e);
        }
        return Ok((0, old_total, old_total));
    }

    let mut new_entries = Vec::with_capacity(staged.len());
    let mut cur_pack: u16 = 0;
    let mut cur_off: u64 = 0;
    let mut cur_file: Option<File> = None;
    for (mut e, codec, payload) in staged {
        let rec_len = 21u64 + payload.len() as u64;
        if cur_file.is_none() || (cur_off > 0 && cur_off + rec_len > NEURAL_DB_PACK_MAX_BYTES) {
            if cur_file.is_some() {
                if cur_pack == u16::MAX {
                    drop(cur_file);
                    let _ = fs::remove_dir_all(&tmp_dir);
                    return Err("ndb_pack_id_overflow".into());
                }
                cur_pack += 1;
            }
            cur_off = 0;
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(tmp_dir.join(format!("ndb_pack_{:04}.bin", cur_pack)))
                .map_err(|err| format!("ndb_tmp_open: {}", err))?;
            cur_file = Some(f);
        }
        if cur_off > u32::MAX as u64 {
            drop(cur_file);
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err("ndb_pack_offset_overflow".into());
        }
        if let Some(ref mut f) = cur_file {
            let mut hdr = [0u8; 21];
            hdr[0..4].copy_from_slice(&NDB_PACK_REC_MAGIC.to_le_bytes());
            hdr[4..12].copy_from_slice(&e.id.to_le_bytes());
            hdr[12] = codec;
            hdr[13..17].copy_from_slice(&e.raw_bytes.to_le_bytes());
            hdr[17..21].copy_from_slice(&(payload.len() as u32).to_le_bytes());
            f.write_all(&hdr).map_err(|err| format!("ndb_tmp_hdr: {}", err))?;
            f.write_all(&payload).map_err(|err| format!("ndb_tmp_body: {}", err))?;
            e.pack_id = cur_pack;
            e.pack_offset = cur_off as u32;
            cur_off += rec_len;
            new_entries.push(e);
        }
    }
    drop(cur_file);
    let old_dir = packs_dir.with_extension("old");
    if old_dir.exists() {
        let _ = fs::remove_dir_all(&old_dir);
    }
    let moved_old = if packs_dir.exists() {
        fs::rename(&packs_dir, &old_dir).map_err(|e| format!("ndb_compact_backup_err: {}", e))?;
        true
    } else {
        false
    };
    if let Err(e) = fs::rename(&tmp_dir, &packs_dir) {
        if moved_old {
            let _ = fs::rename(&old_dir, &packs_dir);
        }
        return Err(format!("ndb_compact_rename_err: {}", e));
    }
    if moved_old {
        if let Err(e) = fs::remove_dir_all(&old_dir) {
            eprintln!("ndb_compact_old_rm: {}", e);
        }
    }
    st.entries = new_entries;
    st.active_pack_id = cur_pack;
    ndb_invalidate_cache();
    Ok((upgraded, old_total, new_total))
}

/// Recompresses all surviving pack entries with best-of-3 codecs when any entry shrinks.
pub fn ndb_repack_optimal(ws: &Path, st: &mut NeuralDbState) -> Result<(usize, u64, u64), String> {
    if st.entries.is_empty() {
        return Ok((0, 0, 0));
    }
    let drop_mask = vec![false; st.entries.len()];
    ndb_rewrite_packs_atomic(ws, st, &drop_mask, true)
}

/// Evicts lowest-fitness non-anchor entries and repacks surviving records atomically to stay `<= max_bytes`.
pub fn ndb_compact_to_budget(ws: &Path, st: &mut NeuralDbState, max_bytes: u64) -> usize {
    let cur_bytes = ndb_compute_total_bytes(ws);
    if cur_bytes <= max_bytes {
        return 0;
    }
    let idx_est = (NDB_HEADER_LEN + st.entries.len() * NDB_ENTRY_LEN + 8) as u64;
    let mut order: Vec<usize> = st
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| (e.flags & NDB_FLAG_ANCHOR) == 0)
        .map(|(i, _)| i)
        .collect();
    // Weighted A-Res eviction so rare high-fitness entries survive across background pruning waves.
    let mut ares = DeepEntropyStream::from_hw_lhl("ndb_ares_evict");
    let mut ares_scored: Vec<(f64, usize)> = order
        .iter()
        .map(|&i| {
            let w = (ndb_entry_fitness(&st.entries[i]) as f64).max(0.05);
            let u = ares.next_f64_open().clamp(1e-15, 1.0 - 1e-15);
            (u.ln() / w, i)
        })
        .collect();
    ares_scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    order = ares_scored.into_iter().map(|(_, i)| i).collect();
    let mut projected = cur_bytes.max(idx_est);
    let mut drop_mask = vec![false; st.entries.len()];
    let mut evicted = 0usize;
    for i in order {
        if projected <= max_bytes {
            break;
        }
        let rec_b = (st.entries[i].comp_bytes as u64) + 21 + (NDB_ENTRY_LEN as u64);
        drop_mask[i] = true;
        projected = projected.saturating_sub(rec_b);
        evicted += 1;
    }
    if evicted == 0 {
        return 0;
    }
    if let Err(e) = ndb_rewrite_packs_atomic(ws, st, &drop_mask, false) {
        eprintln!("{}", e);
        return 0;
    }
    st.evictions_total = st.evictions_total.saturating_add(evicted as u64);
    evicted
}

fn ndb_harvest_local_codebase(
    ws: &Path,
    st: &mut NeuralDbState,
    cursor: usize,
    max_files: usize,
) -> (usize, Vec<([i8; AISAT_STATE_DIM], bool, f32)>) {
    let mut files: Vec<(PathBuf, NeuralDbCategory)> = Vec::new();
    for (dir_name, ext, cat) in [
        ("src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-lm/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-ai/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-bot/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-hyperwin/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-dos/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("crates/stackc-games/src", "rs", NeuralDbCategory::CodebaseResearch),
        ("examples", "sc", NeuralDbCategory::UltraCoderAgent),
    ] {
        let dir = ws.join(dir_name);
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_file()
                    && p.extension()
                        .and_then(|s| s.to_str())
                        .map(|s| s.eq_ignore_ascii_case(ext))
                        .unwrap_or(false)
                {
                    files.push((p, cat));
                }
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut added = 0usize;
    let mut train_pkts = Vec::new();
    if files.is_empty() {
        return (0, train_pkts);
    }
    let start = cursor % files.len();
    for step in 0..files.len().min(max_files.max(1) * 3) {
        if added >= max_files {
            break;
        }
        let (ref p, default_cat) = files[(start + step) % files.len()];
        let Some(txt) = read_text_lossy(p) else {
            continue;
        };
        let rel = p
            .strip_prefix(ws)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        let mut excerpt = String::new();
        excerpt.push_str(&format!("Module: {}\n", rel));
        let mut picked_lines = 0usize;
        for ln in txt.lines() {
            let t = ln.trim();
            let keep = t.starts_with("//!")
                || t.starts_with("///")
                || t.starts_with("pub fn ")
                || t.starts_with("pub struct ")
                || t.starts_with("pub enum ")
                || t.starts_with("pub const ")
                || t.starts_with("proc ")
                || t.starts_with("fn ");
            if keep {
                excerpt.push_str(t);
                excerpt.push('\n');
                picked_lines += 1;
                if picked_lines >= 64 || excerpt.len() >= 4800 {
                    break;
                }
            }
        }
        if excerpt.len() < 80 {
            continue;
        }
        let cat = if rel.contains("html") || rel.contains("web") {
            NeuralDbCategory::WebHtmlAppCraft
        } else if rel.contains("sat") || rel.contains("proof") || rel.contains("arch") {
            NeuralDbCategory::EncoderSatProof
        } else if rel.contains("rwkv") || rel.contains("lm4") || rel.contains("latent") {
            NeuralDbCategory::CodebaseResearch
        } else {
            default_cat
        };
        if ndb_ingest_record(
            ws,
            st,
            cat,
            NeuralDbSource::CodebaseLocal,
            &rel,
            &excerpt,
            step < 4 && rel.contains("deep_"),
            true,
        ) {
            if let Some(last) = st.entries.last() {
                train_pkts.push((last.glome_q8, true, (last.utility_q16 as f32) / 65535.0));
            }
            added += 1;
        }
    }
    (added, train_pkts)
}

/// Runs 1 evolutionary cycle growing the 6 GiB SSD neural DB from the internet (`<= 2 MB/s`),
/// full rotating codebase scan, and online `AI-SAT` encoder refinement.
pub fn ndb_evolve_cycle(
    ws: &Path,
    allow_internet: bool,
    max_web_topics: usize,
    max_local_files: usize,
) -> Result<NeuralDbEvolveReport, String> {
    let mut st = ndb_load_or_init(ws);
    let cyc = st.evolve_cycles as usize;
    let mut added_web = 0usize;
    let mut web_bytes_cycle = 0u64;
    let mut train_pkts: Vec<([i8; AISAT_STATE_DIM], bool, f32)> = Vec::new();

    if allow_internet && max_web_topics > 0 {
        for ti in 0..max_web_topics.clamp(1, 12) {
            let (cat, query, slug) = NDB_CURRICULUM_TOPICS[(cyc * 2 + ti) % NDB_CURRICULUM_TOPICS.len()];
            let docs = unified_fetch_coding_knowledge("neural_db", query, Some(slug), 3);
            for d in docs {
                let src = match d.source.as_str() {
                    "arXiv" => NeuralDbSource::WebArxiv,
                    "Crossref" => NeuralDbSource::WebCrossref,
                    "OEIS" => NeuralDbSource::WebOeis,
                    _ => NeuralDbSource::WebWiki,
                };
                let body = format!(
                    "Source: {} | URL: {} | Topic: {}\n{}",
                    d.source, d.url, query, d.summary
                );
                web_bytes_cycle = web_bytes_cycle.saturating_add(body.len() as u64);
                let verified = d.source == "WikipediaFull" || d.source == "arXiv";
                if ndb_ingest_record(ws, &mut st, cat, src, &d.title, &body, false, verified) {
                    if let Some(last) = st.entries.last() {
                        train_pkts.push((
                            last.glome_q8,
                            verified,
                            (last.utility_q16 as f32) / 65535.0,
                        ));
                    }
                    added_web += 1;
                }
            }
            if ti % 2 == 1 {
                let oeis_q = if (cyc + ti) % 2 == 0 { "Fibonacci" } else { "Catalan" };
                if let Some(d) = unified_fetch_oeis_snippet("neural_db", oeis_q) {
                    let body = format!("URL: {}\n{}", d.url, d.summary);
                    web_bytes_cycle = web_bytes_cycle.saturating_add(body.len() as u64);
                    if ndb_ingest_record(
                        ws,
                        &mut st,
                        NeuralDbCategory::GeneralChatReasoning,
                        NeuralDbSource::WebOeis,
                        &d.title,
                        &body,
                        false,
                        true,
                    ) {
                        added_web += 1;
                    }
                }
            }
        }
        st.web_bytes_fetched = st.web_bytes_fetched.saturating_add(web_bytes_cycle);
    }

    let (added_local, local_pkts) =
        ndb_harvest_local_codebase(ws, &mut st, cyc.saturating_mul(5), max_local_files);
    train_pkts.extend(local_pkts);
    let (encoder_trained, encoder_loss) = aisat_train_from_neural_packets(ws, &train_pkts);

    st.evolve_cycles = st.evolve_cycles.saturating_add(1);
    let cap_target = if ndb_compute_total_bytes(ws) > NEURAL_DB_HIGH_WATER {
        NEURAL_DB_TARGET_WATER
    } else {
        NEURAL_DB_MAX_BYTES
    };
    let evicted = ndb_compact_to_budget(ws, &mut st, cap_target);
    if evicted == 0
        && ((st.entries.len() <= 2048
            && st.entries.iter().any(|e| e.codec <= 1 && e.raw_bytes >= 256))
            || st.evolve_cycles % 16 == 0)
    {
        if let Err(e) = ndb_repack_optimal(ws, &mut st) {
            eprintln!("ndb_repack_warn: {}", e);
        }
    }
    ndb_save_index(ws, &mut st)?;
    let summary = ndb_summarize_from_state(ws, &st);
    Ok(NeuralDbEvolveReport {
        added_web,
        added_local,
        evicted,
        encoder_trained,
        encoder_loss,
        web_bytes_cycle,
        summary,
    })
}

fn ndb_index_stamp(idx: &Path) -> (u128, u64) {
    let target = if idx.is_file() {
        idx.to_path_buf()
    } else {
        let bak = backup_sibling_path(idx);
        if bak.is_file() { bak } else { return (0, 0); }
    };
    match fs::metadata(&target) {
        Ok(m) => {
            let mod_ns = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            (mod_ns, m.len())
        }
        Err(_) => (0, 0),
    }
}

fn ndb_load_cached_soa(ws: &Path) -> Arc<NdbSoaSnapshot> {
    let idx = ndb_index_path(ws);
    let key = idx.to_string_lossy().into_owned();
    let (mod_ns, file_len) = ndb_index_stamp(&idx);
    let mu = NDB_HOT_CACHE.get_or_init(|| Mutex::new(NdbHotCache::default()));
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    if g.index_key == key && g.modified_ns == mod_ns && g.file_len == file_len && mod_ns != 0 {
        if let Some(ref snap) = g.snap {
            NDB_DELTA_INDEX_HITS.fetch_add(1, Ordering::Relaxed);
            return Arc::clone(snap);
        }
    }
    let st = ndb_load_or_init(ws);
    let sigs: Vec<BalTrit64> = st.entries.iter().map(|e| e.trit_sig).collect();
    let glomes: Vec<[i8; AISAT_STATE_DIM]> = st.entries.iter().map(|e| e.glome_q8).collect();
    let lsh = BalTritLshIndex::build(&sigs);
    let mut id_bloom = FastBloomFilter::new_kib(16);
    for e in &st.entries {
        id_bloom.insert_u64(e.id);
    }
    let snap = Arc::new(NdbSoaSnapshot {
        sigs,
        glomes,
        entries: st.entries,
        lsh,
        id_bloom,
    });
    if g.index_key != key {
        g.bodies.clear();
    } else if g.modified_ns != mod_ns || g.file_len != file_len {
        g.bodies.clear();
    }
    g.index_key = key;
    g.modified_ns = mod_ns;
    g.file_len = file_len;
    g.snap = Some(Arc::clone(&snap));
    snap
}

fn ndb_read_pack_cached(ws: &Path, e: &NeuralDbEntry) -> Option<String> {
    let mu = NDB_HOT_CACHE.get_or_init(|| Mutex::new(NdbHotCache::default()));
    {
        let mut g = match mu.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        if let Some(pos) = g.bodies.iter().position(|(id, _)| *id == e.id) {
            let item = g.bodies.remove(pos);
            let txt = item.1.clone();
            g.bodies.push(item);
            NDB_DELTA_BODY_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(txt);
        }
    }
    let txt = ndb_read_pack_record(ws, e)?;
    let mut g = match mu.lock() {
        Ok(guard) => guard,
        Err(p) => p.into_inner(),
    };
    if !g.bodies.iter().any(|(id, _)| *id == e.id) {
        if g.bodies.len() >= NDB_BODY_CACHE_CAP {
            g.bodies.remove(0);
        }
        g.bodies.push((e.id, txt.clone()));
    }
    Some(txt)
}

/// Fast L1/L2-resident Bloom membership pre-check against the cached NeuralDB index.
pub fn ndb_may_contain_id(ws: &Path, id: u64) -> bool {
    ndb_load_cached_soa(ws).id_bloom.contains_u64(id)
}

/// 2-stage hot-cached neural retrieval (`BalTrit64` POPCNT + `i8[64]` `S^3` dot -> LRU best-of-3 decode).
pub fn ndb_retrieve_neural(
    ws: &Path,
    query: &str,
    cat_filter: Option<NeuralDbCategory>,
    top_k: usize,
) -> Vec<NeuralDbHit> {
    if top_k == 0 || query.trim().is_empty() {
        return Vec::new();
    }
    NDB_DELTA_QUERIES.fetch_add(1, Ordering::Relaxed);
    let snap = ndb_load_cached_soa(ws);
    let sigs = &snap.sigs;
    let glomes = &snap.glomes;
    let entries = &snap.entries;
    if entries.is_empty() {
        return Vec::new();
    }
    let enc = aisat_encode_knowledge_packet(query, false);
    let q_low = query.to_ascii_lowercase();
    let q_toks: Vec<&str> = q_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 3)
        .take(12)
        .collect();

    let mut stage1: Vec<(usize, f32)> = Vec::new();
    let score_slice = |indices: &[usize], out: &mut Vec<(usize, f32)>| {
        for &i in indices {
            let e = &entries[i];
            if let Some(cf) = cat_filter {
                if e.category != (cf as u8) {
                    continue;
                }
            }
            let trit_c = sigs[i].cosine_f32(enc.trit_sig);
            let glome_c = ndb_glome_cos_q8(&glomes[i], &enc.glome_q8);
            let fit = ndb_entry_fitness(e);
            let s = 0.42 * trit_c + 0.43 * glome_c + 0.15 * fit;
            out.push((i, s));
        }
    };
    if entries.len() > 128 {
        let lsh_cands = snap
            .lsh
            .query_candidates(enc.trit_sig, (top_k * 12).max(48), (top_k * 32).max(128));
        score_slice(&lsh_cands, &mut stage1);
        if stage1.len() < top_k {
            stage1.clear();
            let all: Vec<usize> = (0..entries.len()).collect();
            score_slice(&all, &mut stage1);
        }
    } else {
        let all: Vec<usize> = (0..entries.len()).collect();
        score_slice(&all, &mut stage1);
    }
    stage1.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut hits = Vec::with_capacity(top_k);
    for (i, s1) in stage1.into_iter().take((top_k * 3).max(6)) {
        let e = &entries[i];
        let Some(txt) = ndb_read_pack_cached(ws, e) else {
            continue;
        };
        let (title, body) = txt.split_once('\n').unwrap_or(("entry", &txt));
        let t_low = txt.to_ascii_lowercase();
        let lex_hits = q_toks.iter().filter(|t| t_low.contains(**t)).count() as f32;
        let lex_sc = if q_toks.is_empty() {
            0.0
        } else {
            (lex_hits / (q_toks.len() as f32)).min(1.0)
        };
        let final_sc = 0.60 * s1 + 0.40 * lex_sc;
        let snippet: String = body.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(420).collect();
        hits.push(NeuralDbHit {
            id: e.id,
            category: NeuralDbCategory::ndb_category_from_u8(e.category),
            source: e.source,
            score: final_sc,
            verified: (e.flags & NDB_FLAG_VERIFIED) != 0,
            anchor: (e.flags & NDB_FLAG_ANCHOR) != 0,
            title: title.chars().take(120).collect(),
            snippet,
            glome_q8: glomes[i],
        });
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits.truncate(top_k);
    hits
}

/// Complements live web search with instant hot-cached 8 GiB NeuralDb recall, skipping slow HTTP
/// when strong local evidence already exists (and auto-ingesting fresh live hits otherwise).
pub fn ndb_complement_web_search(
    ws: &Path,
    caller: &str,
    query: &str,
    allow_live_web: bool,
    max_items: usize,
) -> NdbWebComplementResult {
    let t0 = Instant::now();
    let k = max_items.clamp(1, 8);
    let q_low = query.to_ascii_lowercase();
    let wants_fresh = ["latest", "today", "news", "current", "2026", "live"]
        .iter()
        .any(|w| q_low.contains(w));
    let db_hits = ndb_retrieve_neural(ws, query, None, k);
    let strong_local = db_hits.iter().filter(|h| h.score >= 0.44).count();
    let mut items: Vec<NdbWebItem> = db_hits
        .iter()
        .map(|h| NdbWebItem {
            source: format!("8GB-DB:{}", h.category.label()),
            title: h.title.clone(),
            url: format!("ndb://{:016x}", h.id),
            summary: h.snippet.clone(),
            from_db: true,
            score: h.score,
        })
        .collect();
    let local_hits = items.len();
    if !wants_fresh && strong_local >= 2.min(k) {
        NDB_DELTA_WEB_SAVED.fetch_add(1, Ordering::Relaxed);
        ndb_flush_telemetry(ws);
        return NdbWebComplementResult {
            items,
            local_hits,
            live_web_hits: 0,
            ingested_new: 0,
            skipped_live_web: true,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let mut live_web_hits = 0usize;
    let mut ingested_new = 0usize;
    if allow_live_web {
        let docs = unified_fetch_coding_knowledge(caller, query, None, k.clamp(1, 4));
        if !docs.is_empty() {
            let mut st = ndb_load_or_init(ws);
            for d in &docs {
                live_web_hits += 1;
                let src = match d.source.as_str() {
                    "arXiv" => NeuralDbSource::WebArxiv,
                    "Crossref" => NeuralDbSource::WebCrossref,
                    "OEIS" => NeuralDbSource::WebOeis,
                    _ => NeuralDbSource::WebWiki,
                };
                let body = format!("Source: {} | URL: {} | Query: {}\n{}", d.source, d.url, sanitize_field(query), d.summary);
                let verified = d.source == "WikipediaFull" || d.source == "arXiv";
                if ndb_ingest_record(ws, &mut st, NeuralDbCategory::CodebaseResearch, src, &d.title, &body, false, verified) {
                    ingested_new += 1;
                }
                if !items.iter().any(|x| x.title.eq_ignore_ascii_case(&d.title)) {
                    items.push(NdbWebItem {
                        source: d.source.clone(),
                        title: d.title.clone(),
                        url: d.url.clone(),
                        summary: d.summary.chars().take(360).collect(),
                        from_db: false,
                        score: 0.62,
                    });
                }
            }
            if ingested_new > 0 {
                NDB_DELTA_WEB_ENRICHED.fetch_add(ingested_new as u64, Ordering::Relaxed);
                let _ = ndb_save_index(ws, &mut st);
            }
        }
    }
    items.sort_by(|a, b| b.score.total_cmp(&a.score));
    items.truncate(k);
    NdbWebComplementResult {
        items,
        local_hits,
        live_web_hits,
        ingested_new,
        skipped_live_web: false,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Collects a reasoning-work bundle combining cached 8 GiB DB + optional live web complement,
/// reasoning/proof traces, and a normalized 64-D `S^3` consensus vector for RWKV/LM4 guidance.
pub fn ndb_collect_reasoning_bundle(
    ws: &Path,
    goal: &str,
    allow_live_web: bool,
) -> NdbReasoningBundle {
    let t0 = Instant::now();
    let web_res = ndb_complement_web_search(ws, "reasoning_work", goal, allow_live_web, 4);
    let mut items = web_res.items;
    let mut glome_acc = [0.0_f32; AISAT_STATE_DIM];
    let mut w_sum = 0.0_f32;
    for cat in [
        NeuralDbCategory::NeuralThoughtTrace,
        NeuralDbCategory::EncoderSatProof,
        NeuralDbCategory::CodebaseResearch,
    ] {
        for h in ndb_retrieve_neural(ws, goal, Some(cat), 2) {
            let w = h.score.max(0.05);
            for d in 0..AISAT_STATE_DIM {
                glome_acc[d] += ((h.glome_q8[d] as f32) / 127.0) * w;
            }
            w_sum += w;
            if items.len() < 6 && !items.iter().any(|x| x.title.eq_ignore_ascii_case(&h.title)) {
                items.push(NdbWebItem {
                    source: format!("8GB-DB:{}", h.category.label()),
                    title: h.title,
                    url: format!("ndb://{:016x}", h.id),
                    summary: h.snippet,
                    from_db: true,
                    score: h.score,
                });
            }
        }
    }
    if w_sum > 1e-6 {
        let inv = 1.0 / w_sum;
        for q in 0..16usize {
            let o = q * 4;
            let mut sq = 0.0_f32;
            for j in 0..4 {
                glome_acc[o + j] *= inv;
                sq += glome_acc[o + j] * glome_acc[o + j];
            }
            if sq > 1e-12 {
                let r = sq.sqrt();
                let s = hf_asinh_fast_f32(r).min(1.0) / r;
                for j in 0..4 {
                    glome_acc[o + j] *= s;
                }
            }
        }
    }
    items.sort_by(|a, b| b.score.total_cmp(&a.score));
    // Order lowest->highest relevance so RWKV-7 linear attention keeps the sharpest evidence freshest.
    let prompt_block = items
        .iter()
        .rev()
        .map(|it| format!("- [{} s={:.2}] {}: {}", it.source, it.score, it.title, it.summary.chars().take(180).collect::<String>()))
        .collect::<Vec<_>>()
        .join("\n");
    NdbReasoningBundle {
        items,
        consensus_glome64: glome_acc,
        prompt_block,
        local_hits: web_res.local_hits,
        live_web_hits: web_res.live_web_hits,
        skipped_live_web: web_res.skipped_live_web,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Samples compressed training snippets from the 6 GiB DB for `LM4_256M` wide coding & codebase training.
pub fn ndb_sample_training_batch(
    ws: &Path,
    cat_filter: Option<NeuralDbCategory>,
    cursor: usize,
    count: usize,
) -> Vec<(String, u8, f32)> {
    if count == 0 {
        return Vec::new();
    }
    let snap = ndb_load_cached_soa(ws);
    let cand: Vec<&NeuralDbEntry> = snap
        .entries
        .iter()
        .filter(|e| cat_filter.map(|c| e.category == (c as u8)).unwrap_or(true))
        .collect();
    if cand.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    let mix_seed = splitmix64(cursor as u64 ^ 0x4E44_4254_5241_494E) as usize;
    for i in 0..count.min(cand.len()) {
        let e = cand[(mix_seed.wrapping_add(i.wrapping_mul(7))) % cand.len()];
        if let Some(txt) = ndb_read_pack_cached(ws, e) {
            let trimmed: String = txt.chars().take(512).collect();
            let qual = ndb_entry_fitness(e).clamp(0.5, 1.15);
            out.push((trimmed, e.category, qual));
        }
    }
    out
}

/// Returns top verified high-coder-focus entries formatted for promotion into the 4 GiB Extended Mind.
pub fn ndb_top_entries_for_mind(
    ws: &Path,
    max_items: usize,
) -> Vec<(NeuralDbCategory, String, [f32; AISAT_STATE_DIM], f32)> {
    let snap = ndb_load_cached_soa(ws);
    let mut idxs: Vec<usize> = (0..snap.entries.len()).collect();
    idxs.sort_by(|&a, &b| ndb_entry_fitness(&snap.entries[b]).total_cmp(&ndb_entry_fitness(&snap.entries[a])));
    let mut out = Vec::with_capacity(max_items);
    for i in idxs.into_iter().take(max_items) {
        let e = &snap.entries[i];
        if let Some(txt) = ndb_read_pack_cached(ws, e) {
            let mut g64 = [0.0_f32; AISAT_STATE_DIM];
            for (dst, &b) in g64.iter_mut().zip(e.glome_q8.iter()) {
                *dst = (b as f32) / 127.0;
            }
            let norm = hf_asinh_fast_f32(1.0);
            let _ = norm;
            let short: String = txt.chars().take(900).collect();
            out.push((
                NeuralDbCategory::ndb_category_from_u8(e.category),
                short,
                g64,
                ndb_entry_fitness(e),
            ));
        }
    }
    out
}

fn ndb_active_storage_bytes(ws: &Path) -> u64 {
    let idx_b = fs::metadata(ndb_index_path(ws)).map(|m| m.len()).unwrap_or(0);
    let packs_b: u64 = fs::read_dir(ndb_packs_dir(ws))
        .map(|rd| {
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
        })
        .unwrap_or(0);
    idx_b.saturating_add(packs_b)
}

fn ndb_summarize_from_state(ws: &Path, st: &NeuralDbState) -> NeuralDbSummary {
    let disk_bytes = ndb_compute_total_bytes(ws);
    let active_bytes = ndb_active_storage_bytes(ws);
    let mut raw_bytes = 0u64;
    let mut web_entries = 0usize;
    let mut coder_entries = 0usize;
    let mut thought_entries = 0usize;
    let mut cat_counts: BTreeMap<u8, usize> = BTreeMap::new();
    for e in &st.entries {
        raw_bytes = raw_bytes.saturating_add(e.raw_bytes as u64);
        if e.source <= 3 {
            web_entries += 1;
        }
        if matches!(e.category, 0 | 1 | 2 | 5) {
            coder_entries += 1;
        }
        if e.category == (NeuralDbCategory::NeuralThoughtTrace as u8) {
            thought_entries += 1;
        }
        *cat_counts.entry(e.category).or_insert(0) += 1;
    }
    let comp_ratio = if active_bytes > 0 && raw_bytes > 0 {
        (raw_bytes as f64) / (active_bytes as f64)
    } else {
        1.0
    };
    let packs = fs::read_dir(ndb_packs_dir(ws))
        .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
        .unwrap_or(0);
    let disk_mb = (disk_bytes as f64) / (1024.0 * 1024.0);
    let raw_mb = (raw_bytes as f64) / (1024.0 * 1024.0);
    let tel = ndb_load_telemetry(ws);
    let web_saved = tel.web_saved.saturating_add(NDB_DELTA_WEB_SAVED.load(Ordering::Relaxed));
    let index_hits = tel.index_hits.saturating_add(NDB_DELTA_INDEX_HITS.load(Ordering::Relaxed));
    let compact_line = format!(
        "disk={:.2}MB/8192MB|raw={:.2}MB|ratio={:.2}x|entries={}|web={}|coder={}|thoughts={}|cycles={}|evict={}|packs={}|web_saved={}|q_hits={}",
        disk_mb, raw_mb, comp_ratio, st.entries.len(), web_entries, coder_entries,
        thought_entries, st.evolve_cycles, st.evictions_total, packs, web_saved, index_hits
    );
    NeuralDbSummary {
        exists: ndb_index_path(ws).is_file() || backup_sibling_path(&ndb_index_path(ws)).is_file(),
        entries: st.entries.len(),
        web_entries,
        coder_entries,
        thought_entries,
        disk_bytes,
        raw_bytes,
        comp_ratio,
        evolve_cycles: st.evolve_cycles,
        evictions_total: st.evictions_total,
        web_bytes_fetched: st.web_bytes_fetched,
        packs,
        web_saved,
        index_hits,
        compact_line,
    }
}

pub fn ndb_summarize(ws: &Path) -> NeuralDbSummary {
    let st = ndb_load_or_init(ws);
    ndb_summarize_from_state(ws, &st)
}

#[cfg(test)]
mod tests {
    use super::*;

    static NDB_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn ndb_compresses_dedups_recalls_recovers_and_enforces_budget() {
        let _g = NDB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("stackc_ndb_t_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = ndb_load_or_init(&dir);

        let rust_body = "Rust enforces ownership and borrowing at compile time without a garbage collector. \
                         pub fn solve_sat(cnf: &[i32]) -> Result<bool, String> { Ok(!cnf.is_empty()) } ".repeat(6);
        assert!(ndb_ingest_record(
            &dir, &mut st, NeuralDbCategory::UltraCoderAgent, NeuralDbSource::WebWiki,
            "Rust borrow checker", &rust_body, false, true
        ));
        // Exact duplicate rejected
        assert!(!ndb_ingest_record(
            &dir, &mut st, NeuralDbCategory::UltraCoderAgent, NeuralDbSource::WebWiki,
            "Rust borrow checker", &rust_body, false, true
        ));
        let html_body = "<!DOCTYPE html><html><head><title>Canvas Synth</title><style>body{background:#111;color:#fff;}</style></head>\
                         <body><canvas id=\"c\"></canvas><script>const c=document.getElementById('c');addEventListener('resize',()=>{});</script></body></html>".repeat(3);
        assert!(ndb_ingest_record(
            &dir, &mut st, NeuralDbCategory::WebHtmlAppCraft, NeuralDbSource::HtmlForge,
            "HTML5 Canvas Synth", &html_body, true, true
        ));
        ndb_save_index(&dir, &mut st).unwrap();
        // Second save creates .bak sibling of the previous valid primary before overwrite.
        st.evolve_cycles = 1;
        ndb_save_index(&dir, &mut st).unwrap();

        let sum = ndb_summarize(&dir);
        assert_eq!(sum.entries, 2);
        assert!(sum.raw_bytes > sum.disk_bytes, "expected compression: raw={} disk={}", sum.raw_bytes, sum.disk_bytes);

        let hits = ndb_retrieve_neural(&dir, "Rust ownership solve_sat", None, 2);
        assert!(!hits.is_empty());
        assert!(hits[0].title.contains("Rust"), "top={:?}", hits[0].title);

        // Simulate primary index corruption -> recover from .bak
        fs::write(ndb_index_path(&dir), b"CORRUPT").unwrap();
        let rec = ndb_load_or_init(&dir);
        assert!(rec.used_backup && rec.entries.len() == 2);

        // Budget compaction removes non-anchor entry while keeping anchor
        let mut st_c = ndb_load_or_init(&dir);
        let evicted = ndb_compact_to_budget(&dir, &mut st_c, 64);
        assert_eq!(evicted, 1);
        assert_eq!(st_c.entries.len(), 1);
        assert!((st_c.entries[0].flags & NDB_FLAG_ANCHOR) != 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ndb_hot_cache_web_complement_and_reasoning_bundle() {
        let _g = NDB_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(NEURAL_DB_MAX_BYTES, 8 * 1024 * 1024 * 1024);
        let dir = std::env::temp_dir().join(format!("stackc_ndb_web_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut st = ndb_load_or_init(&dir);
        let b1 = "Rust borrow checker ownership lifetimes prevent data races and use after free at compile time. ".repeat(5);
        let b2 = "Rust ownership borrowing lifetimes move semantics and traits guarantee memory safety without garbage collection. ".repeat(5);
        assert!(ndb_ingest_record(&dir, &mut st, NeuralDbCategory::UltraCoderAgent, NeuralDbSource::WebWiki, "Rust ownership guide", &b1, true, true));
        assert!(ndb_ingest_record(&dir, &mut st, NeuralDbCategory::EncoderSatProof, NeuralDbSource::CodebaseLocal, "Rust lifetimes proof", &b2, true, true));
        ndb_save_index(&dir, &mut st).unwrap();

        // Warm SoA cache + LRU body cache hit on second call
        let h1 = ndb_retrieve_neural(&dir, "Rust ownership lifetimes borrow", None, 2);
        let h2 = ndb_retrieve_neural(&dir, "Rust ownership lifetimes borrow", None, 2);
        assert!(!h1.is_empty() && h1.len() == h2.len());
        let sum = ndb_summarize(&dir);
        assert!(sum.compact_line.contains("/8192MB"));
        assert!(sum.index_hits >= 1);

        // Strong local hits short-circuit live HTTP cleanly and persist telemetry across reads
        let wc = ndb_complement_web_search(&dir, "test", "Rust ownership borrow lifetimes", false, 4);
        assert!(wc.local_hits >= 2 && wc.skipped_live_web);
        let tel_disk = ndb_load_telemetry(&dir);
        assert!(tel_disk.web_saved >= 1, "expected persisted web_saved >= 1, got {}", tel_disk.web_saved);
        let rb = ndb_collect_reasoning_bundle(&dir, "Rust ownership borrow lifetimes", false);
        assert!(!rb.items.is_empty() && rb.consensus_glome64.iter().all(|v| v.is_finite()));
        assert!(rb.prompt_block.contains("8GB-DB:"));

        // Zero-copy Arc cache hit returns identical pointer
        let a1 = ndb_load_cached_soa(&dir);
        let a2 = ndb_load_cached_soa(&dir);
        assert!(Arc::ptr_eq(&a1, &a2));
        let known_id = a1.entries[0].id;
        assert!(ndb_may_contain_id(&dir, known_id));
        assert!(!ndb_may_contain_id(&dir, 0xDEAD_BEEF_CAFE_BABEu64));

        // Repack optimal works cleanly without dropping records
        let mut st_rep = ndb_load_or_init(&dir);
        let rep = ndb_repack_optimal(&dir, &mut st_rep);
        assert!(rep.is_ok());
        assert_eq!(st_rep.entries.len(), 2);

        // Best-of-3 codec roundtrip sanity
        let txt = "Asymmetric numeral systems rANS entropy coding and LZ77 sliding window compression for neuralized database packs.";
        for codec in [0u8, 1u8, 2u8, 3u8] {
            let encoded = match codec {
                1 => ptz_lz2_encode(txt.as_bytes(), 2),
                2 => ptz_o1rans_encode(txt.as_bytes()).unwrap_or_else(|| txt.as_bytes().to_vec()),
                3 => ptz_crans_encode(txt.as_bytes()),
                _ => txt.as_bytes().to_vec(),
            };
            let actual_codec = if codec == 2 && encoded == txt.as_bytes() { 0 } else { codec };
            let dec = ndb_decompress_payload(actual_codec, &encoded, txt.len()).unwrap();
            assert_eq!(String::from_utf8_lossy(&dec), txt);
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
