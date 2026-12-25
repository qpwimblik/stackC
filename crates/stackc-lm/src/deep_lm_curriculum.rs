//! Curated Learning Materials, Verified SOTA AI Research, Our Own `stackC`
//! Engineering Breakthroughs, and Optimal Deep-Calc Internet-Linking Playbook.
//!
//! Pure Rust `std` leaf module (`fan_out = 1` -> `deep_io`, `cycles = 0`, zero `.unwrap()`).
//! Supplies 28 high-density anchor `LearningPack` shards across the 4 LM4 domains
//! (`qwen_reason`, `rwkv_reason`, `sc_mgmt`, `harness_evo`) and writes the live
//! `DEEP_CALC_LEARNING_MATERIALS.txt` handbook in the workspace and `sae_lib`.

use std::fs;
use std::path::Path;

use stackc::deep_io::{
    format_utc_datetime, now_secs, resolve_sae_lib_dir_for_digest, write_atomic_str,
};

pub const LEARNING_MATERIALS_FILE: &str = "DEEP_CALC_LEARNING_MATERIALS.txt";

#[derive(Clone, Copy, Debug)]
pub struct LearningPack {
    pub id: &'static str,
    pub domain: &'static str,
    pub title: &'static str,
    pub urls: &'static [&'static str],
    pub content: &'static str,
}

pub const CURATED_LEARNING_PACKS: [LearningPack; 35] = [
    // =========================================================================
    // Domain 0: qwen_reason (Planning, Static Analysis, SIMD & Analytic Geometry)
    // =========================================================================
    LearningPack {
        id: "qwen_01_analytic_splines_cloth_drape",
        domain: "qwen_reason",
        title: "Analytic T-Spline Ray Casting & Azimuthal Newton Convergence",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:NURBS+ray+tracing+Newton",
            "https://api.crossref.org/works?query=T-spline+analytic+surface+intersection&mailto=stackc-research@users.noreply.github.com",
            "https://en.wikipedia.org/api/rest_v1/page/summary/T-spline",
        ],
        content: "CURATED SOTA + STACKC PROOF (qwen_reason): In closed-form ray-to-RevolutionLathe intersection (`src/hf_tspline_analytic.rs`), omitting the azimuthal derivative `-rm * d_az_dth * d_th_dt` from `df_dt` causes grazing pleat crests to overshoot and step backward (`t < best_t`) out of the bounding frustum. Fix verified in `stackC`: combine exact analytic partials `(dv, dth)` with monotonic entry clamping `t >= best_t - 0.004`, smooth cone-slope fallback when `df_dt` flips sign, open hem caps for `is_cloth_drape`, and 5 Newton steps. Action: `Y:hftspline(dyn)` -> `Y:ecstatica(models)` with `zero_triangles=true, zero_ellipsoids=true, zero_raymarch=true`.",
    },
    LearningPack {
        id: "qwen_02_avx2_packet_occlusion_and_caustics",
        domain: "qwen_reason",
        title: "AVX2 8-Wide Shadow/AO, Class-5 Detail Bypass & Confocal Water Caustics",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Advanced_Vector_Extensions",
            "https://export.arxiv.org/api/query?search_query=all:AVX2+ray+packet+frustum+culling",
            "https://api.crossref.org/works?query=physically+based+caustics+subsurface+scattering&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED SOTA + STACKC PROOF (qwen_reason): Vectorized 8-wide AVX2 shadow/AO in `hf_tspline_shade.rs` + hoisted 4-wide packet culler in `hf_tspline_analytic.rs` cut scalar divergence while keeping `simd_dot_f32` exact parity (`0.00e0`). Surface-class routing in `ecstatica_engine.rs` skips 16x16 coarse interpolation on class `5` detailed parquet (`ecstatica_ray_shade.rs`), removing blurry wood-plank blocks without regressing 1280x720 frame time (`27.8-32.2ms`). In showcase scenes (`rp.showcase_env != 0`), defer volumetric haze/particulate blending until after analytic occlusion so background motes never bleed over foreground hair/limbs. Action: `Y:ecstatica(deep)`.",
    },
    LearningPack {
        id: "qwen_03_alphaevolve_map_elites_search",
        domain: "qwen_reason",
        title: "AlphaEvolve, MAP-Elites Diversity Archives & Verifier-Gated Code Synthesis",
        urls: &[
            "https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Quality-diversity_algorithm",
            "https://api.crossref.org/works?query=MAP-Elites+quality+diversity+code+optimization&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED INTERNET SOTA (qwen_reason): AlphaEvolve combines evolutionary LLM code mutations with island/MAP-Elites behavioral niches to avoid local-optima collapse on low-level kernels (XLA IR, matrix decompositions, SIMD loops) while gating every candidate behind automated verifiers. In `stackC` (`src/deep_alpha_evolve.rs` + `src/deep_ai_router.rs`), Qwen acts as the planning strategist emitting allowlisted `sc_top_runs` ops (`U:arch(scan)`, `U:deep(bug_hunt)`, `Y:ecstatica(models_profile)`) while preserving architectural DAG health `100/100`, zero `.unwrap()`, and strict module LOC ceilings (`<= 2200`).",
    },
    LearningPack {
        id: "qwen_04_cdcl_sat_and_static_bug_hunt",
        domain: "qwen_reason",
        title: "CDCL SAT Conflict Learning, LBD Glue Clauses & Safe Rust Static Analysis",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Conflict-driven_clause_learning",
            "https://export.arxiv.org/api/query?search_query=all:CDCL+SAT+clause+learning+LBD",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Static_program_analysis",
        ],
        content: "CURATED INTERNET SOTA + STACKC PROOF (qwen_reason): Modern CDCL solvers pair VSIDS/LRB branching, chronological backtracking, and Literal Block Distance (LBD <= 2) glue-clause retention. On static safety in `stackC` (`U:deep(bug_hunt)`), always guard integer shifts with `checked_shl(...).unwrap_or(max)` (preventing `u64` shift-count overflow when strikes >= 64), avoid process-global `set_current_dir` mutations inside parallel tests/daemons (pass workspace paths explicitly instead), and eliminate `.unwrap()` in non-test production code. Action: `Z:preset=rand150` + `U:deep(bug_hunt)`.",
    },
    LearningPack {
        id: "qwen_05_sc_top_runs_allowlisted_planning",
        domain: "qwen_reason",
        title: "Grounded sc_top_runs Operator Planning & Internet Research Query Design",
        urls: &[
            "https://api.crossref.org/works?query=tool+use+planning+small+language+models&mailto=stackc-research@users.noreply.github.com",
            "https://export.arxiv.org/api/query?search_query=ti:tool+AND+ti:planning+AND+ti:verification",
        ],
        content: "CURATED PLAYBOOK (qwen_reason): When planning inside `sc_top_runs_deep_calc`, ground every step in verified files (`manifest.txt`, `DEEP_CALC_ARCH_UPGRADES.txt`, `work_web_context.txt`) and emit ONLY valid batch ops (`U:arch(scan)`, `U:deep(bug_hunt)`, `U:deep(sota)`, `U:lm4(curate)`, `U:lm4(step)`, `U:lm4(merge)`, `Y:ecstatica(models)`, `Y:ecstatica(deep)`, `A:audit(all)`). For web queries, use 3-5 focused technical keywords via `api.crossref.org`, `export.arxiv.org`, `en.wikipedia.org/api/rest_v1`, and `oeis.org?fmt=json` instead of verbose natural-language sentences.",
    },
    // =========================================================================
    // Domain 1: rwkv_reason (RWKV-7 Goose, State Evolution, Quantization, O(1))
    // =========================================================================
    LearningPack {
        id: "rwkv_01_rwkv7_goose_generalized_delta_rule",
        domain: "rwkv_reason",
        title: "RWKV-7 Goose Expressive Dynamic State Evolution & Generalized Delta Rule",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=ti:RWKV-7",
            "https://api.crossref.org/works?query=RWKV+linear+attention+delta+rule&mailto=stackc-research@users.noreply.github.com",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Recurrent_neural_network",
        ],
        content: "CURATED INTERNET SOTA 2025-2026 (rwkv_reason): RWKV-7 ('Goose') replaces fixed scalar decay with vector-valued channel gating `w_t`, vector-valued in-context learning rates `a_t`, and decoupled state remove/add keys `kappa_t`. Unlike Transformer KV caches (`O(N)` memory), RWKV-7 maintains exact `O(1)` memory and constant per-token latency regardless of context length while provably recognizing all regular languages (surpassing `TC^0` limits). Directly informs our `rwkv7:3b` coworker pipeline and `O(1)` `deep_lm4_256m.rs` sparse-slot state evolution (`SparseLm256M.rec_state`).",
    },
    LearningPack {
        id: "rwkv_02_bitnet_b158_ternary_quantization",
        domain: "rwkv_reason",
        title: "BitNet b1.58 Ternary Quantization {-1, 0, +1} & CPU Cache Locality",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:BitNet+b1.58+ternary",
            "https://api.crossref.org/works?query=ternary+weights+1.58-bit+quantized+neural+network&mailto=stackc-research@users.noreply.github.com",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Quantization_(signal_processing)",
        ],
        content: "CURATED INTERNET SOTA (rwkv_reason): BitNet b1.58 constrains weights to `{-1, 0, +1}` (`log2(3) ~= 1.58` bits/weight) using absmean scaling and INT8 activations, matching FP16 perplexity at 2B+ scale while slashing memory bandwidth by ~4x-8x on CPU/AVX2 targets. In `stackC`, `deep_coworkers.rs` (32-bit ternary coworkers) and `deep_lm4_256m.rs` (`read_quantized_f32_i8` atomic checkpoints) apply symmetric quantization to maximize throughput within workstation RAM budgets.",
    },
    LearningPack {
        id: "rwkv_03_qwen_to_rwkv_distillation_and_chat_isolation",
        domain: "rwkv_reason",
        title: "Teacher-Guided Distillation & Dual-Model Chat Context Isolation",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:knowledge+distillation+recurrent+language+model",
            "https://api.crossref.org/works?query=cross-architecture+distillation+transformer+recurrent&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED SOTA + STACKC DESIGN (rwkv_reason): Distilling high-level planning structure from an attention teacher (Qwen) into a fast recurrent student (RWKV-7) works best when prompts separate actionable engineering deltas from noisy chat transcripts. In `sc_bot_chat.rs`, Qwen and RWKV maintain separate persisted conversation histories (`Clear Chat` wipes only the active tab) and ignore off-topic banter except domain insights relevant to their active work focus, keeping `O(1)` recurrent state clean and focused.",
    },
    LearningPack {
        id: "rwkv_04_rans_entropy_coding_for_model_and_sae",
        domain: "rwkv_reason",
        title: "rANS Asymmetric Numeral Systems for Compact Weights & SAE Bundles",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Asymmetric_numeral_systems",
            "https://export.arxiv.org/api/query?search_query=all:asymmetric+numeral+systems+compression",
        ],
        content: "CURATED SOTA + STACKC PROOF (rwkv_reason): Jarek Duda's rANS reaches Shannon entropy limits at Huffman-class speed by encoding symbols into a single normalized integer state `x` with branchless CDF lookup tables. `stackC` packs all 23 `.sae`/`.sai` native bundles (including `lady_dancing.sae` at 1.74x ratio) with SHA-256 manifests and rANS compression (`A:audit(all)` avg ratio ~1.87, zero stray `.exe`/`.pdb`). Keep rANS CDF renormalization monotonic and test roundtrip bit-exactness across skewed distributions.",
    },
    LearningPack {
        id: "rwkv_05_telemetry_and_memory_guard_routing",
        domain: "rwkv_reason",
        title: "Hardware-Aware SLM Routing, Live TPS Telemetry & Bounded Latency Budgets",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Speculative_decoding",
            "https://api.crossref.org/works?query=adaptive+model+routing+latency+local+LLM&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED STACKC TELEMETRY + SOTA (rwkv_reason): `deep_ai_router.rs` selects between Qwen-7B, Qwen-3B, RWKV7-3B, and instant `O(1)` `Lm4` heuristics (`deep_lm_tps.rs` tracks 4-second averaged TPS across all 3 desktop models while UI network stats poll every 0.4s via lock-free mtime-gated disk telemetry). Never exceed tight GPU/CPU memory guards during interactive EcstaticaHF rendering frames.",
    },
    // =========================================================================
    // Domain 2: sc_mgmt (Internet Linking Playbook, Architecture & Scheduling)
    // =========================================================================
    LearningPack {
        id: "sc_mgmt_01_optimal_internet_linking_playbook",
        domain: "sc_mgmt",
        title: "Optimal Deep-Calc Internet Linking Playbook (<= 2 MB/s, Free Zero-Key APIs)",
        urls: &[
            "https://api.crossref.org/works?query=hyperbolic+conic&rows=2&select=DOI,title,abstract&mailto=stackc-research@users.noreply.github.com",
            "https://export.arxiv.org/api/query?search_query=all:conic+spline+SIMD&max_results=2",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Conic_section",
            "https://oeis.org/search?q=id:A000045&fmt=json",
        ],
        content: "OPTIMAL INTERNET LINKING PLAYBOOK (sc_mgmt): Unkeyed `api.openalex.org` enforces strict 429/403 limits (unless `STACKC_OPENALEX_API_KEY` is configured), whereas free no-key Polite Pool endpoints deliver clean abstracts with minimal errors: (1) Crossref `/works?query=...&select=DOI,title,abstract&mailto=...` (50 req/s Polite Pool); (2) arXiv `/api/query?search_query=...&max_results=3` (title + full XML abstract + arxiv.org URL); (3) Wikimedia REST `/api/rest_v1/page/summary/<Canonical_Slug>` with descriptive `User-Agent`; (4) OEIS `/search?q=...&fmt=json`. Always route through `deep_net::unified_https_get` (`<= 2 MB/s` token bucket), isolate per-host 429/403 cooldowns, and unpack OpenAlex `abstract_inverted_index` by sorting `(pos, word)` pairs.",
    },
    LearningPack {
        id: "sc_mgmt_02_work_web_context_all_stream_sync",
        domain: "sc_mgmt",
        title: "Unified All-Work Internet Sync (`<= 2 MB/s`) & Domain-Specific Wiki Slugs",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Modular_programming",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Pareto_efficiency",
        ],
        content: "CURATED STACKC ARCHITECTURE (sc_mgmt): All deep-calc subsystems (`sota_research`, `lm4_corpus`, `sc_bot_chat`, `ai_router`, `alpha_evolve`, rolling work streams) share one global monotonic token bucket (`UNIFIED_NET_MAX_BYTES_PER_SEC = 2_000_000`, `16 Mbit/s`) in `src/deep_net.rs`. Pairing explicit domain search strings with canonical Wikipedia REST slugs avoids off-topic keyword collisions (such as generic phrase lists) and gives every planner grounded, URL-backed technical summaries in `target/deep_lm_vault/work_web_context.txt`.",
    },
    LearningPack {
        id: "sc_mgmt_03_pareto_opt_missions_and_work_brew",
        domain: "sc_mgmt",
        title: "Pareto Multi-Objective Scheduling, Work-Brew Leases & Power-AC Awareness",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Multi-objective_optimization",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Optimal_job_scheduling",
        ],
        content: "CURATED SOTA + STACKC OPS (sc_mgmt): Pareto frontier selection in `deep_opt_missions.rs` and `msop_planner.rs` balances latency reduction, quality score, and regression safety. Always acquire `U:work(lease,focus=...,mins=20)` before manual cargo builds or benchmarks so background daemon auto-brewing yields CPU P-cores cleanly (`foreground_build_detector_is_safe`), then release with `U:work(done)` upon completion.",
    },
    LearningPack {
        id: "sc_mgmt_04_dag_modularity_and_monolith_hygiene",
        domain: "sc_mgmt",
        title: "Cycle-Free DAG Modularity, Leaf-Sibling Splits & Zero-Unwrap Hardening",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Directed_acyclic_graph",
            "https://api.crossref.org/works?query=software+modularity+dependency+cycles&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED STACKC PROOF (sc_mgmt): `U:arch(scan)` enforces `health=100/100`, `monoliths=0` (`<= 2200` code LOC per module), `dups=0`, and `cycles=0`. When rich features (such as `lady_dancing_anatomy.rs` or `deep_lm_curriculum.rs`) grow past the ceiling, extract pure helper types/builders into a single-parent sibling module imported strictly top-down, preserving clean compile times and zero circular dependencies.",
    },
    LearningPack {
        id: "sc_mgmt_05_sae_verification_and_tray_atomic_updates",
        domain: "sc_mgmt",
        title: "SHA-256 SAE/SAI Integrity, MSI Parity & Safe Tray In-Place Update Protocol",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/SHA-2",
        ],
        content: "CURATED STACKC OPS (sc_mgmt): Always verify bundles via `A:audit(all)` (`sae_ok=23/23, sai_ok=23/23, stray_exe_pdb=0`). When updating a live running tray daemon (`sc_top_runs_deep_calc.exe`), never overwrite a file-locked `.exe` directly without staging via `--apply-update` (graceful lock release) followed by MSI parity check so `daemon=RUNNING|tray=ACTIVE|update=up_to_date` stays atomic across reboots.",
    },
    // =========================================================================
    // Domain 3: harness_evo (Deduplication, FineWeb-Edu, Fisher/TIES Merging)
    // =========================================================================
    LearningPack {
        id: "harness_01_fineweb_edu_and_cosmopedia_data_mix",
        domain: "harness_evo",
        title: "FineWeb-Edu Pedagogical Density & Cosmopedia Synthetic-to-Real Blending",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:FineWeb+datasets+filtering",
            "https://huggingface.co/datasets/HuggingFaceTB/cosmopedia",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Data_curation",
        ],
        content: "CURATED INTERNET SOTA (harness_evo): FineWeb-Edu demonstrates that filtering pre-training corpora by educational & mathematical density boosts downstream reasoning dramatically on compact 1B-7B models. Cosmopedia shows structured textbook/step-by-step explanations outperform noisy web logs when blended 50/50-70/30 with grounded real source texts (preventing model collapse from pure synthetic recursion). `deep_lm_corpus.rs` scores shards using technical keyword density, lexical diversity, structured equations/URLs, and repetitive-line penalties.",
    },
    LearningPack {
        id: "harness_02_minhash_simhash_near_deduplication",
        domain: "harness_evo",
        title: "MinHash / LSH & 64-Bit SimHash Against Vault Near-Duplicate Collapse",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/MinHash",
            "https://en.wikipedia.org/api/rest_v1/page/summary/SimHash",
            "https://api.crossref.org/works?query=MinHash+SimHash+corpus+deduplication+LLM&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED INTERNET SOTA + STACKC FIX (harness_evo): Exact SHA-256 deduplication misses documents differing only in volatile timestamps (`ts=`, `cycle=`, `upd_ts=`), which previously caused `sc_mgmt` to accumulate 240+ near-identical status snapshots in `target/deep_lm_vault/`. Fix deployed in `deep_lm_corpus.rs`: strip volatile key-value counters before fingerprinting, compute 64-bit token-shingle `simhash64`, reject shards with Hamming distance `<= 8`, enforce `<= 40%` single-domain share, and lock curated anchors (`anchor=true`).",
    },
    LearningPack {
        id: "harness_03_fisher_ewc_ties_dare_partial_merging",
        domain: "harness_evo",
        title: "Fisher Information, EWC, TIES-Merging & DARE Verified Partial Merging",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:TIES+merging+DARE+Fisher",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Fisher_information",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Elastic_weight_consolidation",
        ],
        content: "CURATED INTERNET SOTA + STACKC ENGINE (harness_evo): Naively averaging fine-tuned deltas causes catastrophic interference. TIES trims small deltas and resolves sign conflicts; DARE randomly drops and rescales sparse deltas; Fisher Information Matrix (FIM / EWC) weights parameters by sensitivity to prior anchors. `src/deep_lm4_256m.rs` ranks hot 256-dim slots by Fisher importance, sweeps `(top_k, alpha)` candidates, and rejects any merge that increases held-out validation loss or anchor forgetting loss.",
    },
    LearningPack {
        id: "harness_04_oeis_and_hyperbolic_conic_math_refs",
        domain: "harness_evo",
        title: "OEIS Exact Combinatorial Sequences & Hyper-Focal Conic Mathematical Identities",
        urls: &[
            "https://oeis.org/search?q=Catalan&fmt=json",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Conic_section",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Hyperbolic_geometry",
        ],
        content: "CURATED MATH + INTERNET REF (harness_evo): Closed-form conic polar radius `r(theta, e, f) = f / (1 + e * cos(theta))`, hyper-focal ease `asinh(f * u) / asinh(f)`, and partition-of-unity `exp(-d^2)` blending eliminate ray-marching loops (`march=0`) while preserving `pou ~ 2.22e-16` machine-precision normalization. Linking `oeis.org?fmt=json` lets `sc_top_runs_deep_calc` verify combinatorial sequence bounds, Gray/Hamiltonian permutations (`poly_swar.rs`), and entropy table recurrences cleanly online.",
    },
    LearningPack {
        id: "harness_05_power_loss_resilience_atomic_bak_protocol",
        domain: "harness_evo",
        title: "Power-Loss Atomic Durability (.tmp + .bak + FNV-64) & Zero-Loss Checkpoints",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Write-ahead_logging",
        ],
        content: "CURATED STACKC PROOF (harness_evo): Both `deep_lm_corpus.rs` (`manifest.txt` + `.bak`) and `deep_lm4_256m.rs` (`lm4_256m.bin` + FNV-64 checksum + `.bak`) write temp `.tmp.<pid>` artifacts, atomically rename, retain verified backup siblings, and sweep orphan `.tmp.` files on startup (`cleanup_vault_tmp_files`). Verified via unit tests simulating mid-write truncation so long-running AC-idle continual learning survives hard resets at zero data loss.",
    },
    LearningPack {
        id: "qwen_06_4d_glome_conic_simd_packets",
        domain: "qwen_reason",
        title: "4D Glome S^3 Conformal Lift, Hopf S^2 Fiber & 4-Wide Bounding Cone Packets",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/3-sphere",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Hopf_fibration",
            "https://export.arxiv.org/api/query?search_query=all:ray+cone+bounding+SIMD",
        ],
        content: "CURATED SOTA + STACKC PROOF (qwen_reason): Inverse-stereographic lifting `R^3 -> S^3` (`hf_4d_glome_lift_4x_f32`) maps 4 shading points simultaneously onto unit hypersphere `|q|^2 = 1` with zero `sqrt`/`ln`, feeding geodesic wrap and Hopf `pi: S^3 -> S^2` iridescence. Pairing `ray_bounding_cone_reject_4wide` ahead of scalar `RevolutionLathe` Newton refinement inside `eval_tile_tspline_row4_lanes` eliminates miss lanes before meridian evaluations (`Y:conic_opt(all)` + `U:sweep(hyperfocal)`).",
    },
    LearningPack {
        id: "rwkv_06_contrastive_fisher_ewc_replay",
        domain: "rwkv_reason",
        title: "Contrastive Fisher EWC Slot Ranking & Anchor Experience Replay",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:experience+replay+continual+learning+EWC",
            "https://api.crossref.org/works?query=experience+replay+elastic+weight+consolidation&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED INTERNET SOTA + STACKC ENGINE (rwkv_reason): Continual recurrent O(1) adaptation avoids representation drift by pairing fast input-modulated RWKV-7 delta state evolution (`rwkv7_delta_state_step`) with small-alpha anchor experience replay and contrastive Fisher ranking `F_train * ||delta|| / (1 + k * F_main)`. High-Fisher anchor slots in `Main` resist overwriting while plastic slots absorb fresh domain patterns cleanly.",
    },
    LearningPack {
        id: "sc_mgmt_06_daily_chores_and_proof_ledger",
        domain: "sc_mgmt",
        title: "Daily AI Chores Synthesis & 12-Gate Proof Ledger Verification",
        urls: &[
            "https://api.crossref.org/works?query=continuous+verification+software+health+gates&mailto=stackc-research@users.noreply.github.com",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Continuous_verification",
        ],
        content: "CURATED STACKC OPS (sc_mgmt): `deep_daily_chores.rs` synthesizes 8 daily telemetry-grounded engineering prompts (`Chores [7]` tab in Deep Calc UI + `U:deep(chores)`). Pair `U:arch(scan)` (`100/100`), `U:deep(bug_hunt)` (`open=0`), `A:audit(all)` (`23/23`), `Y:sync_audit(all)` (`23/23`), and `U:deep(proof)` (`12/12`) to keep every optimization regression-proof end-to-end.",
    },
    LearningPack {
        id: "harness_06_qwen_rwkv_merge_gating_and_anchor_stability",
        domain: "harness_evo",
        title: "Qwen/RWKV Merge Guidance, Joint Val+Anchor Objective & Feature Caching",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:fisher+weighted+model+merging+sparse",
            "https://api.crossref.org/works?query=continual+learning+forgetting+anchor+loss&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED SOTA + STACKC PROOF (harness_evo): In `deep_lm4_256m.rs`, caching encoded sample features across the `(alpha, top_k)` sweep cuts merge evaluation overhead while testing finer small-alpha sparse slices `(0.06..0.24)` alongside full slices and selecting the merge minimizing joint validation + anchor loss (`v_after + 0.85 * a_after`). Guided by Qwen `MERGE:` suggestions and RWKV distilled shards, partial merging lowers anchor loss monotonically.",
    },
    LearningPack {
        id: "qwen_07_s3_glome_conformal_vision_and_ecstatica_simd",
        domain: "qwen_reason",
        title: "4-Wide SIMD S^3 Glome Conformal Vision & EcstaticaHF Cone Culling",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/Stereographic_projection",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Foveated_imaging",
            "https://export.arxiv.org/api/query?search_query=all:foveated+rendering+SIMD+ray+tracing",
        ],
        content: "CURATED SOTA + STACKC ENGINE (qwen_reason): `src/hf_vision.rs` maps 4 foveal grid cells simultaneously onto the 4D Glome `S^3` via `hf_4d_glome_lift_4x_f32` (`|q|^2 = 1`, zero `sqrt`/`ln`), coupling `asinh` dual-pole retinotopy and Hamiltonian `Poly4` Snake serialization with `hyperfocal_simd_ecstatica_opt` (`eval_tile_tspline_row4` 4-wide & single-lane `ray_bounding_cone_reject` culling inside `src/hf_tspline_analytic.rs`).",
    },
    LearningPack {
        id: "harness_07_baltrit64_vision_oracle_lm4_experiments",
        domain: "harness_evo",
        title: "BalTrit64 Visual POPCNT Oracles & LM4_256M Vision-Conditioned Evolution",
        urls: &[
            "https://export.arxiv.org/api/query?search_query=all:binary+neural+network+vision+descriptor",
            "https://api.crossref.org/works?query=perceptual+hash+hamming+distance+image+quality&mailto=stackc-research@users.noreply.github.com",
        ],
        content: "CURATED STACKC PROOF (harness_evo): `Y:hfvision(glome_impact)` benchmarks the `S^3` glome visual fitness delta across `SteamingTeapot`, `MaleUpperBody`, and `OrganicFractalTree`, while 128-bit `BalTrit64` POPCNT seam residuals + `LM4_256M` CUDA/CPU Fisher-TIES shards steer `evo_hf_vision_optics` and `evo_ecstatica_real_gfx_phys` with `open=0` bugs and `100/100` arch DAG health.",
    },
    LearningPack {
        id: "sc_mgmt_07_hf_ecstatica_simd_demo_assets",
        domain: "sc_mgmt",
        title: "Interactive EcstaticaHF SIMD + S^3 Glome Vision Showcase Demo Assets",
        urls: &[
            "https://en.wikipedia.org/api/rest_v1/page/summary/T-spline",
            "https://en.wikipedia.org/api/rest_v1/page/summary/Foveated_imaging",
        ],
        content: "CURATED DEMO ASSETS (sc_mgmt): `hf_ecstatica_simd_demo.sae` (`src/hf_simd_demo.rs` + `src/bin/hf_ecstatica_simd_demo.rs`) showcases `hyperfocal_simd_ecstatica_opt` interactively across 3 pure-analytic T-spline models (`SteamingTeapot`, `MaleUpperBody`, `OrganicFractalTree`), 4 real-time overlays (`NORMAL`, `FOVEA` dual-pole `asinh`, `GLOME S3` 8x8 `BalTrit64` + `seam_trit64` matrices, `CONE` 4-wide/1-lane bounds telemetry), a live Baseline vs Tuned `S^3` genome toggle, and automated CLI oracles (`--smoke`, `--bench`, `--ai-cmd ui_test`, `--render-bmp`).",
    },
    LearningPack {
        id: "rwkv_07_inkling2_mini_looped_moe_and_baltrit_early_exit",
        domain: "rwkv_reason",
        title: "Inkling 2 Mini Looped-MoE Architecture & BalTrit64 Early-Exit Convergence",
        urls: &[
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
            "https://ollama.com/library/inkling-2-mini",
        ],
        content: "CURATED SOTA + STACKC ENGINE (rwkv_reason): Thinking Machines Lab's Inkling 2 Mini (26.4B total / ~3.4B-5.4B active MoE, 24 physical layers looped 3x = 48 logical layers, controllable reasoning effort) is integrated into `deep_ai_router.rs` (`CoopInklingLooped` with strict 16GB RAM + 6GB RTX 4050 hybrid OOM protection) and mirrored inside `deep_lm4_256m.rs` (`forward_looped_from_features`: weight-shared 1..3x looped refinement, sparse Top-8/16 head gating, `S^3` conformal stabilization, and `BalTrit64` POPCNT early exit).",
    },
    LearningPack {
        id: "harness_08_adaptive_s3_vision_and_lm4_looped_experiments",
        domain: "harness_evo",
        title: "2025/2026 Foveated ViT, Spherical Conformal Vision, Ternary VLM & LM4 Looped-MoE",
        urls: &[
            "https://en.wikipedia.org/wiki/Foveated_imaging",
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
        ],
        content: "CURATED SOTA VISION + LM4 EXPERIMENTS (harness_evo): Combines gaze-contingent Foveated ViTs (asinh retinotopy), spherical conformal descriptors (`hf_4d_glome_lift_4x_f32` + `adaptive_s3_deadzone` tightening deadzone on high-frequency foliage via equatorial |w| density), and 1.58-bit ternary vision (`BitMedViT`/Ternary Bonsai + `BalTrit64`). Live `U:lm4(vision_exp)` conditions all 4 Main 256MiB LMs across EcstaticaHF probes under text O(1), vision O(1), and 2x/3x Inkling-style looped-MoE refinement.",
    },
    LearningPack {
        id: "qwen_08_hypersat_omega_4stage_maxsat_cuda",
        domain: "qwen_reason",
        title: "HyperSAT-OMEGA 4-Stage Stack: GF(2) XOR, CUDA SLS, Portfolio, BreakID-Lite & RC2 MaxSAT",
        urls: &[
            "https://en.wikipedia.org/wiki/Conflict-driven_clause_learning",
            "https://en.wikipedia.org/wiki/Maximum_satisfiability_problem",
        ],
        content: "CURATED SOLVER ARCHITECTURE (qwen_reason): `selfhost/hypersat_runtime.rs` combines GF(2) Gauss-Jordan XOR elimination, 64-bit bloom SSR, vivification, Focused/Stable VMTF alternation, incremental `solve_with_assumptions` + UNSAT cores, and certified DRAT/RUP proof verification. `sat_bitparallel.rs` runs AVX2 256-wide `ProbSat256` and an RTX 4050 CUDA PTX `sm_80` 1,024-walker kernel; `sat_portfolio.rs` coordinates 4 clause-sharing workers; `sat_maxsat_ext.rs` adds Sinz + GTE totalizer cardinality, BreakID-Lite (PHP-10 UNSAT in <0.1ms, 0 conflicts), 0-1 Pseudo-Boolean cutting planes, hybrid RC2 MaxSAT, a linear-time `LRAT` proof verifier, and exact RC2 shared-DAG `deep_egraph` extraction.",
    },
    LearningPack {
        id: "sc_mgmt_08_hyperwin_stream4k60_sniffnet_watch",
        domain: "sc_mgmt",
        title: "HyperWin Governor 4K60 Video Upscaling & Real-Time Sniffnet Network Watch",
        urls: &[
            "https://en.wikipedia.org/wiki/Video_scaling",
            "https://en.wikipedia.org/wiki/Domain_Name_System",
        ],
        content: "CURATED PLATFORM SUBSYSTEM (sc_mgmt): `hyperwin_stream4k60.rs` delivers 1080p->4K60 fused NV12 CUDA SR, universal 24/25/30/50/60->60fps cadence locking, and an `RlsLinUcb<8>` + `HyperSAT` 12ms budget governor using deterministic `step_with_watch`. `hyperwin_sniffnet_watch.rs` and `apps/hyperwin_sniffnet` monitor DNS/jitter/suspicious endpoints with a 1024-bit `SwarIpBloom`, SWAR21 Pareto DNS Doctor, and HyperSAT Firewall Guard.",
    },
    LearningPack {
        id: "harness_09_confocal_caustics_pbr_and_tspline_slender",
        domain: "harness_evo",
        title: "Confocal Fold-Pair Caustics PBR Shading & Kind-Aware T-Spline Tile Optimization",
        urls: &[
            "https://arxiv.org/abs/2612.24039",
            "https://en.wikipedia.org/wiki/Caustic_(optics)",
        ],
        content: "CURATED SOTA RENDERING (harness_evo): `src/ecstatica_env.rs` adds `hf_confocal_caustics_pbr_term` (bounded `[0, 0.36]` dual-pole `e<1` elliptic / `e~1` parabolic fold-pair resonance on clearcoat and translucent surfaces) integrated into `eval_hyperfocal_pbr_with_lut`. Paired with kind-aware slender T-spline tile splitting in `src/ecstatica_tspline_pass.rs`, Dancing Lady 2.0 renders solid candelabras at ~82 FPS with sub-millisecond max tile latency.",
    },
    LearningPack {
        id: "harness_10_m14_math_algebra_pga3d_egraph_linalg",
        domain: "harness_evo",
        title: "M1-M4 Math Core: Barrett rANS, PGA3D, E-Graph 2.0 Certified Superopt & UDU^T LinAlg",
        urls: &[
            "https://en.wikipedia.org/wiki/Geometric_algebra",
            "https://en.wikipedia.org/wiki/Number-theoretic_transform",
        ],
        content: "CURATED MATH & ALGORITHMIC OPTIMALITY (harness_evo): `src/hf_algebra_core.rs` provides division-free `BarrettDivU32` reciprocals across all rANS encoders (`PZR1`/`PZR2`/`CRN1`/`O1R1`/`SRN1`), exact Goldilocks-prime NTT, AVX2 `vpshufb` `GF(2^8)` Reed-Solomon MDS, `64x8` bit-plane transpose, packed-byte `Poly4` Snake codec, and Tropical Min-Plus GEMM/APSP. `src/hf_pga3d.rs` adds 32-byte aligned `PgaMotor3D` (`ScLERP`), Plucker rays, 8-wide branch-free projective conic quadrics, and sound Affine Arithmetic culling. `src/deep_egraph_opt.rs` certifies 72+ rule E-Graph rewrites via Goldilocks Schwartz-Zippel & `HyperSAT` Tseitin miters inside `optimizer_loop_opt.rs`, `deep_neuro_foundry.rs`, and `U:egraph(cert=...)`. `src/hf_linalg_ext.rs` + `src/deep_neuro_math.rs` deliver mixed-precision `f32`/`f64` IR-LU, Cholesky/QR/SVD/PCG, Cholesky CMA-ES, exact 3D Hypervolume, and unconditionally SPD Bierman-Thornton `UDU^T` `RlsLinUcb` across all 15+ workspace controllers.",
    },
    LearningPack {
        id: "sc_mgmt_09_aaa_rt_dlss45_render_ultra_12stages",
        domain: "sc_mgmt",
        title: "AAA RT-1..4, DLSS 4/4.5 Optimality & Render-Graph Aliasing 12-Stage Stack",
        urls: &[
            "https://en.wikipedia.org/wiki/Ray_tracing_(graphics)",
            "https://en.wikipedia.org/wiki/Deep_Learning_Super_Sampling",
        ],
        content: "CURATED TRIPLE-A GRAPHICS OPTIMIZATION (sc_mgmt): Native zero-injection `nvapi64.dll` DRS (`hyperwin_nvapi_rt.rs`) enables DLSS 4/4.5 Transformer overrides (`K`/`M`/`L` + `0x10E4_1DF5` custom scale + exact `log2(s)` mipmap LOD bias + Allow Negative LOD Bias + 16x AF + Unlimited Shader Cache `0x00AC_8497=0xFFFFFFFF`). `hyperwin_rt_aaa.rs` & `hyperwin_dlss_opt.rs` solve 6GB VRAM budgets via regret-weighted `HyperSAT` RC2 MaxSAT (`5410/5501 MiB`, `Q=543`), exact 3D Pareto Hypervolume (`+68.5%` 1080p144, `+97.5%` 4K60 TV), `0.030 ms` S^3 HUD-locked firefly-safe post-RT clarity (`diff=0 u8`), and zero-halo clarity (`0.00%` vs `5.71%` NIS). `hyperwin_aaa_render.rs` adds `ChromaSAT` P/E-core thread coloring (`conf=0`) & `Cholesky CMA-ES` p99 variance pacing (`-44.7%`). `hf_rt_ultra.rs`, `hf_hypertsr_v2.rs` & `hf_aaa_render_ultra.rs` deliver `32B` `PgaMotor3D` BLAS (`113.5x`), Plucker+Morton-23 ray sort (`2.18x`), sound `AffineF32`/Hi-Z culling (`74.6%`), `64x8`+Barrett `PZR2` (`4.42x`), `ChromaSAT`+`Tropical` `50.0%` RG VRAM aliasing, certified E-Graph 2.0 shaders, and live RTX 4050 CUDA kernels (`30.6 GRays/s` analytic caustics, `0.106 ms` HyperTSR 2.0, `0.053 ms` VisBuf64 AgX, all `diff=0 u8`).",
    },
    LearningPack {
        id: "sc_mgmt_10_nvidia_fg_ultra_cuda_graph_4stages",
        domain: "sc_mgmt",
        title: "NVIDIA Frame Generation Ultra (FG-1..4) & Persistent CUDA Graph Unification",
        urls: &[
            "https://en.wikipedia.org/wiki/Motion_interpolation",
            "https://en.wikipedia.org/wiki/Optical_flow",
        ],
        content: "CURATED FRAME GENERATION & CUDA GRAPH STACK (sc_mgmt): `hf_fg_ultra.rs` implements FG-2A/3/4 with `PGA3D` 3-frame curved/screw-motion trajectories (`1.29->0.35 px`, `-72.8%`), `BalTrit64` 3-frame static-HUD lock (`99.3%`, pixel-exact) + cut/whip-pan bypass, certified E-Graph 2.0 polynomial superopt (`23->10`), `Tropical Min-Plus` half-period pacing (`5.49->0.48 ms` jitter, `-91.3%`), depth-ordered background disocclusion fill, linear-light blend, and a 2-kernel persistent CUDA Graph (`0.031 ms`, `32k FPS`, `diff=0 u8`). `CudaMiniRuntime::benchmark_single_kernel_graph_ms` unifies persistent CUDA Graphs across RT-4, DLSS-4, GR-4, and FG-4. `hyperwin_fg_ultra.rs` + `hyperwin_nvapi_rt.rs` enforce live NGX DLSS-G `v20318480` + Preset Latest (`0x10E4_1DF1=0x00FFFFFF`) + FRL V3 (`0x1083_5002`), audit installed UE5 Streamline games, solve 6GB VRAM FG operating points via `HyperSAT` + 3D Hypervolume (`+104.1%` 1080p144, `+168.9%` 4K60 TV), and pace Reflex headroom via `Cholesky CMA-ES` + `UDU^T` (`-47.9%` p99, `-10.6 ms` latency).",
    },
];

fn wrap_handbook_line(prefix: &str, text: &str, col_max: usize) -> Vec<String> {
    let indent = " ".repeat(prefix.chars().count());
    let limit = col_max.max(prefix.chars().count() + 18);
    let mut out = Vec::new();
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
            out.push(cur);
            cur = format!("{}{}", indent, w);
            cur_len = indent.chars().count() + wl;
        }
    }
    if first || !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// Writes the human- and AI-readable `DEEP_CALC_LEARNING_MATERIALS.txt` handbook into
/// `ws` (and mirrors it to `%USERPROFILE%\sae_lib` when present).
pub fn export_learning_materials_handbook(
    ws: &Path,
    sae_lib_override: Option<&Path>,
    shard_count: usize,
    net_bytes_fetched: u64,
) -> Result<(String, usize), String> {
    let ts = now_secs();
    let utc = format_utc_datetime(ts);
    let mut lines: Vec<String> = Vec::with_capacity(140);
    lines.push("============================================================================".into());
    lines.push(format!(
        "DEEP CALC LEARNING MATERIALS & INTERNET RESEARCH HANDBOOK | Updated: {}",
        utc
    ));
    lines.push(format!(
        "CuratedAnchorPacks: {} | LiveVaultShards: {} | NetCap: <= 2.00 MB/s (16 Mbit/s) | WebRX_KB: {}",
        CURATED_LEARNING_PACKS.len(),
        shard_count,
        net_bytes_fetched / 1024
    ));
    lines.push("============================================================================".into());
    lines.push(String::new());
    lines.push("[0] OPTIMAL DEEP-CALC INTERNET ENDPOINTS (FREE / POLITE POOL)".into());
    lines.push("  * Crossref Polite Pool : https://api.crossref.org/works?query=<q>&rows=3&select=DOI,title,abstract&mailto=stackc-research@users.noreply.github.com".into());
    lines.push("  * arXiv Atom API       : https://export.arxiv.org/api/query?search_query=all:<q>&sortBy=relevance&max_results=3".into());
    lines.push("  * Wikipedia REST API   : https://en.wikipedia.org/api/rest_v1/page/summary/<Canonical_Slug>".into());
    lines.push("  * OEIS Math Sequences  : https://oeis.org/search?q=<q>&fmt=json".into());
    lines.push("  * OpenAlex (with key)  : https://api.openalex.org/works?search=<q>&select=id,display_name,abstract_inverted_index&api_key=$STACKC_OPENALEX_API_KEY".into());
    lines.push("  * Live Caches          : target/deep_lm_vault/manifest.txt | work_web_context.txt | DEEP_CALC_SOTA_RESEARCH_LOG.txt".into());
    lines.push(String::new());

    for dom in ["qwen_reason", "rwkv_reason", "sc_mgmt", "harness_evo"] {
        lines.push(format!("[DOMAIN: {}]", dom));
        for pk in CURATED_LEARNING_PACKS.iter().filter(|p| p.domain == dom) {
            lines.push(format!("  ## {} — {}", pk.title, pk.id));
            lines.extend(wrap_handbook_line("     ", pk.content, 88));
            for u in pk.urls {
                lines.push(format!("     URL: {}", u));
            }
        }
        lines.push(String::new());
    }

    let payload = lines.join("\r\n") + "\r\n";
    let ws_out = ws.join(LEARNING_MATERIALS_FILE);
    write_atomic_str(&ws_out, &payload)?;

    let sae_lib_dir = match sae_lib_override {
        Some(dir) => Some(dir.to_path_buf()),
        None => {
            let is_real_ws =
                ws.join("Cargo.toml").is_file() && ws.join("src").join("lib.rs").is_file();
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
    if let Some(dir) = sae_lib_dir {
        fs::create_dir_all(&dir).map_err(|e| format!("lm_handbook_mkdir:{}", e))?;
        let dest = dir.join(LEARNING_MATERIALS_FILE);
        write_atomic_str(&dest, &payload)?;
    }

    Ok((ws_out.to_string_lossy().into_owned(), payload.len()))
}
