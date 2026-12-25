//! Daily AI Chores Prompt Generator (`DEEP_CALC_DAILY_CHORES.txt`, format `DCH1`).
//!
//! Each UTC day (or on explicit refresh), synthesizes **8 concrete, copy-ready high-leverage
//! work prompts** for the user to hand to their coding assistant, grounded in live workspace
//! telemetry across `EcstaticaHF`, `4+4x256M O(1) LMs`, `8x16M Brains`, `MSOP`, `Neural Pipe`,
//! `SOTA Research`, `Arch/Bug Audits`, and `SAE/SAI` apps. Uses local Inkling 2 Mini + RWKV AI when
//! available and falls back cleanly to live-telemetry architectural synthesis.
//!
//! Pure Rust `std`, zero `.unwrap()` in non-test code, cycle-free DAG leaf.

use std::fs;
use std::path::Path;

use stackc_lm::deep_alpha_evolve_tools::{
    is_inkling_model_name, probe_desktop_ai, query_desktop_ai_opt, query_rwkv_assist_brief_hw,
};
use crate::deep_docs_facade::deep_hf_conic_research::read_hf_conic_summary;
use crate::deep_docs_facade::deep_io::{
    now_secs, read_text_lossy, resolve_sae_lib_dir_for_digest, sanitize_field, splitmix64,
    write_atomic_str,
};
use crate::deep_docs_facade::deep_sota_research::{read_sota_research_summary, utc_day_string};
use crate::deep_facade::deep_alpha_evolve::read_alpha_evolve_summary;
use crate::deep_facade::deep_arch_audit::read_arch_audit_summary;
use crate::deep_facade::deep_brains::read_brains_summary;
use crate::deep_facade::deep_bug_hunt::read_bug_hunt_summary;
use crate::deep_facade::deep_coworkers::read_coworkers_summary;
use crate::deep_facade::deep_neural_pipe::load_or_init_neural_pipe;
use crate::deep_facade::deep_opt_missions::read_good_results_summary;
use crate::deep_facade::eccentricity_journal::load_or_seed_campaign;
use crate::deep_lm_facade::{
    deep_ai_router::{prepare_vram_for_route, select_ai_route, AiRouteTier},
    deep_rag::{
        format_neural_notes_block, format_rag_context_block, map_focus_to_rag_domain,
        pack_context_for_inkling_baltrit64,
    },
    load_or_seed_lm4, read_lm4_summary,
};

pub const DAILY_CHORES_FILE: &str = "DEEP_CALC_DAILY_CHORES.txt";
pub const DAILY_CHORE_COUNT: usize = 8;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DailyChorePrompt {
    pub id: usize,
    pub category: String,
    pub priority: String,
    pub title: String,
    pub rationale: String,
    pub prompt: String,
    pub done: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DailyChoresStore {
    pub day_utc: String,
    pub generated_ts: u64,
    pub ai_source: String,
    pub refresh_count: usize,
    pub chores: Vec<DailyChorePrompt>,
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '|' => out.push_str("\\p"),
            c => out.push(c),
        }
    }
    out
}

fn unescape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push(' '),
                Some('p') => out.push('|'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn parse_kb_kv(line: &str, key: &str) -> String {
    let pat = format!("{}=", key);
    if let Some(pos) = line.find(&pat) {
        let rest = &line[pos + pat.len()..];
        return rest
            .split(['|', ';'])
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
    }
    String::new()
}

pub fn load_daily_chores(workspace: &Path) -> DailyChoresStore {
    let path = workspace.join(DAILY_CHORES_FILE);
    let raw = read_text_lossy(&path).unwrap_or_default();
    if raw.trim().is_empty() {
        return DailyChoresStore::default();
    }
    let mut st = DailyChoresStore::default();
    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("DCH1|") {
            for seg in rest.split('|') {
                if let Some((k, v)) = seg.split_once('=') {
                    match k {
                        "day" => st.day_utc = v.trim().to_string(),
                        "ts" => st.generated_ts = v.trim().parse().unwrap_or(0),
                        "refresh" => st.refresh_count = v.trim().parse().unwrap_or(0),
                        "src" => st.ai_source = unescape_field(v.trim()),
                        _ => {}
                    }
                }
            }
        } else if let Some(rest) = t.strip_prefix("CHORE|") {
            let parts: Vec<&str> = rest.splitn(7, '|').collect();
            if parts.len() == 7 {
                st.chores.push(DailyChorePrompt {
                    id: parts[0].trim().parse().unwrap_or(st.chores.len() + 1),
                    done: parts[1].trim() == "1",
                    category: unescape_field(parts[2].trim()),
                    priority: unescape_field(parts[3].trim()),
                    title: unescape_field(parts[4].trim()),
                    rationale: unescape_field(parts[5].trim()),
                    prompt: unescape_field(parts[6].trim()),
                });
            }
        }
    }
    st
}

pub fn save_daily_chores(workspace: &Path, st: &DailyChoresStore) -> Result<(), String> {
    let mut lines = Vec::with_capacity(st.chores.len() + 2);
    lines.push(format!(
        "DCH1|ver=1|day={}|ts={}|refresh={}|count={}|src={}",
        sanitize_field(&st.day_utc),
        st.generated_ts,
        st.refresh_count,
        st.chores.len(),
        escape_field(&st.ai_source)
    ));
    for (i, c) in st.chores.iter().enumerate() {
        lines.push(format!(
            "CHORE|{}|{}|{}|{}|{}|{}|{}",
            i + 1,
            if c.done { 1 } else { 0 },
            escape_field(&c.category),
            escape_field(&c.priority),
            escape_field(&c.title),
            escape_field(&c.rationale),
            escape_field(&c.prompt)
        ));
    }
    let body = format!("{}\n", lines.join("\n"));
    let ws_path = workspace.join(DAILY_CHORES_FILE);
    write_atomic_str(&ws_path, &body)?;
    let sae_dir = resolve_sae_lib_dir_for_digest();
    if fs::create_dir_all(&sae_dir).is_ok() {
        let _ = write_atomic_str(&sae_dir.join(DAILY_CHORES_FILE), &body);
    }
    Ok(())
}

struct ChoreTelemetryCtx {
    today: String,
    day_seed: u64,
    msop_health: String,
    plan_sub: String,
    plan_id: String,
    plan_gain: String,
    plan_oracle: String,
    engine_line: String,
    sota_topic: String,
    sota_guidance: String,
    good_total: usize,
    good_new: usize,
    good_latest: String,
    lm4_line: String,
    arch_line: String,
    bug_line: String,
    brains_line: String,
    cw_line: String,
    ae_line: String,
    camp_line: String,
    conic_line: String,
    top_pipe_op: String,
    top_pipe_sub: String,
    admit_cnt: usize,
    sae_line: String,
}

fn gather_telemetry_ctx(workspace: &Path, now_s: u64, refresh_count: usize) -> ChoreTelemetryCtx {
    let today = utc_day_string(now_s);
    let mut seed_h: u64 = 0x517C_C1B7_2722_0A95 ^ (refresh_count as u64).wrapping_mul(0x9E37_79B9);
    for b in today.as_bytes() {
        seed_h = splitmix64(seed_h ^ (*b as u64));
    }

    let kb_raw = read_text_lossy(&workspace.join("DEEP_CALC_KB.txt")).unwrap_or_default();
    let mut msop_health = "98".to_string();
    let mut plan_sub = String::new();
    let mut plan_id = String::new();
    let mut plan_gain = String::new();
    let mut plan_oracle = String::new();
    let mut engine_line = "models=24ms".to_string();
    let mut sae_line = "23/23 OK".to_string();
    for line in kb_raw.lines() {
        if let Some(rest) = line.strip_prefix("MSOP|") {
            let h = parse_kb_kv(rest, "overall_health");
            if !h.is_empty() {
                msop_health = h;
            }
        } else if let Some(rest) = line.strip_prefix("ENGINE|") {
            engine_line = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("SAE|") {
            sae_line = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("PLAN|") {
            if plan_id.is_empty() {
                plan_sub = parse_kb_kv(rest, "sub");
                plan_id = parse_kb_kv(rest, "id");
                plan_gain = parse_kb_kv(rest, "gain");
                plan_oracle = parse_kb_kv(rest, "oracle");
            }
        }
    }

    let arch = read_arch_audit_summary(workspace);
    let bugs = read_bug_hunt_summary(workspace);
    let sota = read_sota_research_summary(workspace);
    let good = read_good_results_summary(workspace);
    let ae = read_alpha_evolve_summary(workspace);
    let br = read_brains_summary(workspace);
    let cw = read_coworkers_summary(workspace);
    let conic = read_hf_conic_summary(workspace);
    let lm4_st = load_or_seed_lm4(workspace);
    let lm4_sum = read_lm4_summary(workspace);
    let camp = load_or_seed_campaign(workspace);
    let pipe = load_or_init_neural_pipe(workspace);

    let active_stage = camp
        .stages
        .iter()
        .find(|s| s.status == "ACTIVE")
        .or_else(|| camp.stages.first());
    let camp_line = match active_stage {
        Some(s) => format!(
            "day={} {} ({}/{}) best={:.3} ({})",
            s.day, s.title, s.units_done, s.units_total, s.best_score, s.best_summary
        ),
        None => "4-day campaign active".to_string(),
    };
    let top_pipe = pipe.tasks.iter().find(|t| t.verdict == "ADMIT");
    let (top_pipe_op, top_pipe_sub) = match top_pipe {
        Some(t) => (t.dsl_op.clone(), t.subsystem.clone()),
        None => ("U:scan(fast)".to_string(), "msop".to_string()),
    };

    ChoreTelemetryCtx {
        today,
        day_seed: seed_h,
        msop_health,
        plan_sub,
        plan_id,
        plan_gain,
        plan_oracle,
        engine_line,
        sota_topic: if sota.last_topic.is_empty() {
            "rwkv7_goose_slm_recurrence".to_string()
        } else {
            sota.last_topic
        },
        sota_guidance: if sota.latest_guidance.is_empty() {
            "Transfer daily SOTA algorithmic gains into stackC kernels and re-benchmark.".to_string()
        } else {
            sota.latest_guidance
        },
        good_total: good.total,
        good_new: good.new_count,
        good_latest: if good.latest_line.is_empty() {
            "Opt frontier discoveries queued in DEEP_CALC_GOOD_RESULTS.txt".to_string()
        } else {
            good.latest_line
        },
        lm4_line: format!(
            "steps={} merges={}/{} val={:.3} anchor={:.3}",
            lm4_sum.train_steps,
            lm4_sum.merges_accepted,
            lm4_sum.merges_accepted + lm4_sum.merges_rejected,
            lm4_sum.mean_val_loss,
            lm4_st.mean_anchor_loss
        ),
        arch_line: format!(
            "health={}/100 open={} monoliths={} dups={} cycles={}",
            arch.arch_health, arch.open_total, arch.monolith_files, arch.dup_fn_groups, arch.cycles_detected
        ),
        bug_line: format!(
            "open={} crit_high={} fixed={} scans={}",
            bugs.open_total,
            bugs.open_critical + bugs.open_high,
            bugs.fixed_total,
            bugs.scans_total
        ),
        brains_line: format!("Elo {:.0} ({} gens)", br.elo, br.gens),
        cw_line: format!("glicko {:.0} ({} active gens)", cw.avg_glicko, cw.sum_active_gens),
        ae_line: format!(
            "Wk#{} {}/{} (+{} gains, top={})",
            ae.week_gen, ae.week_done_units, ae.week_target_units, ae.verified_gains, ae.top_track_id
        ),
        camp_line,
        conic_line: format!("err={:.5} | {}", conic.best_conic_err, conic.guidance),
        top_pipe_op,
        top_pipe_sub,
        admit_cnt: pipe.admitted_total,
        sae_line,
    }
}

fn build_telemetry_chores(ctx: &ChoreTelemetryCtx) -> Vec<DailyChorePrompt> {
    let day_tag = &ctx.today;
    let pick = (ctx.day_seed as usize) % 3;

    let chore1 = if !ctx.plan_id.is_empty() {
        DailyChorePrompt {
            id: 1,
            category: "ENGINE".to_string(),
            priority: "P0".to_string(),
            title: format!("Optimize MSOP Top Rank: {}", ctx.plan_id),
            rationale: format!("MSOP health={}; {}", ctx.msop_health, ctx.engine_line),
            prompt: format!(
                "Working deeply with sc_top_runs on [{}], implement `{}` ({}) — verify with `{}` and render 720p PNGs before & after to confirm zero visual seams.",
                ctx.plan_sub, ctx.plan_id, ctx.plan_gain, ctx.plan_oracle
            ),
            done: false,
        }
    } else {
        DailyChorePrompt {
            id: 1,
            category: "ENGINE".to_string(),
            priority: "P0".to_string(),
            title: "Profile & Shave EcstaticaHF Tile Tail Latency".to_string(),
            rationale: format!("Live engine telemetry: {}", ctx.engine_line),
            prompt: "Working deeply with sc_top_runs, profile `Y:ecstatica(models_profile)` and `Y:ecstatica(deep)`, optimize the hottest tile-tail / SIMD shading bottleneck in `src/ecstatica_tspline_pass.rs`, inspect rendered 720p PNGs, and verify speedup.".to_string(),
            done: false,
        }
    };

    let chore2 = DailyChorePrompt {
        id: 2,
        category: "RESEARCH".to_string(),
        priority: "P1".to_string(),
        title: format!("Apply Today's SOTA: {}", ctx.sota_topic),
        rationale: format!("Daily SOTA Guidance ({}): {}", day_tag, ctx.sota_guidance),
        prompt: format!(
            "Review Deep Calc's latest SOTA research finding for `{}` ({}) in DEEP_CALC_SOTA_RESEARCH_LOG.txt, implement the matching algorithmic upgrade in stackC cleanly with unit tests, and benchmark the gain via sc_top_runs.",
            ctx.sota_topic, ctx.sota_guidance
        ),
        done: false,
    };

    let chore3 = DailyChorePrompt {
        id: 3,
        category: "RESULTS".to_string(),
        priority: "P1".to_string(),
        title: format!("Harvest & Wire {} NEW Opt Findings", ctx.good_new),
        rationale: format!("{} total findings logged; latest: {}", ctx.good_total, ctx.good_latest),
        prompt: format!(
            "Audit DEEP_CALC_GOOD_RESULTS.txt via `U:results(top,12)` (especially the {} NEW discoveries like `{}`), promote proven preset constants or SIMD improvements into source, mark harvested, and run verification oracles.",
            ctx.good_new, ctx.good_latest
        ),
        done: false,
    };

    let demo_targets = [
        ("lady_dancing", "Ballet Pirouette / Viennese Waltz / Silk Ribbon Flow shaders & T-Spline drapery"),
        ("ecstatica_hf_models", "Male Upper Body anatomy, Fractal Tree canopy, & Steaming Teapot porcelain glaze"),
        ("real_garden", "Koi Pond caustics, Rose Pergola SurfaceSheet blossoms, & Maple Lantern volumetric mist"),
    ];
    let (demo_name, demo_focus) = demo_targets[pick];
    let chore4 = DailyChorePrompt {
        id: 4,
        category: "DEMO".to_string(),
        priority: "P1".to_string(),
        title: format!("Upgrade & Visually Polish `{}`", demo_name),
        rationale: format!("Pure EcstaticaHF visual frontier showcase ({})", day_tag),
        prompt: format!(
            "Audit and upgrade `{}` ({}) using pure EcstaticaHF closed-form T-Spline geometry (E:0 T:0 M:0), render 720p PNGs to visually inspect anatomy/lighting/materials, repack `{}.sae`/`.sai` synced to sae_lib, and pass smoke/ui_test/bench.",
            demo_name, demo_focus, demo_name
        ),
        done: false,
    };

    let chore5 = DailyChorePrompt {
        id: 5,
        category: "LM4".to_string(),
        priority: "P1".to_string(),
        title: "Strengthen 4+4x256M O(1) LMs & 4 GiB Vault Distillation".to_string(),
        rationale: format!("LM4 telemetry: {} | {}", ctx.lm4_line, ctx.brains_line),
        prompt: format!(
            "Inspect `crates/stackc-lm/src/deep_lm4_256m.rs` and `crates/stackc-lm/src/deep_lm_corpus.rs` (`{}`), enrich online/offline curated training packs + verified partial-merge gating with Inkling 2 Mini / RWKV assistance, and verify `U:lm4(bench)` throughput & anchor loss.",
            ctx.lm4_line
        ),
        done: false,
    };

    let chore6 = DailyChorePrompt {
        id: 6,
        category: "ARCH".to_string(),
        priority: "P2".to_string(),
        title: "Deep Architecture, Monolith Trim & Zero-Bug Sweep".to_string(),
        rationale: format!("{} | {}", ctx.arch_line, ctx.bug_line),
        prompt: format!(
            "Run `U:arch(scan)` and `U:deep(bug_hunt)` ({}; {}), trim any files nearing the 2200-LOC ceiling into clean cohesive helpers, eliminate any remaining warnings or unwrap risks, and keep all 12/12 `U:deep(proof)` gates green.",
            ctx.arch_line, ctx.bug_line
        ),
        done: false,
    };

    let solver_angles = [
        ("HyperSAT / CDCL LBD & VSIDS", "Z:preset=rand150;; C3:satbench"),
        ("Poly-Numeral SWAR Packing & AltBT Gray", "Y:poly4_opt;; Y:altbt_opt"),
        ("4D Glome & Hyper-Focal Conic Optics", "U:sweep(hyperfocal);; Y:conic_opt(all)"),
    ];
    let (s_title, s_op) = solver_angles[pick];
    let chore7 = DailyChorePrompt {
        id: 7,
        category: "SOLVER".to_string(),
        priority: "P2".to_string(),
        title: format!("Advance {} & Campaign frontier", s_title),
        rationale: format!("Campaign: {} | Conics: {}", ctx.camp_line, ctx.conic_line),
        prompt: format!(
            "Using sc_top_runs (`{}`), benchmark and optimize {} and `crates/stackc-ai/src/deep_hf_conic_research.rs` (`{}`), feed verified improvements back into campaign/AE, and run the solver unit test suite.",
            s_op, s_title, ctx.campaign_or_conic()
        ),
        done: false,
    };

    let chore8 = DailyChorePrompt {
        id: 8,
        category: "PIPE".to_string(),
        priority: "P2".to_string(),
        title: format!("Execute Top Neural Pipe & AlphaEvolve Batch ({} ADMIT)", ctx.admit_cnt),
        rationale: format!("{} | Coworkers {} | SAE {}", ctx.ae_line, ctx.cw_line, ctx.sae_line),
        prompt: format!(
            "Working deeply with sc_top_runs (`U:deep(pipe);; U:evolve(status)`), execute and upgrade the top `{}` Neural Pipe directive (`{}`), verify `A:audit(all)` + `Y:sync_audit(all)` + `U:deep(proof)` at 100%, and update `sc_top_runs_deep_calc` daemon.",
            ctx.top_pipe_sub, ctx.top_pipe_op
        ),
        done: false,
    };

    vec![chore1, chore2, chore3, chore4, chore5, chore6, chore7, chore8]
}

impl ChoreTelemetryCtx {
    fn campaign_or_conic(&self) -> &str {
        if self.camp_line.len() > 10 {
            &self.camp_line
        } else {
            &self.conic_line
        }
    }
}

/// Parses optional AI-synthesized `CHORE|<CATEGORY>|<TITLE>|<PROMPT>` lines from LLM output
/// and upgrades matching baseline chore slots without ever breaking the 8-chore contract.
pub fn apply_ai_chore_suggestions(base: &mut [DailyChorePrompt], ai_raw: &str) -> usize {
    let mut upgraded = 0usize;
    let mut slot_used = vec![false; base.len()];
    for raw_line in ai_raw.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix("CHORE|") else {
            continue;
        };
        let parts: Vec<&str> = rest.splitn(3, '|').collect();
        if parts.len() < 3 {
            continue;
        }
        let cat = sanitize_field(parts[0]).to_ascii_uppercase();
        let title = sanitize_field(parts[1]);
        let prompt = sanitize_field(parts[2]);
        if title.len() < 6 || prompt.len() < 28 {
            continue;
        }
        let target_idx = base
            .iter()
            .enumerate()
            .position(|(idx, c)| !slot_used[idx] && (cat.contains(&c.category) || c.category.contains(&cat)))
            .or_else(|| slot_used.iter().position(|&u| !u));
        let Some(idx) = target_idx else {
            break;
        };
        slot_used[idx] = true;
        if !cat.is_empty() && cat.len() <= 12 {
            base[idx].category = cat;
        }
        base[idx].title = title;
        base[idx].prompt = prompt;
        upgraded += 1;
    }
    upgraded
}

fn try_ai_enhance_chores(ws: &Path, ctx: &ChoreTelemetryCtx, chores: &mut [DailyChorePrompt]) -> String {
    let probe = probe_desktop_ai();
    if !probe.reachable {
        return "DeepCalc AI Architecture (4x256M + 8x16M + MSOP)".to_string();
    }
    let route = select_ai_route(&probe, "evolve", 9, false);
    if route.tier == AiRouteTier::NeuralLocal {
        return "DeepCalc AI Architecture (4x256M + 8x16M + MSOP)".to_string();
    }
    prepare_vram_for_route(&probe, &route);

    let summary_blob = format!(
        "Date: {}\nMSOP Health: {} | Top Plan: {} ({}) -> {}\nEngine: {}\nSOTA ({}): {}\nGood Results: {} total ({} NEW) latest: {}\nLM4 256M: {}\nArch: {} | Bugs: {}\nAE: {} | Pipe Top ({}): {}\nSAE: {}",
        ctx.today,
        ctx.msop_health,
        ctx.plan_id,
        ctx.plan_sub,
        ctx.plan_gain,
        ctx.engine_line,
        ctx.sota_topic,
        ctx.sota_guidance,
        ctx.good_total,
        ctx.good_new,
        ctx.good_latest,
        ctx.lm4_line,
        ctx.arch_line,
        ctx.bug_line,
        ctx.ae_line,
        ctx.top_pipe_sub,
        ctx.top_pipe_op,
        ctx.sae_line
    );

    let heavy_followup = matches!(
        route.tier,
        AiRouteTier::CoopRwkvQwen7 | AiRouteTier::CoopGpuCuda7 | AiRouteTier::CoopInklingLooped
    );
    let rwkv_brief = if route.assist_model.is_some() {
        query_rwkv_assist_brief_hw(
            &probe,
            &format!("Daily 8 Chores Plan {}", ctx.today),
            &summary_blob,
            160,
            25,
            heavy_followup,
            route.num_threads,
            route.num_gpu,
            route.num_batch,
            route.num_ctx.min(1536),
        )
        .ok()
    } else {
        None
    };
    let rwkv_txt = rwkv_brief
        .as_ref()
        .map(|(txt, _)| txt.clone())
        .unwrap_or_default();

    let primary_model = route.primary_model.as_str();
    if primary_model.is_empty() {
        return "DeepCalc AI Architecture (4x256M + 8x16M + MSOP)".to_string();
    }

    let rag_query = format!("{} {} {}", ctx.sota_topic, ctx.top_pipe_op, ctx.plan_sub);
    let rag_ctx = format_rag_context_block(
        ws,
        &rag_query,
        map_focus_to_rag_domain(&ctx.top_pipe_sub),
        3,
        135,
        420,
    );
    let notes_ctx = format_neural_notes_block(ws, &rag_query, None, 3, 300, false);
    let rag_block = match (rag_ctx.is_empty(), notes_ctx.is_empty()) {
        (true, true) => String::new(),
        (false, true) => format!("\n2-Stage Vault RAG (BalTrit64):\n{}", rag_ctx),
        (true, false) => format!("\nNeural Notes (<=16KB):\n{}", notes_ctx),
        (false, false) => format!(
            "\n2-Stage Vault RAG (BalTrit64):\n{}\nNeural Notes (<=16KB):\n{}",
            rag_ctx, notes_ctx
        ),
    };
    let rwkv_line = if rwkv_txt.is_empty() {
        String::new()
    } else {
        format!("RWKV Priority Brief: {}", rwkv_txt)
    };
    let ctx_block = if is_inkling_model_name(primary_model) {
        let raw_ink = format!("Role: Daily 8 Chores Plan {}\n{}{}\n{}", ctx.today, summary_blob, rag_block, rwkv_line);
        pack_context_for_inkling_baltrit64(&rag_query, &raw_ink, 1550).0
    } else {
        format!("Live Telemetry:\n{}{}\n{}", summary_blob, rag_block, rwkv_line)
    };
    let q_prompt = format!(
        "You are the Deep Calc strategist for the `stackC` Rust codebase (`sc_top_runs` / EcstaticaHF / HyperSAT / 4+4x256M LM).\n\
         Suggest 8 distinct, ultra-useful daily work prompts the human can paste to their coding assistant today ({}) to advance the codebase cleanly.\n\
         {}\n\n\
         Output 8 lines in EXACT pipe format (no numbering or markdown):\n\
         CHORE|<ENGINE|RESEARCH|RESULTS|DEMO|LM4|ARCH|SOLVER|PIPE>|<Short Title <=55 chars>|<Concrete copy-ready action prompt referencing real files or sc_top_runs commands>",
        ctx.today,
        ctx_block
    );

    let chores_timeout = if route.tier == AiRouteTier::CoopInklingLooped { 110 } else { 45 };
    if let Ok(resp) = query_desktop_ai_opt(
        primary_model,
        &q_prompt,
        420,
        chores_timeout,
        &route.keep_alive_primary,
        false,
        route.num_threads,
        route.num_gpu,
        route.num_batch,
        route.num_ctx,
    ) {
        let up = apply_ai_chore_suggestions(chores, &resp);
        if up > 0 {
            let role_lbl = if is_inkling_model_name(primary_model) { "Inkling 2M" } else { "RWKV" };
            return format!(
                "{} ({}) + {} + DeepCalc AI Architecture",
                role_lbl,
                primary_model,
                if rwkv_txt.is_empty() { "4x256M" } else { "RWKV" }
            );
        }
    }
    "DeepCalc AI Architecture (4x256M + 8x16M + MSOP)".to_string()
}

/// Ensures today's 8 daily AI chores exist for `now_s` (UTC day), regenerating on day rollover or `force`.
pub fn ensure_daily_chores(
    workspace: &Path,
    now_s: u64,
    allow_llm: bool,
    force: bool,
) -> DailyChoresStore {
    let today = utc_day_string(now_s);
    let existing = load_daily_chores(workspace);
    let already_today = existing.day_utc == today && existing.chores.len() == DAILY_CHORE_COUNT;
    let already_ai_enhanced = existing.ai_source.contains("Inkling");
    if !force && already_today && (!allow_llm || already_ai_enhanced) {
        return existing;
    }

    let next_refresh = if already_today {
        existing.refresh_count.saturating_add(1)
    } else {
        1
    };
    let ctx = gather_telemetry_ctx(workspace, now_s, next_refresh);
    let mut chores = build_telemetry_chores(&ctx);
    let ai_source = if allow_llm {
        try_ai_enhance_chores(workspace, &ctx, &mut chores)
    } else {
        "DeepCalc AI Architecture (4x256M + 8x16M + MSOP)".to_string()
    };
    chores.truncate(DAILY_CHORE_COUNT);
    for (i, c) in chores.iter_mut().enumerate() {
        c.id = i + 1;
    }

    let store = DailyChoresStore {
        day_utc: today,
        generated_ts: now_s,
        ai_source,
        refresh_count: next_refresh,
        chores,
    };
    let _ = save_daily_chores(workspace, &store);
    store
}

pub fn toggle_chore_done(workspace: &Path, idx: usize) -> DailyChoresStore {
    let mut st = ensure_daily_chores(workspace, now_secs(), false, false);
    if let Some(c) = st.chores.get_mut(idx) {
        c.done = !c.done;
        let _ = save_daily_chores(workspace, &st);
    }
    st
}

pub fn reset_chores_done(workspace: &Path) -> DailyChoresStore {
    let mut st = ensure_daily_chores(workspace, now_secs(), false, false);
    for c in &mut st.chores {
        c.done = false;
    }
    let _ = save_daily_chores(workspace, &st);
    st
}

pub fn format_all_chores_for_clipboard(st: &DailyChoresStore) -> String {
    let mut out = format!(
        "=== Deep Calc Daily AI Chores ({}) | {} ===\n\n",
        st.day_utc, st.ai_source
    );
    for (i, c) in st.chores.iter().enumerate() {
        out.push_str(&format!(
            "[{}] #{} [{}] {}\nPrompt: {}\nWhy: {}\n\n",
            if c.done { "x" } else { " " },
            i + 1,
            c.category,
            c.title,
            c.prompt,
            c.rationale
        ));
    }
    out
}

pub fn format_daily_chores_compact(st: &DailyChoresStore) -> String {
    let done = st.chores.iter().filter(|c| c.done).count();
    format!(
        "day={}|count={}|done={}|refresh={}|src={}",
        if st.day_utc.is_empty() { "pending" } else { st.day_utc.as_str() },
        st.chores.len(),
        done,
        st.refresh_count,
        st.ai_source
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daily_chores_generates_exact_8_and_persists_roundtrip() {
        let dir = std::env::temp_dir().join(format!("stackc_chores_rt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        let st = ensure_daily_chores(&dir, 1_796_840_000, false, false);
        assert_eq!(st.chores.len(), DAILY_CHORE_COUNT);
        for (i, c) in st.chores.iter().enumerate() {
            assert_eq!(c.id, i + 1);
            assert!(!c.category.is_empty());
            assert!(!c.title.is_empty());
            assert!(c.prompt.len() >= 25);
        }

        let reloaded = load_daily_chores(&dir);
        assert_eq!(reloaded.day_utc, st.day_utc);
        assert_eq!(reloaded.chores.len(), 8);
        assert_eq!(reloaded.chores[0].prompt, st.chores[0].prompt);

        let mut st_toggled = st.clone();
        if let Some(c) = st_toggled.chores.get_mut(2) {
            c.done = true;
        }
        assert!(save_daily_chores(&dir, &st_toggled).is_ok());
        let after_done = load_daily_chores(&dir);
        assert!(after_done.chores[2].done);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daily_chores_refreshes_on_new_day_and_preserves_same_day_done() {
        let dir = std::env::temp_dir().join(format!("stackc_chores_day_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);

        let day1_ts = 1_796_800_000u64;
        let mut st1 = ensure_daily_chores(&dir, day1_ts, false, false);
        st1.chores[0].done = true;
        assert!(save_daily_chores(&dir, &st1).is_ok());

        // Same UTC day without force preserves done flag
        let st_same = ensure_daily_chores(&dir, day1_ts + 120, false, false);
        assert_eq!(st_same.day_utc, st1.day_utc);
        assert!(st_same.chores[0].done);

        // Next UTC day rotates to new date and resets done checkmarks for new 8 prompts
        let day2_ts = day1_ts + 86_400;
        let st_next = ensure_daily_chores(&dir, day2_ts, false, false);
        assert_ne!(st_next.day_utc, st1.day_utc);
        assert_eq!(st_next.chores.len(), 8);
        assert!(!st_next.chores[0].done);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_ai_chore_lines_upgrades_slots_safely() {
        let dir = std::env::temp_dir().join(format!("stackc_chores_ai_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::create_dir_all(&dir);
        let mut base = ensure_daily_chores(&dir, 1_796_840_000, false, false).chores;
        let ai_reply = "\
CHORE|ENGINE|SIMD Packet Cull|Run Y:ecstatica(models_profile) and optimize cull_tspline_bounds_4wide for lower tail latency.\n\
CHORE|INVALID|Short|too short\n\
CHORE|SOLVER|Tune HyperSAT Clause LBD|Benchmark Z:preset=rand150 and tune LBD glue retention in src/hypersat.rs with unit verification.";
        let count = apply_ai_chore_suggestions(&mut base, ai_reply);
        assert_eq!(count, 2);
        assert_eq!(base[0].title, "SIMD Packet Cull");
        assert!(base.iter().any(|c| c.category == "SOLVER" && c.title == "Tune HyperSAT Clause LBD"));
        let _ = fs::remove_dir_all(&dir);
    }
}
