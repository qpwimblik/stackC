//! Extracted AI, LM4, AI-SAT, AlphaEvolve & Work/Brew CLI dispatchers for `sc_top_runs`.
//! Keeps `src/deep_cli_ops.rs` well below the 2200 non-test LOC ceiling with zero cycles.

use stackc_ai::deep_calc;
use stackc_lm::deep_causal_memory;
use stackc_ai::deep_docs_facade::deep_log_pruner;
use stackc::math_m14_facade::{deep_egraph, deep_egraph_opt};
use stackc_ai::deep_facade::{
    deep_alpha_evolve, deep_arch_audit, deep_brains, deep_bug_hunt, deep_opt_missions,
};
use crate::deep_html_forge;
use stackc_lm::deep_latent_think;
use stackc_ai::deep_neuro_foundry;
use stackc_lm::deep_rwkv7_stage2_opt;
use stackc::engine_facade::ecstatica_engine::ParallelPool;

/// Dispatches first-class `U:ai(status|route[,goal]|plan[,goal]|run[,goal]|ask[,question])` commands.
pub fn dispatch_ai_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let ws = &cfg.workspace;
    let raw = inner.trim();
    let (cmd_raw, arg_raw) = if let Some((l, r)) = raw.split_once([',', '=']) {
        (l.trim(), r.trim().trim_matches(|c| c == '"' || c == '\''))
    } else {
        (raw, "")
    };
    let cmd = if cmd_raw.is_empty() {
        "status".to_string()
    } else {
        cmd_raw.to_ascii_lowercase()
    };

    match cmd.as_str() {
        "status" => {
            let ai = deep_alpha_evolve::probe_desktop_ai();
            let r_str = deep_calc::deep_lm_facade::deep_ai_router::format_ai_router_status(ws, &ai);
            let h = deep_calc::deep_lm_facade::load_or_seed_harness_state(ws);
            (
                false,
                format!(
                    "{}|U|AI_STATUS|OK|reachable={}|fast={}|heavy={}|rwkv={}|coop={}|prompt_only_connect={}|lm4_main=4x256MiB|harness_gen={}|{}",
                    idx,
                    ai.reachable,
                    ai.fast_model,
                    ai.heavy_model,
                    ai.rwkv_model.as_deref().unwrap_or("none"),
                    ai.coop_active,
                    h.prompt_only_connect,
                    h.harness_gen,
                    r_str
                ),
            )
        }
        "route" => {
            let ai = deep_alpha_evolve::probe_desktop_ai();
            let d = if arg_raw.is_empty() {
                deep_calc::deep_lm_facade::deep_ai_router::select_ai_route(&ai, "plan", 8, true)
            } else {
                deep_calc::deep_lm_facade::deep_ai_router::select_ai_route_for_text(&ai, "plan", arg_raw, 8, true)
            };
            (
                false,
                format!(
                    "{}|U|AI_ROUTE|OK|goal={}|tier={}|primary={}|assist={}|threads={}|num_gpu={}|num_ctx={}|co3b={}|ka={}|ram_mb={}|vram_free_mb={}|ac={}|intuition={}({:.2})|reason={}",
                    idx,
                    if arg_raw.is_empty() { "default" } else { arg_raw },
                    d.tier_label,
                    d.primary_model,
                    d.assist_model.as_deref().unwrap_or("none"),
                    d.num_threads,
                    d.num_gpu,
                    d.num_ctx,
                    d.co_resident_3b,
                    d.keep_alive_primary,
                    d.ram_avail_mb,
                    d.vram_free_mb,
                    d.on_ac_power,
                    d.intuition_domain,
                    d.intuition_score,
                    d.reason
                ),
            )
        }
        "plan" | "batch" => {
            let br = deep_calc::deep_lm_facade::connect_prompt_through_deep_calc(ws, arg_raw, false);
            (
                false,
                format!(
                    "{}|U|AI_PLAN|OK|tier={}|cached={}|o1_us={:.1}|pcalls={}|ops=[{}]|priors=[{}]|rationale={}",
                    idx,
                    br.tier_label,
                    br.cached,
                    br.o1_infer_total_us,
                    br.prompt_calls_served,
                    br.ops.join(";; "),
                    br.lm4_priors,
                    br.diagnosis_or_answer
                ),
            )
        }
        "run" => {
            let br = deep_calc::deep_lm_facade::connect_prompt_through_deep_calc(ws, arg_raw, true);
            (
                false,
                format!(
                    "{}|U|AI_RUN|OK|tier={}|cached={}|o1_us={:.1}|ops=[{}]|{}|total_ms={:.0}|priors=[{}]|diagnosis={}",
                    idx,
                    br.tier_label,
                    br.cached,
                    br.o1_infer_total_us,
                    br.ops.join(";; "),
                    br.batch_summary,
                    br.total_ms,
                    br.lm4_priors,
                    br.diagnosis_or_answer
                ),
            )
        }
        "ask" | "explain" => {
            let q = if arg_raw.ends_with('?') {
                arg_raw.to_string()
            } else {
                format!("{}?", arg_raw)
            };
            let br = deep_calc::deep_lm_facade::connect_prompt_through_deep_calc(ws, &q, false);
            (
                false,
                format!(
                    "{}|U|AI_ASK|OK|tier={}|cached={}|o1_us={:.1}|pcalls={}|priors=[{}]|answer={}",
                    idx,
                    br.tier_label,
                    br.cached,
                    br.o1_infer_total_us,
                    br.prompt_calls_served,
                    br.lm4_priors,
                    br.diagnosis_or_answer
                ),
            )
        }
        _ => (
            true,
            format!(
                "{}|U|AI|ERR|unknown_subcmd={}(use status|route|plan|run|ask)",
                idx, cmd
            ),
        ),
    }
}

/// Dispatches `U:lm4(status|step|evolve|merge|curate|bench|harness|prompt,...)` for the
/// 4+4 x 256 MiB O(1) LMs, secondary self-evolution harness, 4 GiB vault, and prompt bridge.
pub fn dispatch_lm4_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let ws = &cfg.workspace;
    let raw = inner.trim();
    let (cmd_raw, arg_raw) = if let Some((l, r)) = raw.split_once([',', '=']) {
        (l.trim(), r.trim().trim_matches(|c| c == '"' || c == '\''))
    } else {
        (raw, "")
    };
    let cmd = if cmd_raw.is_empty() {
        "status".to_string()
    } else {
        cmd_raw.to_ascii_lowercase()
    };
    match cmd.as_str() {
        "bench" => {
            let b = deep_calc::deep_lm_facade::benchmark_lm4_256m(ws);
            (
                false,
                format!(
                    "{}|U|LM4_BENCH|OK|per_model_mib={:.1}|total_8model_mib={:.1}|infer_o1_us={:.2}|loop_us={:.2}|avg_loops={:.2}|train_sps={:.0}|parity_diff={:.2e}|hot_slots={}|merges={}|ckpt_b={}|gpu={}|gpu_infer_sps={:.0}|gpu_merge_us={:.1}|gpu_baltrit_gops={:.1}|gpu_baltrit_gbps={:.1}|gpu_parity={:.2e}",
                    idx,
                    b.per_model_mib,
                    b.total_8model_mib,
                    b.infer_o1_us,
                    b.looped_infer_us,
                    b.avg_loop_depth,
                    b.train_samples_per_sec,
                    b.parity_max_diff,
                    b.hot_slots_total,
                    b.merges_accepted,
                    b.checkpoint_bytes,
                    b.gpu_active,
                    b.gpu_infer_sps,
                    b.gpu_merge_grid_us,
                    b.gpu_baltrit_gops,
                    b.gpu_baltrit_gbps,
                    b.gpu_parity_max_diff
                ),
            )
        }
        "gpu" => (
            false,
            format!(
                "{}|U|LM4_GPU|OK|{}",
                idx,
                deep_calc::deep_lm_facade::deep_lm4_cuda::run_lm4_gpu_math_diagnostic()
            ),
        ),
        "vision_exp" => (
            false,
            format!(
                "{}|U|LM4_VISION_EXP|OK|{}",
                idx,
                deep_calc::deep_lm_facade::run_lm4_vision_looped_experiment(ws)
            ),
        ),
        "curate" => {
            deep_calc::deep_lm_facade::set_tps_workspace(ws);
            let mut allow_ai = !arg_raw.eq_ignore_ascii_case("offline");
            let mut allow_net = allow_ai && cfg.daily_research_enabled;
            let mut target_dom: Option<&str> = None;
            let mut max_shards: usize = 6;
            for tok in arg_raw.split(',') {
                let tr = tok.trim();
                if let Some((k, v)) = tr.split_once('=') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "domain" | "dom" => {
                            let tv = v.trim();
                            if !tv.is_empty() {
                                target_dom = Some(tv);
                            }
                        }
                        "net" => allow_net = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"),
                        "ai" => allow_ai = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"),
                        "max" => max_shards = v.trim().parse().unwrap_or(6).clamp(1, 8),
                        _ => {}
                    }
                }
            }
            match deep_calc::deep_lm_facade::curate_training_corpus(
                ws,
                allow_net,
                allow_ai,
                target_dom,
                max_shards,
            ) {
                Ok(cr) => (false, format!("{}|U|LM4_CURATE|OK|{}|focus={}", idx, cr.compact_line, cr.qwen_focus)),
                Err(e) => (true, format!("{}|U|LM4_CURATE|ERR|{}", idx, e)),
            }
        }
        "step" | "evolve" | "merge" => {
            let pool = ParallelPool::new(Some(4));
            let allow_ai = cmd == "merge" || arg_raw.to_ascii_lowercase().contains("ai");
            match deep_calc::deep_lm_facade::run_secondary_harness_step(ws, true, allow_ai, &pool) {
                Ok(hr) => (
                    false,
                    format!(
                        "{}|U|LM4_EVOLVE|OK|gen={}|prom={}|fit={:.2}|acc={}|rej={}|ms={:.1}|{}",
                        idx, hr.harness_gen, hr.promoted, hr.fitness, hr.merges_accepted_step, hr.merges_rejected_step, hr.elapsed_ms, hr.compact_line
                    ),
                ),
                Err(e) => (true, format!("{}|U|LM4_EVOLVE|ERR|{}", idx, e)),
            }
        }
        "harness" => {
            let h = deep_calc::deep_lm_facade::load_or_seed_harness_state(ws);
            (
                false,
                format!(
                    "{}|U|LM4_HARNESS|OK|{}|genome=[{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}]",
                    idx,
                    deep_calc::deep_lm_facade::format_harness_compact(&h),
                    h.genome[0], h.genome[1], h.genome[2], h.genome[3], h.genome[4], h.genome[5]
                ),
            )
        }
        "prompt" => {
            let br = deep_calc::deep_lm_facade::connect_prompt_through_deep_calc(ws, arg_raw, true);
            (
                false,
                format!(
                    "{}|U|LM4_PROMPT|OK|tier={}|o1_us={:.1}|pcalls={}|ops=[{}]|{}|priors=[{}]|diag={}",
                    idx,
                    br.tier_label,
                    br.o1_infer_total_us,
                    br.prompt_calls_served,
                    br.ops.join(";; "),
                    br.batch_summary,
                    br.lm4_priors,
                    br.diagnosis_or_answer
                ),
            )
        }
        "rag" | "rag_bench" | "notes" | "notes_distill" | "notes_query" | "note" => {
            deep_calc::deep_lm_facade::deep_rag::dispatch_lm4_rag_cli(ws, idx, &cmd, arg_raw)
        }
        "infer_opt" | "ai_opt" => (
            false,
            deep_calc::deep_lm_facade::deep_lm_infer_opt::format_deep_lm_infer_opt_cli(idx),
        ),
        "inkling_cpu" | "inkling_cpu_bench" | "inkling_cpu_setup" => {
            deep_calc::deep_lm_facade::deep_ai_router::deep_inkling_cpu_opt::dispatch_inkling_cpu_cli(
                ws, idx, &cmd, arg_raw,
            )
        }
        "inkling_sidecar" | "inkling_sidecar_bench" | "inkling_sidecar_live" | "inkling_native" | "inkling_native_pack" | "inkling_native_bench" => {
            deep_latent_think::deep_inkling_sidecar::dispatch_inkling_sidecar_cli(
                ws, idx, &cmd, arg_raw,
            )
        }
        "rwkv_quant" | "baltrit_quant" => (
            false,
            deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::deep_lm_baltrit_bridge::format_rwkv7_baltrit_quant_cli(ws, idx, arg_raw),
        ),
        "distill" | "qat_distill" => (
            false,
            deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::deep_lm_baltrit_bridge::format_lm4_qat_distill_cli(ws, idx, arg_raw),
        ),
        "rwkv_build" | "rwkv_run" | "rwkv_bt2r" | "rwkv_verify_ref" | "rwkv_unload" | "rwkv_bench" | "rwkv_batch" => {
            deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::dispatch_rwkv7_bt2r_cli(ws, idx, &cmd, arg_raw)
        }
        "train_coding" | "distill_rwkv" | "takeover_status" | "takeover_eval" | "solo_mode" | "code_solve" => {
            deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::dispatch_lm4_coding_takeover_cli(ws, idx, &cmd, arg_raw)
        }
        "rwkv_opt_v8" | "rwkv_opt_v9" | "rwkv_r1" | "rwkv_r2" => {
            let pool = ParallelPool::new(None);
            let pairs = if cmd == "rwkv_r2" {
                Vec::new()
            } else {
                deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::rwkv7_collect_medusa_pairs_from_vault(ws, 1024)
            };
            deep_rwkv7_stage2_opt::dispatch_rwkv7_v9_opt_cli(ws, idx, &cmd, arg_raw, &pairs, &pool)
        }
        "latent_think" => {
            let prompt = arg_raw.strip_prefix("prompt=").unwrap_or(arg_raw).trim();
            let p_eff = if prompt.is_empty() { "audit arch monoliths and refactor zero-unwrap Rust" } else { prompt };
            let st = deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
            let br = deep_latent_think::lt_load_or_init_bridge(ws);
            let th = deep_latent_think::lm4_shared_latent_think(ws, &st, &br, p_eff, 4);
            let p_res = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::rwkv7_native_latent_ponder(
                ws, p_eff, th.ponder_steps_rec.max(2) as usize,
                |h, _| br.apply_ponder_adapter(h, Some(&th.glome_vec), 0.03),
            );
            let (ps, pms, pcos, critic_p) = if let Some((h_fin, done, ms, cos_v)) = p_res {
                let z = br.project_rwkv_to_64(&h_fin);
                (done, ms, cos_v, br.score_latent_critic(&z, &th))
            } else {
                (0, 0.0, 0.0, br.score_latent_critic(&th.glome_vec, &th))
            };
            (false, format!(
                "{}|U|LATENT_THINK|OK|loops={}|conflict_bits={}|ponder_steps={}|ponder_ms={:.2}|ponder_cos={:.4}|lm4_us={:.1}|rag_priors={}|critic_p={:.3}|conf={:.3}",
                idx, th.loops_executed, th.conflict_bits, ps, pms, pcos, th.latency_us, th.rag_prior_hits, critic_p, th.confidence
            ))
        }
        "latent_train" => {
            let mut st = deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
            let mut br = deep_latent_think::lt_load_or_init_bridge(ws);
            let vault = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::rwkv_tr_load_vault(ws);
            let mut pairs: Vec<(Vec<f32>, String, usize, bool)> = Vec::new();
            for t in vault.trajectories.iter().take(24) {
                if let Some((h, _, _)) = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::rwkv7_native_extract_hidden_and_logits(ws, &t.prompt) {
                    pairs.push((h, t.prompt.clone(), t.mode as usize, true));
                    if !t.rejected_response.trim().is_empty() {
                        pairs.push((pairs[pairs.len() - 1].0.iter().map(|v| -v * 0.5).collect(), t.rejected_response.clone(), (t.mode as usize + 2) % 4, false));
                    }
                }
            }
            if pairs.is_empty() {
                let syn: Vec<f32> = (0..deep_latent_think::RWKV_DIM).map(|i| ((i as f32) * 0.023).sin()).collect();
                pairs.push((syn.clone(), "pub fn ok(x: i64) -> i64 { x }".into(), 0, true));
                pairs.push((syn.iter().map(|v| -v).collect(), "bad syntax garbage".into(), 2, false));
            }
            let rep = deep_latent_think::lt_train_bridge_and_ties(ws, &mut br, &mut st, &pairs);
            let _ = deep_latent_think::lt_save_bridge(ws, &br);
            let _ = deep_calc::deep_lm_facade::save_lm4_checkpoint(ws, &st, "latent_ties");
            (false, format!("{}|U|LATENT_TRAIN|OK|{}|lm4_val={:.4}|lm4_anc={:.4}", idx, rep.summary, st.mean_val_loss, st.mean_anchor_loss))
        }
        "latent_bench" => {
            let st = deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
            let br = deep_latent_think::lt_load_or_init_bridge(ws);
            let probes = [
                "Refactor arch monoliths while keeping 100/100 DAG health",
                "Write pub fn add_pair(x: i64, y: i64) -> i64 returning x + y",
                "Emit unified diff replacing unwrap with ok?",
                "Emit strict JSON tool call for U:arch(scan)",
            ];
            let mut sum_us = 0.0_f64;
            let mut sum_l = 0usize;
            let mut sum_c = 0u32;
            for p in probes {
                let th = deep_latent_think::lm4_shared_latent_think(ws, &st, &br, p, 4);
                sum_us += th.latency_us;
                sum_l += th.loops_executed as usize;
                sum_c += th.conflict_bits;
            }
            let p_res = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_rwkv7_train::deep_rwkv7_bt2r_runner::rwkv7_native_latent_ponder(
                ws, probes[0], 6, |h, _| br.apply_ponder_adapter(h, None, 0.0),
            );
            let (p_steps, p_ms, p_sps, p_cos) = if let Some((_, dn, ms, cv)) = p_res {
                (dn, ms, (dn as f64) / (ms * 1e-3).max(1e-6), cv)
            } else { (0, 0.0, 0.0, 0.0) };
            (false, format!(
                "{}|U|LATENT_BENCH|OK|lm4_4bank_us={:.1}|avg_loops={:.2}|avg_conflict={:.1}|ponder_steps={}|ponder_ms={:.2}|ponder_sps={:.1}|ponder_ms_per_step={:.2}|ponder_cos={:.4}",
                idx, sum_us / 4.0, (sum_l as f64) / 4.0, (sum_c as f64) / 4.0,
                p_steps, p_ms, p_sps, if p_steps > 0 { p_ms / (p_steps as f64) } else { 0.0 }, p_cos
            ))
        }
        "sfb_j" | "sfb_bench" | "sfb_status" => {
            let rep = deep_causal_memory::deep_sfb_jspace::run_sfb_jspace_audit_and_bench(ws);
            (
                false,
                format!(
                    "{}|U|SFB_JSPACE|OK|{}",
                    idx,
                    deep_causal_memory::deep_sfb_jspace::format_sfb_jspace_cli_report(&rep)
                ),
            )
        }
        "ndb_status" | "ndb_evolve" | "ndb_query" | "ndb_web_search" | "ndb_reason" | "mind_status" | "mind_sync" | "html_gen" => {
            dispatch_lm4_mind_and_html_op(ws, &cfg, idx, &cmd, arg_raw)
        }
        _ => {
            let st = deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
            let h = deep_calc::deep_lm_facade::load_or_seed_harness_state(ws);
            let v = deep_calc::deep_lm_facade::load_vault_state(ws);
            let tk = deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::load_or_default_takeover_readiness(ws);
            let val_anc_gap = st.mean_val_loss - st.mean_anchor_loss;
            let drift_flag = if !st.mean_val_loss.is_finite()
                || !st.mean_anchor_loss.is_finite()
                || st.mean_val_loss > 2.60
                || val_anc_gap > 0.65
            {
                "WARN"
            } else {
                "OK"
            };
            (
                false,
                format!(
                    "{}|U|LM4|OK|{}|val_drift={}({:+.4})|harness({})|vault={:.2}MB/4096MB(shards={},net_cap=2MB/s,qwen_dir={},rwkv_syn={})|takeover={}",
                    idx,
                    deep_calc::deep_lm_facade::format_lm4_compact(&st),
                    drift_flag,
                    val_anc_gap,
                    deep_calc::deep_lm_facade::format_harness_compact(&h),
                    (v.total_bytes as f64) / (1024.0 * 1024.0),
                    v.shards.len(),
                    v.qwen_directives_run,
                    v.rwkv_samples_synth,
                    deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::format_takeover_compact(&tk)
                ),
            )
        }
    }
}

fn dispatch_lm4_mind_and_html_op(
    ws: &std::path::Path,
    cfg: &deep_calc::DeepCalcConfig,
    idx: usize,
    cmd: &str,
    arg_raw: &str,
) -> (bool, String) {
    match cmd {
        "ndb_status" => {
            let s = deep_latent_think::deep_extended_mind::deep_neural_db::ndb_summarize(ws);
            (false, format!("{}|U|NDB_STATUS|OK|{}", idx, s.compact_line))
        }
        "ndb_evolve" => {
            let mut allow_net = cfg.unified_net_enabled;
            let mut topics = 4usize;
            let mut local_n = 16usize;
            for tok in arg_raw.split(',') {
                if let Some((k, v)) = tok.trim().split_once('=') {
                    match k.trim().to_ascii_lowercase().as_str() {
                        "net" => allow_net = v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"),
                        "topics" => topics = v.trim().parse().unwrap_or(4).clamp(1, 12),
                        "local" => local_n = v.trim().parse().unwrap_or(16).clamp(1, 64),
                        _ => {}
                    }
                }
            }
            match deep_latent_think::deep_extended_mind::deep_neural_db::ndb_evolve_cycle(ws, allow_net, topics, local_n) {
                Ok(rep) => (
                    false,
                    format!(
                        "{}|U|NDB_EVOLVE|OK|add_web={}|add_local={}|evict={}|enc_tr={}|enc_loss={:.4}|web_kb={}|{}",
                        idx, rep.added_web, rep.added_local, rep.evicted, rep.encoder_trained,
                        rep.encoder_loss, rep.web_bytes_cycle / 1024, rep.summary.compact_line
                    ),
                ),
                Err(e) => (true, format!("{}|U|NDB_EVOLVE|ERR|{}", idx, e)),
            }
        }
        "ndb_query" => {
            let q = arg_raw.strip_prefix("query=").unwrap_or(arg_raw).trim();
            let q_eff = if q.is_empty() { "rust zero unwrap traits rwkv7" } else { q };
            let hits = deep_latent_think::deep_extended_mind::deep_neural_db::ndb_retrieve_neural(ws, q_eff, None, 4);
            let list: Vec<String> = hits
                .iter()
                .map(|h| format!("{}({}:{:.2})", h.title.replace('|', " "), h.category.label(), h.score))
                .collect();
            (false, format!("{}|U|NDB_QUERY|OK|hits={}|top=[{}]", idx, hits.len(), list.join(" ; ")))
        }
        "ndb_web_search" => {
            let q = arg_raw.strip_prefix("query=").unwrap_or(arg_raw).trim();
            let q_eff = if q.is_empty() { "Rust borrow checker ownership lifetimes" } else { q };
            let r = deep_latent_think::deep_extended_mind::deep_neural_db::ndb_complement_web_search(
                ws, "cli_web_search", q_eff, cfg.unified_net_enabled, 4,
            );
            let list: Vec<String> = r.items.iter().map(|it| format!("{}({}:{:.2})", it.title.replace('|', " "), if it.from_db { "8GB-DB" } else { &it.source }, it.score)).collect();
            (false, format!(
                "{}|U|NDB_WEB_SEARCH|OK|local={}|live={}|ingested={}|web_saved={}|ms={:.2}|top=[{}]",
                idx, r.local_hits, r.live_web_hits, r.ingested_new, r.skipped_live_web, r.latency_ms, list.join(" ; ")
            ))
        }
        "ndb_reason" => {
            let q = arg_raw.strip_prefix("goal=").unwrap_or(arg_raw).trim();
            let q_eff = if q.is_empty() { "Rust SIMD A-star pathfinding verifier" } else { q };
            let r = deep_latent_think::deep_extended_mind::deep_neural_db::ndb_collect_reasoning_bundle(
                ws, q_eff, cfg.unified_net_enabled,
            );
            let list: Vec<String> = r.items.iter().take(4).map(|it| format!("{}({:.2})", it.title.replace('|', " "), it.score)).collect();
            (false, format!(
                "{}|U|NDB_REASON|OK|local={}|live={}|web_saved={}|ms={:.2}|items={}|top=[{}]",
                idx, r.local_hits, r.live_web_hits, r.skipped_live_web, r.latency_ms, r.items.len(), list.join(" ; ")
            ))
        }
        "mind_status" => {
            let em = deep_latent_think::deep_extended_mind::em_summarize(ws);
            let v = deep_calc::deep_lm_facade::load_vault_state(ws);
            (
                false,
                format!(
                    "{}|U|MIND_STATUS|OK|{}|vault_mb={:.2}/4096MB|vault_shards={}",
                    idx, em.compact_line, (v.total_bytes as f64) / (1024.0 * 1024.0), v.shards.len()
                ),
            )
        }
        "mind_sync" => {
            let vpk_res = deep_calc::deep_lm_facade::deep_lm_corpus::compact_vault_corpus_to_vpk(ws);
            let sync = deep_latent_think::deep_extended_mind::em_sync_from_neural_db_and_codebase(ws, 24);
            let (vpk_cnt, vpk_raw, vpk_comp) = vpk_res.unwrap_or((0, 0, 0));
            let vpk_ratio = if vpk_comp > 0 { (vpk_raw as f64) / (vpk_comp as f64) } else { 1.0 };
            (
                false,
                format!(
                    "{}|U|MIND_SYNC|OK|vpk_shards={}|vpk_raw_kb={}|vpk_comp_kb={}|vpk_ratio={:.2}x|from_db={}|from_cb={}|merged={}|{}",
                    idx, vpk_cnt, vpk_raw / 1024, vpk_comp / 1024, vpk_ratio,
                    sync.promoted_from_db, sync.promoted_from_codebase, sync.consolidated_merges, sync.summary.compact_line
                ),
            )
        }
        _ => {
            let p = arg_raw.strip_prefix("prompt=").unwrap_or(arg_raw).trim();
            let p_eff = if p.is_empty() {
                "Build an interactive scientific graphing calculator and unit converter single HTML app"
            } else {
                p
            };
            match deep_html_forge::generate_and_proof_single_html(ws, p_eff, None, true) {
                Ok(res) => (
                    false,
                    format!(
                        "{}|U|HTML_GEN|OK|proof={}/{}|repairs={}|engine={}|rwkv={}|bytes={}|sha={}|ms={:.1}|ai_stack={}|path={}",
                        idx, res.proof.passed_count, res.proof.total_count, res.repair_rounds,
                        res.used_engine, res.used_rwkv, res.bytes, res.sha16, res.elapsed_ms, res.ai_stack, res.path.display()
                    ),
                ),
                Err(e) => (true, format!("{}|U|HTML_GEN|ERR|{}", idx, e)),
            }
        }
    }
}

/// Dispatches first-class `U:aisat(status|bench|train|solve=...|encode_plan=...|encode_code=...)` commands.
pub fn dispatch_aisat_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    deep_calc::deep_lm_facade::deep_ai_harness::deep_inkling_takeover::deep_aisat_encoder::dispatch_aisat_cli(
        &cfg.workspace,
        idx,
        inner,
    )
}

/// Dispatches `U:memory(status|consolidate|consistency|query=...|nogood=...|ir=...)`.
pub fn dispatch_memory_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    deep_causal_memory::dispatch_memory_cli(&cfg.workspace, idx, inner)
}

/// Dispatches `U:egraph(status|bench|rules|opt=<expr>|cert=<expr>)`.
pub fn dispatch_egraph_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let tr = inner.trim();
    if let Some(expr) = tr.strip_prefix("cert=").map(str::trim).filter(|s| !s.is_empty()) {
        return match deep_egraph::egraph_saturate_and_extract(
            expr,
            deep_egraph::EgCostModel::Latency,
            6,
        ) {
            Ok(er) => {
                let (oracle, ok) = match (
                    deep_egraph::eg_parse_expr(&er.orig_expr),
                    deep_egraph::eg_parse_expr(&er.opt_expr),
                ) {
                    (Ok(a), Ok(b)) => deep_egraph_opt::eg_verify_certified(&a, &b),
                    _ => ("multi_point", er.verified_equiv),
                };
                (
                    false,
                    format!(
                        "{}|U|EGRAPH_CERT|OK|oracle={}|certified={}|cost={}->{}|saved={:.1}%|opt={}",
                        idx, oracle, ok, er.cost_before, er.cost_after, er.saved_pct, er.opt_expr
                    ),
                )
            }
            Err(e) => (true, format!("{}|U|EGRAPH_CERT|ERR|{}", idx, e)),
        };
    }
    deep_egraph::dispatch_egraph_cli(&cfg.workspace, idx, inner)
}

/// Dispatches `U:foundry(status|run|bench|bisociate|demand|elites)`.
pub fn dispatch_foundry_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    deep_neuro_foundry::dispatch_foundry_cli(&cfg.workspace, idx, inner)
}

/// Dispatches first-class `U:evolve(status|run|track=<id>|roll|ai|tools|proposals|probe=<id>)` commands.
pub fn dispatch_evolve_op(idx: usize, inner: &str, pool: &ParallelPool) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let sub = if inner.is_empty() { "status" } else { inner.trim() };
    let sub_lower = sub.to_ascii_lowercase();

    if sub_lower == "ai" || sub_lower == "ai_status" {
        let ai = deep_alpha_evolve::probe_desktop_ai();
        return (
            false,
            format!(
                "{}|U|EVOLVE_AI|OK|reachable={}|provider={}|endpoint={}|fast={}|heavy={}|rwkv={}|coop={}|models=[{}]|detail={}",
                idx,
                ai.reachable,
                ai.provider,
                ai.endpoint,
                ai.fast_model,
                ai.heavy_model,
                ai.rwkv_model.as_deref().unwrap_or("none"),
                ai.coop_active,
                ai.installed_models.join(","),
                ai.detail
            ),
        );
    }

    if sub_lower == "tools" || sub_lower == "cheatsheet" {
        let exe = deep_alpha_evolve::resolve_sc_top_runs_exe(&cfg.workspace)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "not_found".to_string());
        let st = deep_alpha_evolve::load_or_seed_alpha_evolve(&cfg.workspace);
        let mut lines = vec![format!(
            "{}|U|EVOLVE_TOOLS|OK|sc_top_runs={}|prune=true|subproc_guard={}|tracks={}",
            idx,
            exe,
            deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV,
            st.tracks.len()
        )];
        for t in &st.tracks {
            let ops = deep_alpha_evolve::build_track_sc_probe_ops(&t.id, &t.domain, true, None);
            lines.push(format!(
                "{}|U|EVOLVE_TOOL_TRACK|track={}|probe=[{}]",
                idx,
                t.id,
                ops.join(";; ")
            ));
        }
        lines.push(format!(
            "{}|U|EVOLVE_CHEATSHEET|{}",
            idx,
            deep_alpha_evolve::sc_top_runs_ai_cheatsheet().replace('\n', " || ")
        ));
        return (false, lines.join("\n"));
    }

    if sub_lower == "proposals"
        || sub_lower.starts_with("proposals=")
        || sub_lower.starts_with("proposals,")
    {
        let limit = sub
            .split_once(['=', ','])
            .and_then(|(_, rhs)| rhs.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(1, 30);
        let props = deep_alpha_evolve::list_recent_proposals(&cfg.workspace, limit);
        let mut lines = vec![format!(
            "{}|U|EVOLVE_PROPOSALS|OK|count={}|dir={}",
            idx,
            props.len(),
            deep_alpha_evolve::PROPOSALS_DIR_REL
        )];
        for p in &props {
            lines.push(format!("{}|U|EVOLVE_PROPOSAL|path={}", idx, p));
        }
        return (false, lines.join("\n"));
    }

    if sub_lower == "probe"
        || sub_lower.starts_with("probe=")
        || sub_lower.starts_with("probe,")
    {
        let st = deep_alpha_evolve::load_or_seed_alpha_evolve(&cfg.workspace);
        let target_arg = sub
            .split_once(['=', ','])
            .map(|(_, rhs)| rhs.trim())
            .filter(|s| !s.is_empty());
        let tr = target_arg
            .and_then(|tid| {
                st.tracks
                    .iter()
                    .find(|t| t.id.eq_ignore_ascii_case(tid) || t.domain.eq_ignore_ascii_case(tid))
            })
            .or_else(|| st.tracks.first());
        let Some(track) = tr else {
            return (true, format!("{}|U|EVOLVE_PROBE|ERR|no_tracks", idx));
        };
        let brains = deep_brains::read_brains_summary(&cfg.workspace);
        let brain_dsl = brains.directives.first().map(|d| d.4.as_str());
        let ops = deep_alpha_evolve::build_track_sc_probe_ops(
            &track.id,
            &track.domain,
            true,
            brain_dsl,
        );
        let res = deep_alpha_evolve::run_sc_top_runs_batch(&cfg.workspace, &ops, true, 15_000);
        let mut lines = vec![format!(
            "{}|U|EVOLVE_PROBE|{}|track={}|{}|exe={}",
            idx,
            if res.executed && res.err_count == 0 && !res.timed_out {
                "OK"
            } else {
                "WARN"
            },
            track.id,
            res.compact_summary,
            res.exe_path
        )];
        for l in &res.lines {
            lines.push(format!("{}|U|EVOLVE_PROBE_LINE|{}", idx, l));
        }
        return (!res.executed, lines.join("\n"));
    }

    if sub_lower == "demand" || sub_lower == "prune_dry" || sub_lower == "prune" {
        let dry_run = sub_lower != "prune";
        if !dry_run && std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return (
                true,
                format!("{}|U|EVOLVE_PRUNE|ERR|recursive_alpha_evolve_blocked", idx),
            );
        }
        return match deep_alpha_evolve::prune_alpha_evolve_demand_cmd(&cfg.workspace, dry_run) {
            Ok(rep) => {
                let st = deep_alpha_evolve::load_or_seed_alpha_evolve(&cfg.workspace);
                let mut lines = vec![format!(
                    "{}|U|EVOLVE_DEMAND|OK|dry={}|ws_changed={}|woke=[{}]|active={}|pruned={}|props_pruned={}|reclaimed_b={}|{}",
                    idx,
                    dry_run,
                    rep.ws_changed,
                    rep.auto_unpruned.join(","),
                    rep.active_ids.len(),
                    rep.pruned_ids.len(),
                    rep.proposals_pruned,
                    rep.reclaimed_bytes,
                    deep_alpha_evolve::format_alpha_evolve_compact(&st)
                )];
                for t in &st.tracks {
                    lines.push(format!(
                        "{}|U|EVO_TRACK|id={}|status={}|demand={:.3}|streak={}|week={}/{}({})|best={:.2}|why={}",
                        idx,
                        t.id,
                        t.status,
                        t.demand_score,
                        t.no_gain_streak,
                        t.runs_this_week,
                        t.weekly_target_units,
                        t.pace_label,
                        t.best_score,
                        if t.prune_reason.is_empty() { "active" } else { t.prune_reason.as_str() }
                    ));
                }
                (false, lines.join("\n"))
            }
            Err(e) => (true, format!("{}|U|EVOLVE_DEMAND|ERR|{}", idx, e)),
        };
    }

    if sub_lower == "unprune" || sub_lower.starts_with("unprune=") || sub_lower.starts_with("unprune,") {
        if std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return (
                true,
                format!("{}|U|EVOLVE_UNPRUNE|ERR|recursive_alpha_evolve_blocked", idx),
            );
        }
        let target = sub
            .split_once(['=', ','])
            .map(|(_, v)| v.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("all");
        return match deep_alpha_evolve::unprune_alpha_evolve_tracks(&cfg.workspace, target) {
            Ok(restored) => (
                false,
                format!(
                    "{}|U|EVOLVE_UNPRUNE|OK|restored={}|ids=[{}]",
                    idx,
                    restored.len(),
                    restored.join(",")
                ),
            ),
            Err(e) => (true, format!("{}|U|EVOLVE_UNPRUNE|ERR|{}", idx, e)),
        };
    }

    if sub_lower == "roll" {
        if std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return (
                true,
                format!("{}|U|EVOLVE_ROLL|ERR|recursive_alpha_evolve_blocked", idx),
            );
        }
        return match deep_alpha_evolve::force_roll_alpha_evolve_week(&cfg.workspace) {
            Ok((wg, compact)) => (false, format!("{}|U|EVOLVE_ROLL|OK|week={}|{}", idx, wg, compact)),
            Err(e) => (true, format!("{}|U|EVOLVE_ROLL|ERR|{}", idx, e)),
        };
    }

    if sub_lower == "run"
        || sub_lower.starts_with("track=")
        || sub_lower.starts_with("track,")
    {
        if std::env::var_os(deep_alpha_evolve::ALPHA_EVOLVE_SUBPROC_ENV).is_some() {
            return (
                true,
                format!("{}|U|EVOLVE_STEP|ERR|recursive_alpha_evolve_blocked", idx),
            );
        }
        let forced = sub
            .split_once(['=', ','])
            .map(|(_, rhs)| rhs.trim())
            .filter(|s| !s.is_empty());
        let max_cands = if forced.is_some() { 3 } else { 2 };
        return match deep_alpha_evolve::run_alpha_evolve_step(&cfg.workspace, pool, forced, max_cands, true) {
            Ok((st, step)) => (
                false,
                format!(
                    "{}|U|EVOLVE_STEP|OK|track={}|domain={}|cands={}|score={:.2}|best={:.2}|delta={:+.2}|promoted={}|skipped_pruned={}|props_pruned={}|ai_used={}|model={}|safety_ok={}|sc_ops={}|sc_pruned={}|ai_tool_ops={}|pipe_q={}|verify_batch={}|proposal={}|{}",
                    idx,
                    step.track_id,
                    step.domain,
                    step.candidates_eval,
                    step.new_score,
                    step.best_score,
                    step.delta_score,
                    step.promoted,
                    step.skipped_demand_pruned,
                    step.proposals_pruned,
                    step.ai_used,
                    step.ai_model,
                    step.safety_ok,
                    step.sc_ops_run,
                    step.sc_ops_pruned,
                    step.ai_tool_ops_run,
                    step.pipe_enqueued,
                    step.sc_verify_batch,
                    step.proposal_path,
                    deep_alpha_evolve::format_alpha_evolve_compact(&st)
                ),
            ),
            Err(e) => (true, format!("{}|U|EVOLVE_STEP|ERR|{}", idx, e)),
        };
    }

    // Default: status
    let mut st = deep_alpha_evolve::load_or_seed_alpha_evolve(&cfg.workspace);
    let _ = deep_alpha_evolve::sync_and_prune_alpha_evolve_demand(&cfg.workspace, &mut st, true);
    let mut lines = vec![format!(
        "{}|U|EVOLVE|OK|{}|file={}",
        idx,
        deep_alpha_evolve::format_alpha_evolve_compact(&st),
        deep_alpha_evolve::ALPHA_EVOLVE_FILE
    )];
    for t in &st.tracks {
        lines.push(format!(
            "{}|U|EVO_TRACK|id={}|status={}|demand={:.3}|streak={}|domain={}|share={}%|week={}/{}({})|best={:.2}|sc_ops={}|proposals={}|gains={}|model={}",
            idx,
            t.id,
            t.status,
            t.demand_score,
            t.no_gain_streak,
            t.domain,
            t.load_share_pct,
            t.runs_this_week,
            t.weekly_target_units,
            t.pace_label,
            t.best_score,
            t.sc_ops_run,
            t.proposals_saved,
            t.verified_gains,
            t.last_ai_model
        ));
    }
    (false, lines.join("\n"))
}

/// Dispatches `U:work(...)` / `U:brew(...)` work-time lease and background-brewing coordination.
pub fn dispatch_work_brew_op(idx: usize, inner: &str) -> (bool, String) {
    let cfg = deep_calc::load_config(None);
    let ws = &cfg.workspace;
    let trimmed = inner.trim();
    let (cmd_raw, rest_raw) = if let Some((l, r)) = trimmed.split_once([',', '=', ' ']) {
        (l.trim(), r.trim().trim_matches(|c| c == '"' || c == '\''))
    } else {
        (trimmed, "")
    };
    let cmd = if cmd_raw.is_empty() {
        "brief".to_string()
    } else {
        cmd_raw.to_ascii_lowercase()
    };
    let mut focus_opt: Option<&str> = None;
    let mut secs_opt: Option<u64> = None;
    for part in trimmed.split([',', ';']) {
        if let Some((k, v)) = part.trim().split_once('=') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim().trim_matches(|c| c == '"' || c == '\'');
            if kl == "focus" || kl == "topic" {
                focus_opt = Some(vt);
            } else if kl == "secs" || kl == "sec" || kl == "lease" {
                secs_opt = vt.parse::<u64>().ok();
            }
        }
    }
    match cmd.as_str() {
        "done" | "start" | "resume" | "brew" => {
            let st = deep_calc::deep_lm_facade::release_work_lease_for_brewing(ws, focus_opt);
            (false, format!(
                "{}|U|WORK_BREW|OK|action=brewing_resumed|focus={}|lease_rem=0s|brewed_since_prompt={}(+{}g)",
                idx, st.brew_focus, st.brew_cycles_since_prompt, st.brew_gains_since_prompt
            ))
        }
        "lease" | "hold" => {
            let secs = secs_opt.or_else(|| rest_raw.parse::<u64>().ok()).unwrap_or(60).clamp(5, 600);
            let st = deep_calc::deep_lm_facade::touch_work_lease(ws, secs, true);
            (false, format!(
                "{}|U|WORK_BREW|OK|action=lease_held|lease_secs={}|focus={}",
                idx, secs, st.brew_focus
            ))
        }
        "focus" => {
            let f_val = focus_opt.unwrap_or(rest_raw);
            let st = deep_calc::deep_lm_facade::set_brew_focus(ws, f_val);
            let trk = deep_calc::deep_lm_facade::focus_to_evolve_track(&st.brew_focus).unwrap_or("round_robin");
            let dom = deep_calc::deep_lm_facade::focus_to_lm4_domain(&st.brew_focus).unwrap_or("round_robin");
            (false, format!(
                "{}|U|WORK_BREW|OK|action=focus_set|focus={}|track={}|lm4_domain={}",
                idx, st.brew_focus, trk, dom
            ))
        }
        "harvest" => match deep_opt_missions::harvest_good_results(ws) {
            Ok(cnt) => {
                let _ = deep_calc::deep_lm_facade::reset_prompt_watermark(ws);
                (false, format!(
                    "{}|U|WORK_BREW|OK|action=harvested|harvested_good={}|brewed_since_prompt=0",
                    idx, cnt
                ))
            }
            Err(e) => (true, format!("{}|U|WORK_BREW|ERR|{}", idx, e)),
        },
        "status" => (false, format!(
            "{}|U|WORK_BREW|OK|{}",
            idx,
            deep_calc::deep_lm_facade::format_work_brew_compact(ws, false)
        )),
        _ => {
            let _ = deep_calc::deep_lm_facade::touch_work_lease(
                ws, deep_calc::deep_lm_facade::DEFAULT_BRIEF_LEASE_SECS, true,
            );
            let wb = deep_calc::deep_lm_facade::format_work_brew_compact(ws, true);
            let kb = deep_calc::read_deep_calc_kb(&cfg);
            let arch = deep_arch_audit::read_arch_audit_summary(ws);
            let bug = deep_bug_hunt::read_bug_hunt_summary(ws);
            let gr = deep_opt_missions::read_good_results_summary(ws);
            let lm4 = deep_calc::deep_lm_facade::load_or_seed_lm4(ws);
            let harn = deep_calc::deep_lm_facade::load_or_seed_harness_state(ws);
            let vault = deep_calc::deep_lm_facade::load_vault_state(ws);
            let ae = deep_alpha_evolve::read_alpha_evolve_summary(ws);
            let (_, _, tot_b) = deep_log_pruner::total_deep_calc_storage_bytes(ws);
            let top_plan = kb.plan_lines.first().map(|s| s.as_str()).unwrap_or("none");
            let lines = [
                format!("{}|U|WORK_BRIEF|OK|{}", idx, wb),
                format!(
                    "{}|U|WORK_KB|cycle={}|age_s={}|status={}|arch={}/100(open={})|bugs={}|root_kb={:.1}/1536|top_plan={}",
                    idx, kb.cycle_id, kb.age_secs, kb.status, arch.arch_health, arch.open_total,
                    bug.open_total, (tot_b as f64) / 1024.0, top_plan
                ),
                format!(
                    "{}|U|WORK_AI|lm4_steps={}|merges={}/{}|val={:.3}|o1_us={:.1}|h_gen={}|fit={:.2}|prompt_only={}|vault={:.1}MB({})|ae=W{}({}/{},+{},ai={})",
                    idx, lm4.train_steps, lm4.merges_accepted, lm4.merges_rejected, lm4.mean_val_loss,
                    lm4.last_infer_us, harn.harness_gen, harn.best_fitness, harn.prompt_only_connect,
                    (vault.total_bytes as f64) / (1024.0 * 1024.0), vault.shards.len(),
                    ae.week_gen, ae.week_done_units, ae.week_target_units, ae.verified_gains,
                    if ae.ai_reachable { "ONLINE" } else { "OFFLINE" }
                ),
                format!(
                    "{}|U|WORK_GOOD|total={}|new={}|latest={}|next_tip=run U:work(done[,focus=...]) when finished to resume background brewing immediately",
                    idx, gr.total, gr.new_count, gr.latest_line
                ),
            ];
            (false, lines.join("\n"))
        }
    }
}
