//! Subsystem coupling graph, transitive blast-radius impact analysis, and graph formatter
//! extracted from `crates/stackc-ai/src/msop_planner.rs` (an_out = 0, cycles = 0).

use std::collections::{BTreeSet, HashMap, VecDeque};

#[derive(Clone, Debug)]
pub struct CouplingEdge {
    pub to: String,
    pub kind: &'static str,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct CouplingNode {
    pub id: String,
    pub owner: &'static str,
    pub test_filters: Vec<&'static str>,
    pub oracles: Vec<&'static str>,
    pub sae_targets: Vec<&'static str>,
    pub needs_visual: bool,
    pub out_edges: Vec<CouplingEdge>,
}

#[derive(Clone, Debug)]
pub struct ImpactReport {
    pub seeds: Vec<String>,
    pub impacted_nodes: Vec<String>,
    pub waves: Vec<Vec<String>>,
    pub repack_bundles: Vec<String>,
    pub test_filters: Vec<String>,
    pub oracles: Vec<String>,
    pub needs_visual_audit: bool,
}


pub fn build_coupling_graph() -> Vec<CouplingNode> {
    let e = |to: &str, kind: &'static str, weight: f64| CouplingEdge {
        to: to.to_string(),
        kind,
        weight,
    };
    vec![
        CouplingNode {
            id: "optimizer".into(),
            owner: "src/optimizer.rs",
            test_filters: vec!["opt", "all_games"],
            oracles: vec!["O:all", "Q:all"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![
                e("sc_games", "rebuild", 0.9),
                e("sc_examples", "rebuild", 0.9),
                e("sc_top_runs", "rebuild", 0.8),
            ],
        },
        CouplingNode {
            id: "parser_verifier".into(),
            owner: "src/parser.rs,src/verifier.rs",
            test_filters: vec!["opt", "hyperfocal -- --test-threads=1"],
            oracles: vec!["Q:all", "B:games/whisker_isle.sc"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![
                e("optimizer", "abi_contract", 0.8),
                e("stdlib_sclib", "abi_contract", 0.7),
                e("sc_games", "rebuild", 0.9),
                e("sc_examples", "rebuild", 0.9),
                e("sc_top_runs", "rebuild", 0.8),
            ],
        },
        CouplingNode {
            id: "stdlib_sclib".into(),
            owner: "stdlib/*.sclib",
            test_filters: vec!["lineiness", "hyperfocal -- --test-threads=1", "all_games"],
            oracles: vec!["Y:sync_audit(all)", "L:fiber", "Q:all"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![
                e("sc_games", "shader_parity", 0.9),
                e("sc_examples", "shader_parity", 0.8),
                e("html_apps", "shader_parity", 0.5),
            ],
        },
        CouplingNode {
            id: "sae_runtime".into(),
            owner: "selfhost/sae_runtime.rs",
            test_filters: vec![
                "ecstatica_hf_models",
                "solis_drift",
                "whisker_isle",
                "bark_manor",
                "cafe_natter",
                "orbital_pbr_lab",
                "hyperfocal -- --test-threads=1",
            ],
            oracles: vec!["A:audit(all)", "P:hyperfocal(e=1.6,f=1.8)"],
            sae_targets: vec![
                "ecstatica_hf_models",
                "solis_drift",
                "hyperfocal_head_teapot_studio",
                "whisker_isle",
                "bark_manor",
                "clover_glen",
                "tracer_2035",
                "tracer_2036",
                "orbital_pbr_lab",
            ],
            needs_visual: false,
            out_edges: vec![
                e("sae_bundles", "repack", 1.0),
                e("sc_top_runs", "rebuild", 0.8),
            ],
        },
        CouplingNode {
            id: "ecstatica_engine".into(),
            owner: "src/ecstatica_engine.rs",
            test_filters: vec!["ecstatica_hf_models", "solis_drift", "lineiness"],
            oracles: vec![
                "Y:ecstatica(models_profile)",
                "Y:ecstatica(deep)",
                "Y:ecstatica(zbuf)",
            ],
            sae_targets: vec!["ecstatica_hf_models", "solis_drift", "hyperfocal_head_teapot_studio"],
            needs_visual: true,
            out_edges: vec![
                e("sae_bundles", "repack", 0.9),
                e("sc_top_runs", "perf_coupling", 0.7),
            ],
        },
        CouplingNode {
            id: "hf_particulate".into(),
            owner: "src/hf_particulate.rs,src/hyperfocal.rs",
            test_filters: vec!["lineiness", "ecstatica_hf_models", "solis_drift", "hyperfocal -- --test-threads=1"],
            oracles: vec!["Y:hfpart(fiber)", "Y:hfpart(games)"],
            sae_targets: vec!["ecstatica_hf_models", "solis_drift"],
            needs_visual: true,
            out_edges: vec![
                e("ecstatica_engine", "perf_coupling", 0.9),
                e("stdlib_sclib", "shader_parity", 0.8),
                e("sae_bundles", "repack", 0.8),
            ],
        },
        CouplingNode {
            id: "sc_games".into(),
            owner: "games/*.sc",
            test_filters: vec!["whisker_isle", "bark_manor", "all_games", "camctrl"],
            oracles: vec!["Y:hfpart(games)", "Y:tune(all)", "Y:camctrl(all)"],
            sae_targets: vec!["whisker_isle", "bark_manor", "clover_glen", "tracer_2035", "tracer_2036"],
            needs_visual: false,
            out_edges: vec![
                e("sae_bundles", "repack", 1.0),
                e("html_apps", "shader_parity", 0.4),
            ],
        },
        CouplingNode {
            id: "sc_examples".into(),
            owner: "examples/*.sc",
            test_filters: vec!["cafe_natter", "orbital_pbr_lab", "hyperfocal -- --test-threads=1"],
            oracles: vec!["Y:tune(all)", "Q:examples", "O:examples"],
            sae_targets: vec!["orbital_pbr_lab"],
            needs_visual: false,
            out_edges: vec![e("sae_bundles", "repack", 0.8)],
        },
        CouplingNode {
            id: "html_apps".into(),
            owner: "examples/*.html,games/*.html",
            test_filters: vec!["poly4", "hyperfocal -- --test-threads=1"],
            oracles: vec!["Y:html_audit(all)"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![],
        },
        CouplingNode {
            id: "sae_bundles".into(),
            owner: "games/*.sae,examples/*.sae",
            test_filters: vec![
                "ecstatica_hf_models",
                "solis_drift",
                "whisker_isle",
                "bark_manor",
                "cafe_natter",
                "orbital_pbr_lab",
            ],
            oracles: vec!["A:audit(all)"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![],
        },
        CouplingNode {
            id: "hf_tspline_analytic".into(),
            owner: "src/hf_tspline_analytic.rs,src/hf_tspline_gpu.rs".into(),
            test_filters: vec!["tspline", "ecstatica_hf_models", "lady_dancing"],
            oracles: vec!["Y:ecstatica(models_profile)", "U:deep(bugs)"],
            sae_targets: vec!["ecstatica_hf_models", "lady_dancing", "29_glome_hyperfocal_3d"],
            needs_visual: true,
            out_edges: vec![
                e("ecstatica_engine", "perf_coupling", 0.95),
                e("sae_bundles", "repack", 0.8),
            ],
        },
        CouplingNode {
            id: "deep_calc_core".into(),
            owner: "crates/stackc-ai/src/deep_calc.rs,src/deep_io.rs,crates/stackc-ai/src/deep_arch_audit.rs,crates/stackc-ai/src/deep_bug_hunt.rs".into(),
            test_filters: vec!["deep_calc", "test_sc_top_runs_multiweek_opt_missions_and_good_results"],
            oracles: vec!["U:deep(status)", "U:deep(bugs)", "U:arch(status)"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![
                e("sc_top_runs", "orchestration", 0.9),
                e("deep_brains", "telemetry", 0.9),
            ],
        },
        CouplingNode {
            id: "deep_brains".into(),
            owner: "crates/stackc-ai/src/deep_brains.rs".into(),
            test_filters: vec!["test_deep_calc_8brain_alphazero_o1_and_coevolution"],
            oracles: vec!["U:deep(brains)", "U:deep(brains_bench)"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![
                e("deep_calc_core", "guidance", 0.85),
                e("sc_top_runs", "directives", 0.8),
            ],
        },
        CouplingNode {
            id: "sc_top_runs".into(),
            owner: "crates/stackc-bot/src/bin/sc_top_runs.rs,crates/stackc-bot/src/deep_cli_ops.rs,crates/stackc-ai/src/msop_planner.rs".into(),
            test_filters: vec!["sc_top_runs_multi_subsystem", "opt", "altbt", "deep_calc"],
            oracles: vec!["U:scan(fast)", "U:deep(status)", "U:arch(status)"],
            sae_targets: vec![],
            needs_visual: false,
            out_edges: vec![],
        },
    ]
}

pub fn compute_impact(seeds: &[String]) -> ImpactReport {
    let nodes = build_coupling_graph();
    let idx_of: HashMap<String, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.clone(), i))
        .collect();

    let mut visited = BTreeSet::new();
    let mut q = VecDeque::new();
    let mut clean_seeds = Vec::new();
    for s in seeds {
        let key = s.trim().to_ascii_lowercase();
        if let Some(&ni) = idx_of.get(&key) {
            clean_seeds.push(nodes[ni].id.clone());
            if visited.insert(ni) {
                q.push_back(ni);
            }
        }
    }
    while let Some(u) = q.pop_front() {
        for edge in &nodes[u].out_edges {
            if let Some(&v) = idx_of.get(&edge.to) {
                if visited.insert(v) {
                    q.push_back(v);
                }
            }
        }
    }

    // Kahn's topological ordering within the impacted subgraph
    let mut indeg: HashMap<usize, usize> = visited.iter().map(|&i| (i, 0usize)).collect();
    for &u in &visited {
        for edge in &nodes[u].out_edges {
            if let Some(&v) = idx_of.get(&edge.to) {
                if visited.contains(&v) {
                    *indeg.entry(v).or_insert(0) += 1;
                }
            }
        }
    }
    let mut waves = Vec::new();
    let mut ready: Vec<usize> = indeg
        .iter()
        .filter(|(_, d)| **d == 0)
        .map(|(&u, _)| u)
        .collect();
    ready.sort();
    while !ready.is_empty() {
        let cur_wave: Vec<String> = ready.iter().map(|&u| nodes[u].id.clone()).collect();
        waves.push(cur_wave);
        let mut next_ready = Vec::new();
        for &u in &ready {
            for edge in &nodes[u].out_edges {
                if let Some(&v) = idx_of.get(&edge.to) {
                    if let Some(d) = indeg.get_mut(&v) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            next_ready.push(v);
                        }
                    }
                }
            }
        }
        next_ready.sort();
        next_ready.dedup();
        ready = next_ready;
    }

    let mut impacted_nodes = Vec::new();
    let mut repack_set = BTreeSet::new();
    let mut filter_set = BTreeSet::new();
    let mut oracle_set = BTreeSet::new();
    let mut needs_visual_audit = false;
    for &u in &visited {
        let nd = &nodes[u];
        impacted_nodes.push(nd.id.clone());
        for &b in &nd.sae_targets {
            repack_set.insert(b.to_string());
        }
        for &f in &nd.test_filters {
            filter_set.insert(f.to_string());
        }
        for &o in &nd.oracles {
            oracle_set.insert(o.to_string());
        }
        if nd.needs_visual {
            needs_visual_audit = true;
        }
    }
    ImpactReport {
        seeds: clean_seeds,
        impacted_nodes,
        waves,
        repack_bundles: repack_set.into_iter().collect(),
        test_filters: filter_set.into_iter().collect(),
        oracles: oracle_set.into_iter().collect(),
        needs_visual_audit,
    }
}


pub fn format_graph_output(rep: &ImpactReport, idx: usize) -> String {
    let waves_str: Vec<String> = rep
        .waves
        .iter()
        .enumerate()
        .map(|(wi, w)| format!("W{}:{}", wi + 1, w.join("+")))
        .collect();
    format!(
        "{}|U|GRAPH|seeds=[{}]|impacted=[{}]({})|waves=[{}]|repack=[{}]|tests=[{}]|oracles=[{}]|visual={}",
        idx,
        rep.seeds.join(","),
        rep.impacted_nodes.join(","),
        rep.impacted_nodes.len(),
        waves_str.join(";"),
        rep.repack_bundles.join(","),
        rep.test_filters.join(","),
        rep.oracles.join(";"),
        if rep.needs_visual_audit { "Y" } else { "N" }
    )
}
