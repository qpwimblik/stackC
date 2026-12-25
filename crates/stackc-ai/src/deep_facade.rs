//! Acyclic Layer-2 Facade over deep-calc intelligence & optimization modules (`fan_out = 9`, `cycles = 0`).
//! Keeps callers below coupling-hub fan-out thresholds (`<= 10`) while maintaining zero module cycles.

pub use crate::deep_alpha_evolve;
pub use crate::deep_arch_audit;
pub use crate::deep_brains;
pub use crate::deep_bug_hunt;
pub use crate::deep_coworkers;
pub use crate::deep_neural_pipe;
pub use crate::deep_neural_quests;
pub use crate::deep_opt_missions;
pub use crate::deep_rolling_work;
pub use crate::eccentricity_journal;

pub use crate::deep_alpha_evolve::{
    build_track_sc_probe_ops, force_roll_alpha_evolve_week, format_alpha_evolve_compact,
    load_or_seed_alpha_evolve, probe_desktop_ai, prune_alpha_evolve_demand_cmd,
    query_desktop_ai, query_rwkv_assist_brief, query_rwkv_assist_brief_res,
    read_alpha_evolve_summary, resolve_sc_top_runs_exe, run_alpha_evolve_step,
    sc_top_runs_ai_cheatsheet, unprune_alpha_evolve_tracks, ALPHA_EVOLVE_FILE,
    ALPHA_EVOLVE_SUBPROC_ENV,
};
pub use crate::deep_arch_audit::{
    format_arch_audit_compact, load_arch_audit_state, run_codebase_arch_audit, ARCH_UPGRADES_FILE,
};
pub use crate::deep_brains::{
    benchmark_o1_and_16mb_brains, format_brains_compact, read_brains_summary, run_brains_cycle,
    BRAINS_REPORT_FILE,
};
pub use crate::deep_coworkers::{
    benchmark_coworkers_32bit, format_coworkers_compact, read_coworkers_summary, run_coworkers_cycle,
    COWORKERS_REPORT_FILE,
};
pub use crate::deep_bug_hunt::{
    format_bug_hunt_compact, load_bug_hunt_state, run_codebase_bug_hunt, BUG_FIXES_FILE,
};
pub use crate::deep_neural_pipe::{
    enqueue_pipe_request, format_pipe_status, promote_pipe_tasks, select_next_pipe_tasks,
    sync_and_score_neural_pipe,
};
pub use crate::deep_neural_quests::{format_neural_status, sync_and_score_neural_quests};
pub use crate::deep_opt_missions::{
    format_missions_compact, load_or_seed_opt_missions, prune_stagnant_missions, read_good_results,
    read_good_results_summary, seed_opt_missions, unprune_missions,
};
pub use crate::deep_rolling_work::{
    add_or_upsert_custom_work, format_rolling_work_compact, load_or_seed_rolling_work,
    reset_rolling_work, roll_work_now, update_work_item_kv, ROLLING_WORK_FILE,
};
pub use crate::eccentricity_journal::{
    append_journal_entry, explore_eccentricities, format_campaign_compact,
    format_eccentricity_lines, load_or_seed_campaign, read_journal_summary, seed_campaign,
};
