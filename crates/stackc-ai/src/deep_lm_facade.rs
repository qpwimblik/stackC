//! Acyclic Layer-2 Facade over the 4+4 x 256 MiB O(1) LM system, 4 GiB training corpus vault,
//! and secondary self-evolution harness (`fan_out = 3`, `cycles = 0`).

pub use crate::deep_ai_harness;
pub use stackc_lm::deep_ai_router;
pub use stackc_lm::deep_lm4_256m;
pub use stackc::deep_lm4_cuda;
pub use stackc_lm::deep_lm_corpus;
pub use stackc::deep_lm_infer_opt;
pub use stackc_lm::deep_lm_tps;
pub use stackc_lm::deep_neural_notes;
pub use stackc_lm::deep_rag;
pub use stackc_lm::deep_work_brew;

pub use crate::deep_ai_harness::{
    connect_prompt_through_deep_calc, format_harness_compact, load_or_seed_harness_state,
    run_secondary_harness_step, HarnessCycleReport, PromptBridgeResult, SecondaryHarnessState,
};
pub use stackc_lm::deep_lm4_256m::{
    benchmark_lm4_256m, format_lm4_compact, infer_all_4_mains_o1, load_or_seed_lm4,
    read_lm4_summary, run_lm4_train_and_merge_step, run_lm4_vision_looped_experiment,
    save_lm4_checkpoint, LM4_REPORT_FILE, LM_BANK_BYTES,
};
pub use stackc_lm::deep_lm_corpus::{
    curate_training_corpus, load_vault_state, CurationReport, LM_NET_MAX_BPS, LM_VAULT_MAX_BYTES,
};
pub use stackc_lm::deep_rag::{
    baltrit64_text_signature, benchmark_vault_rag, format_rag_context_block,
    map_focus_to_rag_domain, pack_context_for_inkling_baltrit64, pack_context_for_rwkv_baltrit64,
    retrieve_vault_rag_baltrit64, snapshot_rag_telemetry, BalTrit64, RagBenchReport, RagShardHit,
    RagTelemetrySnapshot,
};
pub use stackc_lm::deep_lm_tps::{
    format_tps_rate, format_tps_subline, record_lm_tps_sample, set_tps_workspace, snapshot_lm_tps,
    LmTpsKind, LmTpsSnapshot, ModelTpsStats,
};
pub use stackc_lm::deep_neural_notes::{
    distill_neural_notes_from_workspace, format_neural_notes_block, load_neural_notes,
    record_neural_note, retrieve_neural_notes, summarize_neural_notes, NeuralNote,
    NeuralNotesSummary, MAX_NEURAL_NOTES_BYTES,
};
pub use stackc_lm::deep_work_brew::{
    active_work_yield_reason, focus_to_evolve_track, focus_to_lm4_domain,
    format_work_brew_compact, load_work_brew_state, normalize_brew_focus,
    record_brew_cycle_completed, record_work_yield, release_work_lease_for_brewing,
    reset_prompt_watermark, set_brew_focus, touch_work_lease, WorkBrewState,
    DEFAULT_BRIEF_LEASE_SECS, DEFAULT_INTERACTIVE_LEASE_SECS,
};
