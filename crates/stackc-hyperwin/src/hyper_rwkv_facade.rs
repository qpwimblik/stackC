//! Thin facade boundary decoupling `bin/hyper_rwkv_chat.rs` from internal `hyper_rwkv_*` modules.
//!
//! Drops `bin/hyper_rwkv_chat.rs` coupling from `fan_out = 13` to `<= 5` (`cycles = 0`).

pub use crate::hyper_rwkv_assist::{
    format_tps, load_assist_bot_status, train_and_judge_assist_bot, AssistBotStatus,
    HYPER_RWKV_ASSIST_MEM_CAP_BYTES,
};
pub use crate::hyper_rwkv_doc::extract_document_text;
pub use crate::hyper_rwkv_engine::{
    coherence_score, consolidate_online_learning_now, generate_latent_reply_with_opts,
    LatentThinkMode,
};
pub use crate::hyper_rwkv_learn::{
    lower_current_thread_priority, run_continuous_learn_cycle, ContinuousLearnConfig,
    LearnRateLimiter, HYPER_RWKV_LEARN_CYCLE_PAUSE_SECS, HYPER_RWKV_LEARN_MAX_BYTES_PER_SEC,
};
pub use crate::hyper_rwkv_lm_bridge::{lt_load_or_init_bridge, rwkv_tr_load_or_init_lora};
pub use crate::hyper_rwkv_mem16m::{load_thread_16m_stats, HYPER_RWKV_16M_MAX_TOKENS};
pub use crate::hyper_rwkv_memory::{
    clear_chat_documents, compute_memory_stats, consolidate_discussion_turn_with_cap,
    create_chat, default_rwkv_data_root, delete_chat, ingest_document_into_chat, list_chats,
    load_chat, load_chat_memory, retrieve_fixed_rag, save_chat, ChatMessage, ChatSession,
    ChatSummary,
};
pub use crate::hyper_rwkv_setup::{
    init_isolated_rwkv_vault, provision_second_rwkv, rwkv_bt7_path, rwkv_model_ready,
    ProvisionOptions,
};
