//! Thin `stackc_lm` facade bridge for `hyper_rwkv_engine` and `hyper_rwkv_facade`.
//!
//! Keeps `hyper_rwkv_engine.rs` and `bin/hyper_rwkv_chat.rs` well below `fan_out <= 10`
//! (`cycles = 0`, zero `.unwrap()`).

pub use stackc_lm::deep_aisat_encoder::{aisat_encode_knowledge_packet, AISAT_STATE_DIM};
pub use stackc_lm::deep_causal_memory::{
    cm_check_nogood, cm_load_store, cm_record_episode, cm_record_nogood, cm_save_store,
    cm_verify_consistency_sat,
};
pub use stackc_lm::deep_latent_think::{
    lm4_shared_latent_think, lt_load_or_init_bridge, lt_save_bridge, lt_train_bridge_and_ties,
    LatentThoughtPacket64, SharedLatentBridge, StoredLatentThought, LT_DIM,
};
pub use stackc_lm::deep_lm4_256m::{load_or_seed_lm4, save_lm4_checkpoint};
pub use stackc_lm::deep_neural_core::slerp_4d_glome_slice;
pub use stackc_lm::deep_rwkv7_bt2r_runner::{
    reload_cached_rwkv7_coder_lora, rwkv7_native_advance_state_bytes,
    rwkv7_native_continue_chat_from_state, rwkv7_native_extract_hidden_and_logits,
    rwkv7_native_latent_chat_generate_rich, rwkv7_native_latent_chat_generate_with_state,
    rwkv7_native_tokenize_ids,
};
pub use stackc_lm::deep_rwkv7_train::{
    rwkv_tr_load_or_init_lora, rwkv_tr_save_lora, RWKV_TR_HIDDEN_DIM, RWKV_TR_LORA_RANK,
    RWKV_TR_VOCAB_HEAD,
};
pub use stackc_lm::deep_rwkv7_train_ptx::rwkv_ptx_train_lora_step;
pub use stackc_lm::deep_sfb_jspace::{
    sfb_load_or_init_base, sfb_possm_orthogonal_steers, sfb_possm_resonance_fuse,
    sfb_route_top_k_wormholes, sfb_save_base, HolographicSkipBus, SfbBarrierField,
    SfbBridgeSimplex, SfbSimplicialBase,
};
