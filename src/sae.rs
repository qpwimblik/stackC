//! Stage 0 wrapper for the zero-crate SAE1 security, compression, SHA-256,
//! strict file-safety validation, and pure-Rust local SQLite engine.

pub const SC_SANDBOX_STRICT: bool = false;

include!("../selfhost/sae_runtime.rs");
include!("../selfhost/hypersat_runtime.rs");
include!("../selfhost/color3_runtime.rs");
