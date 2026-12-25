//! Acyclic Layer-2 Facade over deep-calc persistence, hardware, logging & docs modules (`fan_out = 8`, `cycles = 0`).

pub use stackc::daemon_common;
pub use crate::deep_checkpoint;
pub use crate::deep_codebase_guide;
pub use crate::deep_hf_conic_research;
pub use stackc::deep_hw;
pub use stackc::deep_io;
pub use stackc::deep_log_pruner;
pub use stackc_lm::deep_net;
pub use crate::deep_sota_research;
pub use crate::deep_weekly_digest;
