//! riir-infer-watch — on-device streaming inference POC for ternary-MoE +
//! lookup-memory models (Pack of Pups on Apple Watch).
//!
//! Charter: read the ternary weights, stream them, run the forward, measure it
//! on the watch. Zero sibling cargo deps — `std`-only core (leaf law). The
//! watchOS app-shell glue (Swift) lives outside this core; see BOUNDARY.md.
//!
//! Modules:
//! - [`gguf`] — minimal GGUF header reader (header + KV walk + tensor table),
//!   the P1 format census instrument. Data sections are never read.

pub mod gguf;
