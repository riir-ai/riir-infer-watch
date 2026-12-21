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
//! - [`json`] — minimal JSON value + parser (pack.json, safetensors headers,
//!   the parity manifest).
//! - [`safetensors`] — minimal safetensors reader (header walk + ranged reads).
//! - [`pack`] — the native Pack-of-Pups packing reader (ternary / expert /
//!   lookup / q8 decode), verified against `unpack.py` by the parity cell.
//! - [`stream`] — the P3 streaming instrument's core (bench 003): one source
//!   of truth, two front ends (the `p3-stream` bin + the shell FFI entry).
//! - [`ffi`] — the watchOS app shell's C-ABI seam (plan 001 P4; host plumbing
//!   only, never substrate).

pub mod ffi;
pub mod gguf;
pub mod json;
pub mod pack;
pub mod safetensors;
pub mod stream;
