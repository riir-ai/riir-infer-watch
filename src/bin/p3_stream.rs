//! The P3 streaming instrument's CLI front end (usage unchanged; the core
//! moved verbatim to `crate::stream` at the P4 shell handover — bench-003's
//! instrument, one source of truth, two front ends).
//!
//! usage: p3-stream <pack-dir> [steps] (default 12; postures run in order)

use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack_dir = args.first().expect("usage: p3-stream <pack-dir> [steps]").clone();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12);
    let report: Option<PathBuf> = std::env::var("P3_REPORT").ok().map(PathBuf::from);
    let csv = riir_infer_watch::stream::run(&pack_dir, steps, report.as_deref());
    println!("{csv}");
}
