//! `pups-probe` — the P1 format-census instrument (plan 001).
//!
//! `--selftest` builds + parses a synthetic GGUF in memory (license-free
//! proof the reader works). With a path, prints the header census of a real
//! file: architecture, alignment, KV table, and the tensor inventory grouped
//! by name family (the expert/Engram packing census reads this).

use riir_infer_watch::gguf::{self, KvValue};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--selftest") {
        let img = gguf::synthetic_fixture();
        let h = gguf::parse(&img).expect("selftest fixture must parse");
        println!(
            "selftest OK: v{} · {} kv · {} tensor · arch={:?}",
            h.version,
            h.kv_count,
            h.tensor_count,
            h.architecture()
        );
        return;
    }
    let path = match args
        .iter()
        .position(|a| !a.starts_with('-') && a != "pups-probe")
    {
        Some(i) => &args[i],
        None => {
            eprintln!("usage: pups-probe <file.gguf> [--tensors N] | --selftest");
            std::process::exit(2);
        }
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        // std::fs::read would pull the whole ~16 GB file into RAM; the census
        // needs only the head. Read a bounded window (4 MiB) — every header
        // plane seen in practice is far below it; a larger header refuses loud.
        Err(e) => {
            eprintln!("⛔ open {path}: {e}");
            std::process::exit(1);
        }
    };
    let head_len = bytes.len().min(4 * 1024 * 1024);
    let h = match gguf::parse(&bytes[..head_len]) {
        Ok(h) => h,
        // A truncated-window failure on a real file means the header plane is
        // bigger than the window — rerun with a bigger window, never guess.
        Err(e) if e.0.contains("truncated") && bytes.len() > head_len => {
            eprintln!(
                "⛔ header plane exceeds the 4 MiB window ({e}) — rerun with a bigger window"
            );
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("⛔ {path}: {e}");
            std::process::exit(1);
        }
    };

    println!("file: {path}");
    println!(
        "gguf v{} · {} tensors · {} kv · data starts @ {} · alignment {}",
        h.version,
        h.tensor_count,
        h.kv_count,
        h.data_start,
        h.alignment()
    );
    if let Some(arch) = h.architecture() {
        println!("architecture: {arch}");
    }
    for (k, v) in &h.kvs {
        match v {
            // Long string arrays render as counts only (the census reads shapes).
            KvValue::Array(_, _) => println!("  {k} = {v}"),
            KvValue::String(s) if s.len() > 96 => {
                println!("  {k} = \"{}…\" ({}B)", &s[..96], s.len())
            }
            _ => println!("  {k} = {v}"),
        }
    }

    let max_tensors = args
        .iter()
        .position(|a| a == "--tensors")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(40);
    println!("tensors (first {max_tensors} of {}):", h.tensors.len());
    for t in h.tensors.iter().take(max_tensors) {
        let dims = t
            .dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("×");
        println!("  [{}] {} {:?} ({})", t.ggml_type, t.name, dims, t.n_dims);
    }
    // Name-family census: the split points the packing questions hang on.
    let mut families: Vec<(String, usize)> = Vec::new();
    for t in &h.tensors {
        let fam = t.name.split('.').take(3).collect::<Vec<_>>().join(".");
        match families.iter_mut().find(|(f, _)| *f == fam) {
            Some((_, n)) => *n += 1,
            None => families.push((fam, 1)),
        }
    }
    families.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!("tensor name families (top 20):");
    for (f, n) in families.iter().take(20) {
        println!("  {n:5} × {f}.*");
    }
}
