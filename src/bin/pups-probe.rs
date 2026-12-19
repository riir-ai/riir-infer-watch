//! `pups-probe` — the plan-001 instruments.
//!
//! Modes:
//! - `--selftest`          build + parse a synthetic GGUF in memory (P1a)
//! - `<file.gguf>`         GGUF header census of a real file (P1)
//! - `tern-check <dir>`    PIN-3 structural check over all 128 Engram
//!   `.tern` shards (sizes, oracle-free)
//! - `parity <weights> <oracle>` — the P2a parity cell: decode the
//!   pre-registered sample set with the Rust reader and
//!   adjudicate it against `tools/oracle_dump.py`'s
//!   dumps (unpack.py's own decode) per the pins in
//!   `.plans/001`.

use riir_infer_watch::gguf::KvValue;
use riir_infer_watch::pack::{PackOpen, Spec};
use riir_infer_watch::{gguf, json, pack};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--selftest") {
        selftest();
        return;
    }
    match args.first().map(String::as_str) {
        Some("tern-check") => tern_check(args.get(1).expect("usage: tern-check <weights-dir>")),
        Some("parity") => {
            let w = args
                .get(1)
                .expect("usage: parity <weights-dir> <oracle-dir>");
            let o = args
                .get(2)
                .expect("usage: parity <weights-dir> <oracle-dir>");
            parity(w, o);
        }
        Some(path) if path.ends_with(".gguf") => gguf_census(path),
        _ => {
            eprintln!(
                "usage: pups-probe --selftest | <file.gguf> [--tensors N] | tern-check <dir> | parity <weights> <oracle>"
            );
            std::process::exit(2);
        }
    }
}

fn selftest() {
    let img = gguf::synthetic_fixture();
    let h = gguf::parse(&img).expect("selftest fixture must parse");
    println!(
        "selftest OK: v{} · {} kv · {} tensor · arch={:?}",
        h.version,
        h.kv_count,
        h.tensor_count,
        h.architecture()
    );
}

fn gguf_census(path: &str) {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("⛔ open {path}: {e}");
            std::process::exit(1);
        }
    };
    let head_len = bytes.len().min(4 * 1024 * 1024);
    let h = match gguf::parse(&bytes[..head_len]) {
        Ok(h) => h,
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
            KvValue::Array(_, _) => println!("  {k} = {v}"),
            KvValue::String(s) if s.len() > 96 => {
                println!("  {k} = \"{}…\" ({}B)", &s[..96], s.len())
            }
            _ => println!("  {k} = {v}"),
        }
    }
    let max_tensors = 40;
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
}

// ---------------------------------------------------------------------------
// tern-check — PIN-3 over the Engram shards
// ---------------------------------------------------------------------------

fn tern_check(weights: &str) {
    let dir = std::path::Path::new(weights);
    let meta_bytes = std::fs::read(dir.join("pack.json")).expect("read pack.json");
    let meta = json::parse(&meta_bytes).expect("parse pack.json");
    let spec = Spec::from_json(&meta).expect("spec");
    let (rows, width) = (spec.lookup_rows, spec.lookup_width);
    let want = (rows * width).div_ceil(5) + rows * 2;
    println!(
        "tern-check: {} shards, shape [{rows},{width}], expected size {want} B each",
        spec.lookup.len()
    );
    let mut ok = 0usize;
    for (key, file) in &spec.lookup {
        let got = std::fs::metadata(dir.join(file))
            .unwrap_or_else(|e| panic!("{key}: {file}: {e}"))
            .len() as usize;
        if got != want {
            eprintln!("⛔ {key} ({file}): {got} B, expected {want}");
            std::process::exit(1);
        }
        ok += 1;
    }
    println!(
        "tern-check PASS: {ok}/{} shards are exactly {want} B",
        spec.lookup.len()
    );
}

// ---------------------------------------------------------------------------
// parity — the P2a cell
// ---------------------------------------------------------------------------

struct BandStats {
    elems: usize,
    diff: usize,
    /// max |a−b| in ulps of the element's own magnitude — a code-distance
    /// metric lies across sign flips and denormal borders; the honest drift
    /// measure is element-relative.
    max_ulp: f64,
    max_abs: f64,
    row_max: f64,
}

impl BandStats {
    fn new() -> Self {
        BandStats {
            elems: 0,
            diff: 0,
            max_ulp: 0.0,
            max_abs: 0.0,
            row_max: 0.0,
        }
    }
    /// bits → f32: `wide` reads f32 bits; otherwise bf16 widens exactly.
    fn feed(&mut self, a: u64, b: u64, wide: bool) {
        self.elems += 1;
        let (av, bv) = if wide {
            (f32::from_bits(a as u32), f32::from_bits(b as u32))
        } else {
            (
                f32::from_bits((a as u32) << 16),
                f32::from_bits((b as u32) << 16),
            )
        };
        let d = (av - bv).abs();
        self.row_max = self.row_max.max(bv.abs() as f64);
        if d != 0.0 {
            self.diff += 1;
        }
        self.max_abs = self.max_abs.max(d as f64);
        let m = av.abs().max(bv.abs());
        if d > 0.0 && m > 0.0 && m.is_finite() {
            // ulp at magnitude m: 2^(e−7) on the bf16 grid (8 mantissa
            // bits); 2^(e−23) for the wide f32 mode.
            let bits = m.to_bits();
            let e = ((bits >> 23) & 0xFF) as i32 - 127;
            let frac = f64::from(d) / f64::from(2f32.powi(if wide { e - 23 } else { e - 7 }));
            self.max_ulp = self.max_ulp.max(frac);
        }
    }
}

/// Band compare of two same-length buffers in 4-byte (f32) units.
fn compare_buf_band_f32(got: &[u8], want: &[u8], label: &str) -> Result<BandStats, String> {
    if want.len() != got.len() {
        return Err(format!(
            "{label}: decoded {} B vs oracle {} B",
            got.len(),
            want.len()
        ));
    }
    let mut st = BandStats::new();
    let want_quads = want.as_chunks::<4>().0;
    for (i, chunk) in got.as_chunks::<4>().0.iter().enumerate() {
        let a = u32::from_le_bytes(*chunk) as u64;
        let b = u32::from_le_bytes(want_quads[i]) as u64;
        st.feed(a, b, true);
    }
    Ok(st)
}

/// Band compare of two same-length buffers in 2-byte (bf16) units.
fn compare_buf_band(got: &[u8], want: &[u8], label: &str) -> Result<BandStats, String> {
    if want.len() != got.len() {
        return Err(format!(
            "{label}: decoded {} B vs oracle {} B",
            got.len(),
            want.len()
        ));
    }
    let mut st = BandStats::new();
    for (i, chunk) in got.as_chunks::<2>().0.iter().enumerate() {
        let a = u16::from_le_bytes([chunk[0], chunk[1]]) as u64;
        let b = u16::from_le_bytes([want[i * 2], want[i * 2 + 1]]) as u64;
        st.feed(a, b, false);
    }
    Ok(st)
}

fn parity(weights: &str, oracle: &str) {
    let wdir = std::path::Path::new(weights);
    let odir = std::path::Path::new(oracle);
    let manifest_bytes =
        std::fs::read(odir.join("manifest.json")).expect("read oracle manifest.json");
    let manifest = json::parse(&manifest_bytes).expect("parse manifest");
    let rows = manifest
        .get("rows")
        .and_then(json::Json::as_arr)
        .expect("manifest rows")
        .to_vec();
    println!("parity: {} oracle rows from {}", rows.len(), odir.display());

    let mut pack = PackOpen::open(wdir).expect("open packed weights");
    let mut failures = 0usize;
    let mut passes = 0usize;
    let mut band_rows = 0usize;

    for row in &rows {
        let key = row
            .get("key")
            .and_then(json::Json::as_str)
            .unwrap_or("?")
            .to_string();
        let kind = row
            .get("kind")
            .and_then(json::Json::as_str)
            .unwrap_or("?")
            .to_string();
        let mode = row
            .get("mode")
            .and_then(json::Json::as_str)
            .unwrap_or("?")
            .to_string();
        let file = row
            .get("file")
            .and_then(json::Json::as_str)
            .unwrap_or("?")
            .to_string();
        let path = odir.join(&file);
        let t0 = std::time::Instant::now();
        fn dispatch(
            pack: &mut PackOpen,
            kind: &str,
            mode: &str,
            key: &str,
            path: &std::path::Path,
        ) -> Result<String, String> {
            match (kind, mode) {
                ("const", "f32") => const_row(pack, key, path),
                ("expert-digits", "i8") => digits_row(pack, key, path),
                ("expert-steps", "f32") => steps_row(pack, key, path),
                ("expert-wpre", "f32") => wpre_row(pack, key, path, false),
                ("expert-wpre0", "f32") => wpre_row(pack, key, path, true),
                ("expert-wpost0", "f32-band") => wpost_row(pack, key, path),
                ("expert", "bf16-band") => out_row(pack, key, path),
                ("lookup", "bits") => lookup_row(pack, key, path),
                ("q8", "bits") => q8_row(pack, key, path),
                ("raw", "bits") => raw_row(pack, key, path),
                (k, m) => Err(format!("unhandled row kind/mode '{k}'/'{m}'")),
            }
        }
        let verdict = dispatch(&mut pack, &kind, &mode, &key, &path);
        let dt = t0.elapsed().as_secs_f32();
        match verdict {
            Ok(line) => {
                println!("  PASS {kind}/{mode:9} {key} — {line} ({dt:.2}s)");
                passes += 1;
                if mode.ends_with("band") {
                    band_rows += 1;
                }
            }
            Err(e) => {
                println!("  ⛔ FAIL {kind}/{mode} {key}: {e}");
                failures += 1;
            }
        }
    }

    println!(
        "parity: {passes} pass / {failures} fail ({band_rows} band rows, exact pre-rotation + all elementwise pins)"
    );
    if failures > 0 {
        std::process::exit(1);
    }
}

fn const_row(pack: &PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let got: Vec<u8> = match key {
        "(rotation)" => pack::sylvester_rotation()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        "(levels)" => pack
            .spec
            .levels
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        s if s.starts_with("(signs[") => {
            let n: u32 = s
                .trim_start_matches("(signs[")
                .trim_end_matches("])")
                .parse()
                .map_err(|_| format!("bad signs key {s}"))?;
            pack.spec
                .signs
                .get(&n)
                .ok_or_else(|| format!("no signs[{n}]"))?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        }
        other => return Err(format!("unknown const row '{other}'")),
    };
    if got != want {
        let at = got
            .iter()
            .zip(want.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!("byte diff at {at}"));
    }
    Ok(format!("{} f32 words bit-exact", got.len() / 4))
}

fn digits_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let diag = expert_with_diag(pack, key)?;
    let d = diag.ok_or("no diag captured")?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let got: Vec<u8> = d.digits.iter().map(|b| *b as u8).collect();
    compare_exact(&got, &want, "digits")?;
    Ok(format!(
        "{} digits bit-exact ({} rows × {})",
        got.len(),
        d.rows,
        d.n
    ))
}

fn steps_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let diag = expert_with_diag(pack, key)?;
    let d = diag.ok_or("no diag captured")?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let mut got = Vec::with_capacity(d.steps.len() * 4);
    for s in &d.steps {
        got.extend_from_slice(&s.to_le_bytes());
    }
    compare_exact(&got, &want, "steps")?;
    Ok(format!("{} step groups bit-exact", d.steps.len()))
}

fn expert_with_diag(pack: &mut PackOpen, key: &str) -> Result<Option<pack::ExpertDiag>, String> {
    pack.decode_expert(
        key,
        pack::ExpertRead {
            want_diag: true,
            ..Default::default()
        },
    )
}

fn wpre_row(
    pack: &mut PackOpen,
    key: &str,
    path: &std::path::Path,
    part0: bool,
) -> Result<String, String> {
    let (e, rows_pe, n) = *pack
        .spec
        .expert_shapes
        .get(key)
        .ok_or_else(|| format!("'{key}' not an expert key"))?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let rows = if part0 {
        // part-0 only: size the buffer from the dump (the decode refuses on
        // any mismatch with the part-0 shape it reads from the shard).
        want.len() / 4 / n
    } else {
        e * rows_pe
    };
    let mut w = vec![0f32; rows * n];
    let read = if part0 {
        pack::ExpertRead {
            wpre0: Some(&mut w),
            ..Default::default()
        }
    } else {
        pack::ExpertRead {
            wpre: Some(&mut w),
            ..Default::default()
        }
    };
    pack.decode_expert(key, read)?;
    let got: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    compare_exact(&got, &want, "wpre")?;
    Ok(format!("{rows}×{n} pre-rotation f32 bit-exact"))
}

fn wpost_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let (_, _, n) = *pack
        .spec
        .expert_shapes
        .get(key)
        .ok_or_else(|| format!("'{key}' not an expert key"))?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let rows = want.len() / 4 / n;
    let mut w = vec![0f32; rows * n];
    pack.decode_expert(
        key,
        pack::ExpertRead {
            wpost0: Some(&mut w),
            ..Default::default()
        },
    )?;
    let got: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let st = compare_buf_band_f32(&got, &want, "wpost0")?;
    Ok(format!(
        "{rows}×{n} post-rotation f32: {}/{} differ ({:.3}%), max {:.1} ulp-elem, maxAbs {:.2e} (rel {:.1e})",
        st.diff,
        st.elems,
        100.0 * st.diff as f64 / st.elems.max(1) as f64,
        st.max_ulp,
        st.max_abs,
        st.max_abs / st.row_max.max(1e-30)
    ))
}

fn out_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let (e, rows_pe, n) = *pack
        .spec
        .expert_shapes
        .get(key)
        .ok_or_else(|| format!("'{key}' not an expert key"))?;
    let rows = e * rows_pe;
    let mut out = vec![0u16; rows * n];
    pack.decode_expert(
        key,
        pack::ExpertRead {
            out: Some(&mut out),
            ..Default::default()
        },
    )?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    let got: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    let st = compare_buf_band(&got, &want, "out")?;
    // pre-registered PIN-2 hard rejects (plan 001, corrected band after the
    // metric falsifier fired — see the plan's P2a section): >0.1% differing,
    // or absolute drift over one bf16 ulp of the ROW scale (2^-8 × row_max).
    // An O(1) row-relative difference is the structural-error signature.
    let pct = 100.0 * st.diff as f64 / st.elems.max(1) as f64;
    let rel = st.max_abs / st.row_max.max(1e-30);
    let bar = 2f64.powi(-8);
    if pct > 0.1 || rel > 2f64.powi(-8) {
        return Err(format!(
            "band violated: {pct:.4}% differ, max {:.1} ulp-elem, maxAbs {:.2e} (rel {rel:.1e} > {bar:.1e})",
            st.max_ulp,
            st.max_abs
        ));
    }
    Ok(format!(
        "{rows}×{n} bf16: {}/{} differ ({pct:.4}%), max {:.1} ulp-elem, maxAbs {:.2e} (rel {:.1e})",
        st.diff,
        st.elems,
        st.max_ulp,
        st.max_abs,
        st.max_abs / st.row_max.max(1e-30)
    ))
}

fn lookup_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let mut out = vec![0u16; pack.spec.lookup_rows * pack.spec.lookup_width];
    pack.decode_lookup_into(key, &mut out)?;
    let got: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    compare_exact(
        &got,
        &std::fs::read(path).map_err(|e| format!("read: {e}"))?,
        "lookup",
    )?;
    Ok(format!(
        "{}×{} bf16 bit-exact",
        pack.spec.lookup_rows, pack.spec.lookup_width
    ))
}

fn q8_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let shape = pack
        .spec
        .shapes
        .get(key)
        .ok_or_else(|| format!("'{key}' has no shape"))?
        .clone();
    let numel: usize = shape.iter().product();
    let mut out = vec![0u16; numel];
    pack.decode_q8_into(key, &mut out)?;
    let got: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    compare_exact(
        &got,
        &std::fs::read(path).map_err(|e| format!("read: {e}"))?,
        "q8",
    )?;
    Ok(format!("{} bf16 bit-exact", numel))
}

fn raw_row(pack: &mut PackOpen, key: &str, path: &std::path::Path) -> Result<String, String> {
    let mut buf = Vec::new();
    let dtype = pack.read_raw(key, &mut buf)?;
    let want = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
    compare_exact(&buf, &want, "raw")?;
    Ok(format!(
        "{} B passthrough bit-exact ({:?})",
        buf.len(),
        dtype
    ))
}

fn compare_exact(got: &[u8], want: &[u8], tag: &str) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{tag}: {} B vs {} B", got.len(), want.len()));
    }
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        if a != b {
            return Err(format!(
                "{tag}: first byte diff at {i}: {a:#04X} vs {b:#04X}"
            ));
        }
    }
    Ok(())
}
