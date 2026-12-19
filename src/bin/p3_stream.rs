//! `p3-stream` — the P3 streaming cell (plan 001, bench 003).
//!
//! Measures the expert-STREAMING subsystem on m3: per decode step, each of 40
//! layers selects 8 experts, streams their payload row spans straight from
//! the pack's safetensors shards (ranged reads, no expert residency), decodes
//! with the fast LEG-4 kernel (`decode_row_wpre_fast` — signs in the row,
//! Hadamard on the activation once per layer; bench 002's in-band diagnostic
//! form) and dots against deterministic synthetic activations. The Engram
//! side streams a row window from a rotating lookup shard per step. This is
//! the storage/decode/throughput subsystem cell — NOT a full-model forward
//! (the plan's honest-scope note).
//!
//! Postures:
//! - `stream`  — no cache, worst-case locality (seeded distinct 8 of 256).
//! - `prefill` — 32-token batched dots over the stream posture (one decode
//!   pass per weight row against B activation columns — the real prefill
//!   economics).
//! - `cache`   — global LRU payload cache (512 entries ≈ 0.56 GB), hot-set
//!   selection (64 hot experts per layer, p_hot 0.6) targeting ~60% hits.
//!
//! usage: p3-stream <pack-dir> [steps] (default 12; postures run in order)

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use riir_infer_watch::pack::{
    bf16_bits, decode_row_wpre_fast, read_f16_le, rotation_scale, tern_digit, wht512,
    ExpertRowLayout, PackOpen, SpanRead,
};
use riir_infer_watch::safetensors::Dtype;

const N_LAYERS: usize = 40;
const N_EXPERT: usize = 256;
const TOP_K: usize = 8;
const N_WORKERS: usize = 8;
const HOT_SET: usize = 64;
const P_HOT_NUM: u64 = 6;
const P_HOT_DEN: u64 = 10;
const CACHE_ENTRIES: usize = 512;
const LOOKUP_ROWS_PER_STEP: usize = 64;
const LOOKUP_WIDTH: usize = 128;
const GU_ROWS_PE: usize = 1024; // gate_up rows per expert (512 gate + 512 up)
const DN_ROWS_PE: usize = 2048; // down rows per expert
const N_FF: usize = 512;
const N_EMBD: usize = 2048;
const BATCH: usize = 32;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let pack_dir = args.first().expect("usage: p3-stream <pack-dir> [steps]").clone();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(12);
    let report: Option<PathBuf> = std::env::var("P3_REPORT").ok().map(PathBuf::from);

    // deterministic SplitMix64
    let mut seed: u64 = 0xC0FF_EE12_3456_7890;
    let mut rng = move || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    // one pack handle per worker thread (payload reads stay parallel)
    let mut packs: Vec<PackOpen> = (0..N_WORKERS)
        .map(|_| PackOpen::open(Path::new(&pack_dir)).expect("pack open"))
        .collect();

    selfcheck(&mut packs[0], &pack_dir);

    // expert row layouts (geometry identical across workers)
    let mut lay_gu: Vec<ExpertRowLayout> = Vec::with_capacity(N_LAYERS);
    let mut lay_dn: Vec<ExpertRowLayout> = Vec::with_capacity(N_LAYERS);
    for il in 0..N_LAYERS {
        let gu = format!("model.language_model.layers.{il}.mlp.experts.gate_up_proj");
        let dn = format!("model.language_model.layers.{il}.mlp.experts.down_proj");
        lay_gu.push(packs[0].expert_row_layout(&gu).expect("gu layout"));
        lay_dn.push(packs[0].expert_row_layout(&dn).expect("dn layout"));
    }

    // decode constants from the spec (identical in every handle)
    let levels: [f32; 4] = packs[0].spec.levels;
    let signs2048: Vec<f32> = packs[0].spec.signs.get(&2048).expect("signs2048").clone();
    let signs512: Vec<f32> = packs[0].spec.signs.get(&512).expect("signs512").clone();

    // synthetic deterministic activation + its per-layer LEG-4 transform
    let x: Vec<f32> = (0..N_EMBD)
        .map(|_| {
            let v = (rng() >> 40) as i64;
            (v - (1 << 11)) as f32 / (1 << 11) as f32
        })
        .collect();

    // lookup shard files (pack_dir/lookup/*.tern), sorted; rotated per step
    let lookup_dir = Path::new(&pack_dir).join("lookup");
    let mut shards: Vec<PathBuf> = std::fs::read_dir(&lookup_dir)
        .expect("lookup dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "tern").unwrap_or(false))
        .collect();
    shards.sort();
    assert!(!shards.is_empty(), "no .tern shards");
    let shard_rows = lookup_rows_per_shard(&shards[0]);

    println!("posture,steps,batch,wall_s,steps_per_s,tokens_per_s,payload_MB,lookup_MB,cache_hits,cache_lookups,rss_kb");

    let mut results: Vec<(String, String)> = Vec::new();

    for (name, use_cache, batch, n_steps) in [
        ("stream", false, 1usize, steps),
        ("prefill", false, BATCH, steps.min(4)),
        ("cache", true, 1usize, steps),
    ] {
        let cache: Mutex<Lru> = Mutex::new(Lru::new());
        let (mut hits, mut lookups) = (0usize, 0usize);
        let mut payload_bytes = 0u64;
        let mut lookup_bytes = 0u64;

        let t0 = Instant::now();
        for step in 0..n_steps {
            lookup_bytes += lookup_window(
                &shards[(step * 7) % shards.len()],
                (step * 911) % (shard_rows - LOOKUP_ROWS_PER_STEP),
            );

            for il in 0..N_LAYERS {
                let sel: [usize; TOP_K] = if use_cache {
                    hot_select(&mut rng, il)
                } else {
                    spread_select(&mut rng)
                };
                let weights = [1.0 / TOP_K as f32; TOP_K];

                // per-layer LEG-4 activation transform (once per layer; for
                // prefill, BATCH independent columns)
                let rs = rotation_scale();
                let cols: Vec<Vec<f32>> = (0..batch)
                    .map(|b| {
                        // deterministic per-(step, layer, batch) rotation of x
                        let s = (step * 31 + il * 7 + b) as u64;
                        let mut v = Vec::with_capacity(N_EMBD);
                        let mut z = s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                        for _ in 0..N_EMBD {
                            z ^= z << 13;
                            z ^= z >> 7;
                            z ^= z << 17;
                            v.push((((z >> 40) as i64 - (1 << 11)) as f32) / (1 << 11) as f32);
                        }
                        for slab in v.as_chunks_mut::<512>().0 {
                            wht512(slab);
                        }
                        for q in v.iter_mut() {
                            *q *= rs;
                        }
                        v
                    })
                    .collect();
                let col_refs: Vec<&[f32]> = cols.iter().map(|v| v.as_slice()).collect();

                let mut y = vec![0f32; batch * N_EMBD];
                let mut per_pack: Vec<Option<PackOpen>> = packs.drain(..).map(Some).collect();
                let mut next: Vec<PackOpen> = Vec::with_capacity(N_WORKERS);
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(TOP_K);
                    for (k, &e) in sel.iter().enumerate() {
                        let slot = k % per_pack.len();
                        let mut pack = per_pack[slot].take().expect("pack slot");
                        let lg = &lay_gu[il];
                        let ld = &lay_dn[il];
                        let cache = &cache;
                        let signs20 = &signs2048;
                        let signs51 = &signs512;
                        let cols: Vec<&[f32]> = col_refs.clone();
                        handles.push(s.spawn(move || {
                            let r = expert_forward(
                                &mut pack, use_cache.then_some(cache), e, lg, ld,
                                &cols, &levels, signs20, signs51, batch,
                            );
                            (pack, r)
                        }));
                    }
                    for (k, h) in handles.into_iter().enumerate() {
                        let (pack, part) = h.join().expect("expert thread");
                        next.push(pack);
                        payload_bytes += part.bytes;
                        hits += part.hits;
                        lookups += part.lookups;
                        let w = weights[k];
                        for (i, &v) in part.y.iter().enumerate() {
                            y[i] += w * v;
                        }
                    }
                });
                packs = next;
                drop(y);
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        let rss = rss_kb();
        let steps_s = n_steps as f64 / wall;
        let toks = (n_steps * batch) as f64 / wall;
        let line = format!(
            "{name},{n_steps},{batch},{wall:.3},{steps_s:.3},{toks:.1},{:.1},{:.1},{hits},{lookups},{rss}",
            payload_bytes as f64 / 1e6,
            lookup_bytes as f64 / 1e6,
        );
        println!("{line}");
        results.push((name.to_string(), line));
    }

    if let Some(p) = report {
        let mut text = String::from("posture,steps,batch,wall_s,steps_per_s,tokens_per_s,payload_MB,lookup_MB,cache_hits,cache_lookups,rss_kb\n");
        for (_, line) in &results {
            text.push_str(line);
            text.push('\n');
        }
        std::fs::write(p, text).expect("write report");
    }
}

// ---------------------------------------------------------------------------
// per-expert forward (LEG-4 form)
// ---------------------------------------------------------------------------

struct ExpertOut {
    /// [batch][N_EMBD] accumulated expert output (returned flattened)
    y: Vec<f32>,
    bytes: u64,
    hits: usize,
    lookups: usize,
}

#[allow(clippy::too_many_arguments)]
fn expert_forward(
    pack: &mut PackOpen,
    cache: Option<&Mutex<Lru>>,
    e: usize,
    lg: &ExpertRowLayout,
    ld: &ExpertRowLayout,
    cols: &[&[f32]],
    levels: &[f32; 4],
    signs2048: &[f32],
    signs512: &[f32],
    batch: usize,
) -> ExpertOut {
    let mut bytes = 0u64;
    let mut hits = 0usize;
    let mut lookups = 0usize;

    // --- fetch spans (cache-first)
    let mut spans_gu: Option<Vec<SpanRead>> = None;
    let mut spans_dn: Option<Vec<SpanRead>> = None;
    if let Some(m) = cache {
        let mut guard = m.lock().unwrap();
        lookups += 2;
        if let Some(v) = guard.get(&(e, 0)).cloned() {
            spans_gu = Some(v);
            hits += 1;
        }
        if let Some(v) = guard.get(&(e, 1)).cloned() {
            spans_dn = Some(v);
            hits += 1;
        }
    }
    if spans_gu.is_none() {
        let r0 = e * GU_ROWS_PE;
        let spans = pack.read_expert_row_span(lg, r0, r0 + GU_ROWS_PE).expect("gu span");
        bytes += span_bytes(&spans);
        spans_gu = Some(spans);
    }
    if spans_dn.is_none() {
        let r0 = e * DN_ROWS_PE;
        let spans = pack.read_expert_row_span(ld, r0, r0 + DN_ROWS_PE).expect("dn span");
        bytes += span_bytes(&spans);
        spans_dn = Some(spans);
    }
    if let Some(m) = cache {
        let mut guard = m.lock().unwrap();
        guard.put((e, 0), spans_gu.as_ref().expect("gu").clone());
        guard.put((e, 1), spans_dn.as_ref().expect("dn").clone());
    }
    let spans_gu = spans_gu.unwrap();
    let spans_dn = spans_dn.unwrap();

    // --- gate + up dots (B columns share the dequant pass)
    let mut g = vec![0f32; batch * N_FF];
    let mut u = vec![0f32; batch * N_FF];
    let mut w = vec![0f32; N_EMBD];
    for span in &spans_gu {
        for j in 0..span.rows {
            let (boff, d0) = span.row_offset(j);
            let (rt, sc) = span.ratio_row(j);
            decode_row_wpre_fast(&span.trits[boff..], d0, rt, sc, span.n, levels, signs2048, &mut w);
            let global = span.first_row + j;
            let local = global - e * GU_ROWS_PE;
            let is_gate = local < N_FF;
            let idx = if is_gate { local } else { local - N_FF };
            let dst = if is_gate { &mut g } else { &mut u };
            let dst = &mut dst[idx * batch..(idx + 1) * batch];
            dot_cols(&w, cols, dst);
        }
    }

    // --- act_b = silu(g_b) * u_b, then the per-expert 512-wide Hadamard
    let mut acts: Vec<Vec<f32>> = Vec::with_capacity(batch);
    let rs = rotation_scale();
    for b in 0..batch {
        let mut act: Vec<f32> = (0..N_FF)
            .map(|f| {
                let gv = g[b * N_FF + f];
                let uv = u[b * N_FF + f];
                gv / (1.0 + (-gv).exp()) * uv
            })
            .collect();
        for slab in act.as_chunks_mut::<512>().0 {
            wht512(slab);
        }
        for v in act.iter_mut() {
            *v *= rs;
        }
        acts.push(act);
    }
    let act_refs: Vec<&[f32]> = acts.iter().map(|v| v.as_slice()).collect();

    // --- down rows
    let mut y = vec![0f32; batch * N_EMBD];
    let mut dw = vec![0f32; N_FF];
    for span in &spans_dn {
        for j in 0..span.rows {
            let (boff, d0) = span.row_offset(j);
            let (rt, sc) = span.ratio_row(j);
            decode_row_wpre_fast(&span.trits[boff..], d0, rt, sc, span.n, levels, signs512, &mut dw);
            let o = (span.first_row + j) - e * DN_ROWS_PE;
            let dst = &mut y[o * batch..(o + 1) * batch];
            dot_cols(&dw, &act_refs, dst);
        }
    }

    ExpertOut {
        y,
        bytes,
        hits,
        lookups,
    }
}

/// One dequant pass, B dot columns fused (the prefill amortization).
fn dot_cols(w: &[f32], cols: &[&[f32]], out: &mut [f32]) {
    for (o, o_slot) in out.iter_mut().enumerate() {
        let col = cols[o];
        let mut acc = 0f32;
        for k in 0..w.len() {
            acc += w[k] * col[k];
        }
        *o_slot = acc;
    }
}

fn span_bytes(spans: &[SpanRead]) -> u64 {
    spans
        .iter()
        .map(|s| (s.trits.len() + s.ratio.len() + s.scales.len()) as u64)
        .sum()
}

// ---------------------------------------------------------------------------
// cache
// ---------------------------------------------------------------------------

struct Lru {
    map: HashMap<(usize, usize), Vec<SpanRead>>,
    order: VecDeque<(usize, usize)>,
    cap: usize,
}

impl Lru {
    fn new() -> Lru {
        Lru {
            map: HashMap::new(),
            order: VecDeque::new(),
            cap: CACHE_ENTRIES,
        }
    }

    fn get(&mut self, k: &(usize, usize)) -> Option<&Vec<SpanRead>> {
        if self.map.contains_key(k) {
            if let Some(pos) = self.order.iter().position(|x| x == k) {
                let v = self.order.remove(pos).expect("pos");
                self.order.push_back(v);
            }
            self.map.get(k)
        } else {
            None
        }
    }

    fn put(&mut self, k: (usize, usize), v: Vec<SpanRead>) {
        if self.map.contains_key(&k) {
            return;
        }
        self.map.insert(k, v);
        self.order.push_back(k);
        while self.order.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// selection
// ---------------------------------------------------------------------------

fn spread_select(rng: &mut impl FnMut() -> u64) -> [usize; TOP_K] {
    let mut pool: [usize; N_EXPERT] = std::array::from_fn(|i| i);
    for k in 0..TOP_K {
        let j = k + (rng() % (N_EXPERT - k) as u64) as usize;
        pool.swap(k, j);
    }
    let mut out = [0usize; TOP_K];
    out.copy_from_slice(&pool[..TOP_K]);
    out
}

fn hot_select(rng: &mut impl FnMut() -> u64, il: usize) -> [usize; TOP_K] {
    let base = (il * 7) % (N_EXPERT - HOT_SET);
    let mut hot: Vec<usize> = (base..base + HOT_SET).collect();
    let mut cold: Vec<usize> = (0..N_EXPERT).filter(|e| *e < base || *e >= base + HOT_SET).collect();
    let mut out = [0usize; TOP_K];
    for slot in out.iter_mut() {
        let use_hot = (rng() % P_HOT_DEN) < P_HOT_NUM && !hot.is_empty();
        if use_hot {
            let j = (rng() % hot.len() as u64) as usize;
            *slot = hot[j];
            let last = hot.len() - 1;
            hot.swap(j, last);
            hot.pop();
        } else {
            let j = (rng() % cold.len() as u64) as usize;
            *slot = cold[j];
            let last = cold.len() - 1;
            cold.swap(j, last);
            cold.pop();
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Engram window
// ---------------------------------------------------------------------------

/// Stream a 64-row window from a lookup shard (ranged reads of the row's
/// code span + scale pair); returns bytes touched.
fn lookup_window(shard: &Path, row0: usize) -> u64 {
    const ROW_BITS: usize = LOOKUP_WIDTH;
    let code_total_bytes = {
        let sz = std::fs::metadata(shard).expect("shard meta").len() as usize;
        // size = ceil(R*W/5) + 2R with W=128 → solve per shard at first call
        // (done by lookup_rows_per_shard); here read the two regions directly.
        sz
    };
    let _ = code_total_bytes;
    let shard_rows = lookup_rows_per_shard(shard);
    let code_region = (shard_rows * ROW_BITS).div_ceil(5);
    let mut f = std::fs::File::open(shard).expect("shard open");
    let mut touched = 0u64;
    let mut buf = vec![0u8; (ROW_BITS / 5) + 2]; // 26 bytes covers 128 trits + drift
    for j in 0..LOOKUP_ROWS_PER_STEP {
        let r = row0 + j;
        let base = r * ROW_BITS;
        let b_off = base / 5;
        let b1 = (base + ROW_BITS).div_ceil(5);
        let span = b1 - b_off;
        f.seek(SeekFrom::Start(b_off as u64)).expect("seek codes");
        f.read_exact(&mut buf[..span]).expect("read codes");
        let d0 = base % 5;
        f.seek(SeekFrom::Start((code_region + r * 2) as u64)).expect("seek scale");
        let mut sb = [0u8; 2];
        f.read_exact(&mut sb).expect("read scale");
        let sc = read_f16_le(&sb);
        let sc = if sc < 1e-8 { 1e-8 } else { sc };
        let mut acc_bits = 0u16;
        for c in 0..ROW_BITS {
            let d = tern_digit(&buf, d0 + c);
            acc_bits = bf16_bits(d as f32 * sc); // last write wins; decode work is the point
        }
        touched += (span + 2) as u64;
        drop(acc_bits);
    }
    touched
}

fn lookup_rows_per_shard(shard: &Path) -> usize {
    let sz = std::fs::metadata(shard).expect("shard meta").len() as usize;
    // size = ceil(R*128/5) + 2R; invert with ceil folded: try R then verify
    let approx = (sz - 2) * 5 / (128 + 10);
    for r in [approx, approx + 1, approx - 1] {
        if r > 0 && (r * LOOKUP_WIDTH).div_ceil(5) + r * 2 == sz {
            return r;
        }
    }
    panic!("cannot invert shard size {sz}");
}

// ---------------------------------------------------------------------------
// selfcheck + rss
// ---------------------------------------------------------------------------

/// The streaming fast kernel must equal the FROZEN decode_row_w bit-exactly
/// on sampled rows of both widths (bench 003's correctness anchor).
fn selfcheck(pack: &mut PackOpen, pack_dir: &str) {
    let gu = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let dn = "model.language_model.layers.0.mlp.experts.down_proj";
    let lay_gu = pack.expert_row_layout(gu).expect("lay gu");
    let lay_dn = pack.expert_row_layout(dn).expect("lay dn");
    let levels = pack.spec.levels;
    let mut rows_gu = [0usize, 1, 100_000, GU_ROWS_PE * 3 + 7, 262_143];
    for &r in rows_gu.iter() {
        let mut t = Vec::new();
        let mut ra = Vec::new();
        let mut s = Vec::new();
        let (n, d0) = pack
            .read_expert_row_payload(&lay_gu, r, &mut t, &mut ra, &mut s)
            .expect("payload");
        let signs = pack.spec.signs.get(&(n as u32)).expect("signs").clone();
        let mut fast = vec![0f32; n];
        decode_row_wpre_fast(&t, d0, &ra, &s, n, &levels, &signs, &mut fast);
        let reference = pack.decode_rows_wpre_ref(gu, &[r]).expect("ref");
        let (ref_row, ref_w) = &reference[0];
        assert_eq!(*ref_row, r);
        for (i, (a, b)) in fast.iter().zip(ref_w.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "fast mismatch row {r} elem {i}");
        }
    }
    let r = 4097usize;
    let mut t = Vec::new();
    let mut ra = Vec::new();
    let mut s = Vec::new();
    let (n, d0) = pack
        .read_expert_row_payload(&lay_dn, r, &mut t, &mut ra, &mut s)
        .expect("payload");
    let signs = pack.spec.signs.get(&(n as u32)).expect("signs").clone();
    let mut fast = vec![0f32; n];
    decode_row_wpre_fast(&t, d0, &ra, &s, n, &levels, &signs, &mut fast);
    let reference = pack.decode_rows_wpre_ref(dn, &[r]).expect("ref");
    let (_, ref_w) = &reference[0];
    for (i, (a, b)) in fast.iter().zip(ref_w.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "fast dn mismatch row {r} elem {i}");
    }
    let _ = pack_dir;
    eprintln!("[p3] selfcheck OK (fast kernel == frozen decode_row_w, 6 rows)");
}

fn rss_kb() -> usize {
    let pid = std::process::id();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .expect("ps");
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .lines()
        .last()
        .and_then(|l| l.trim().parse().ok())
        .unwrap_or(0)
}

// keep the import used (router dtype assertion dropped with the routers —
// the cell streams experts only; the router matmul is negligible next to the
// expert stream and lives in p2b_cell's parity scope)
#[allow(dead_code)]
fn _dtype_assert(_d: Dtype) {}
