//! Native Pack-of-Pups packing reader (plan 001 P2a).
//!
//! The normative format spec is the weights dir's own `unpack.py`
//! (Apache-2.0, hash-pinned at plan 001 P0b); this module is an independent
//! Rust implementation of that spec, verified against unpack.py's outputs by
//! the `pups-probe parity` cell (pre-registered pins in `.plans/001`). No
//! upstream code is copied; the format facts are cited here:
//!
//! - ternary: 5 base-3 digits per byte, lowest first, digit−1 (−1/0/+1)
//! - experts: per 4-trit group a 2-bit step code (4 codes per ratio byte);
//!   `steps = clamp(1 + levels[code]/sqrt(max(nnz,1)), 0.125, 2.0)`;
//!   `w = trits * (scale * steps)` with a scale per 256 elements; then
//!   `× signs[n]` and a 512-wide Hadamard rotation (`h/√512`, Sylvester);
//!   parts (one per experts-NNNN shard) stack along the row dimension
//! - lookup (.tern): all ternary codes first (`(rows*width+4)//5` bytes),
//!   then an f16 scale per row; `codes * max(scale, 1e-8)`
//! - q8: uint8 codes − 127, f16 scale per 128; `codes·max(scale, 1e-8)`
//! - raw: BF16/I64 tensors pass through untouched
//!
//! Decode-order law: every elementwise step mirrors unpack.py's op order
//! (IEEE f32, no FMA — Rust f32 arithmetic is not contracted), so the
//! PIN-1 comparisons are bit-exact by construction, not by tolerance.

use crate::json::{self, Json};
use crate::safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const ROTATION_BLOCK: usize = 512;
pub const SCALE_GROUP: usize = 256;
pub const STEP_GROUP: usize = 4;
pub const CODES_PER_RATIO_BYTE: usize = 4;
/// `(1/√512)_f64 → f32` — unpack.py scales the f64 Hadamard matrix then casts.
pub fn rotation_scale() -> f32 {
    (1.0f64 / (ROTATION_BLOCK as f64).sqrt()) as f32
}

// ---------------------------------------------------------------------------
// bit conversions (exact widening f16→f32; RNE f32→bf16, NaN-preserving)
// ---------------------------------------------------------------------------

pub fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let man = (h & 0x03FF) as u32;
    let bits = match exp {
        0 if man == 0 => sign,
        0 => {
            // subnormal: value = man × 2^-24; renormalize into an f32 normal
            let mut m = man;
            let mut e = 113u32; // −24 + the 127 bias, decremented per shift
            while m & 0x0400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
        31 => sign | 0x7F80_0000 | (man << 13) | (if man != 0 { 0x0040_0000 } else { 0 }),
        e => sign | ((e as u32 + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

pub fn read_f16_le(buf: &[u8]) -> f32 {
    f16_to_f32_bits(u16::from_le_bytes([buf[0], buf[1]]))
}

pub fn bf16_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if u & 0x7FFF_FFFF > 0x7F80_0000 {
        // NaN: keep the sign/exponent top bits, force the quiet bit
        return ((u >> 16) as u16) | 0x0040;
    }
    let round = 0x7FFFu32 + ((u >> 16) & 1);
    ((u.wrapping_add(round)) >> 16) as u16
}

// ---------------------------------------------------------------------------
// ternary digits
// ---------------------------------------------------------------------------

const POW3: [u32; 5] = [1, 3, 9, 27, 81];

/// digit `elem` of the packed ternary stream: −1/0/+1.
#[inline]
pub fn tern_digit(packed: &[u8], elem: usize) -> i8 {
    let b = packed[elem / 5] as u32;
    ((b / POW3[elem % 5]) % 3) as i8 - 1
}

// ---------------------------------------------------------------------------
// Hadamard (Sylvester, natural order) — in-place fast WHT butterfly
// ---------------------------------------------------------------------------

/// In-place Walsh–Hadamard transform of a 512-vector: computes exactly
/// `out[i] = Σ_k v[k]·H[i][k]` for the Sylvester matrix (rows in natural
/// order, entries ±1). The butterfly IS that matvec in O(n log n) — with a
/// different summation order than a gemm or a sequential dot, which is why
/// the post-rotation comparison is the measured-band pin, not bit-exact.
pub fn wht512(v: &mut [f32]) {
    debug_assert_eq!(v.len(), ROTATION_BLOCK);
    let mut len = 1usize;
    while len < ROTATION_BLOCK {
        for block in (0..ROTATION_BLOCK).step_by(len * 2) {
            for i in block..block + len {
                let a = v[i];
                let b = v[i + len];
                v[i] = a + b;
                v[i + len] = a - b;
            }
        }
        len *= 2;
    }
}

/// The 512×512 rotation as unpack.py builds it: f64 ±1 Sylvester matrix
/// divided by √512 in f64, then RNE-cast to f32. Row-major.
pub fn sylvester_rotation() -> Vec<f32> {
    let s = (ROTATION_BLOCK as f64).sqrt();
    let mut out = Vec::with_capacity(ROTATION_BLOCK * ROTATION_BLOCK);
    for i in 0..ROTATION_BLOCK {
        for k in 0..ROTATION_BLOCK {
            let h = if (i & k).count_ones() % 2 == 0 {
                1.0f64
            } else {
                -1.0f64
            };
            out.push((h / s) as f32);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// pack.json spec
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Spec {
    pub levels: [f32; 4],
    /// keyed by row width n (512 / 2048 / 4096)
    pub signs: HashMap<u32, Vec<f32>>,
    /// expert key → (experts, rows_per_expert, n) — the packed 3-D shape
    pub expert_shapes: HashMap<String, (usize, usize, usize)>,
    /// q8/raw logical key → declared shape (the numel is what the reader needs)
    pub shapes: HashMap<String, Vec<usize>>,
    /// lookup key → .tern file name (relative to the weights dir)
    pub lookup: HashMap<String, String>,
    pub lookup_rows: usize,
    pub lookup_width: usize,
}

fn parse_shape(v: &Json) -> Result<Vec<usize>, String> {
    v.as_arr()
        .map(|a| a.iter().map(|d| d.as_usize().unwrap_or(0)).collect())
        .ok_or_else(|| "shape is not an array".to_string())
}

impl Spec {
    pub fn from_json(v: &Json) -> Result<Spec, String> {
        if v.get("format").and_then(Json::as_str) != Some("pack-of-pups") {
            return Err("pack.json format is not pack-of-pups".to_string());
        }
        let levels_v = v.get("levels").ok_or("pack.json missing levels")?;
        let levels_f = levels_v.as_f64_slice().ok_or("levels not numeric")?;
        if levels_f.len() != 4 {
            return Err(format!("levels has {} entries, expected 4", levels_f.len()));
        }
        let mut levels = [0f32; 4];
        for (i, x) in levels_f.iter().enumerate() {
            levels[i] = *x as f32;
        }
        let mut signs = HashMap::new();
        let Some(Json::Obj(sign_pairs)) = v.get("signs") else {
            return Err("pack.json missing signs".to_string());
        };
        for (k, val) in sign_pairs {
            let n: u32 = k
                .parse()
                .map_err(|_| format!("signs key '{k}' not a width"))?;
            let vals: Vec<f32> = val
                .as_arr()
                .map(|a| {
                    a.iter()
                        .map(|x| x.as_f64().unwrap_or(f64::NAN) as f32)
                        .collect()
                })
                .ok_or_else(|| format!("signs[{k}] not an array"))?;
            if vals.len() != n as usize {
                return Err(format!(
                    "signs[{k}] has {} entries, expected {n}",
                    vals.len()
                ));
            }
            signs.insert(n, vals);
        }
        let mut expert_shapes = HashMap::new();
        let Some(Json::Obj(es_pairs)) = v.get("expert_shapes") else {
            return Err("pack.json missing expert_shapes".to_string());
        };
        for (k, val) in es_pairs {
            let s = parse_shape(val)?;
            if s.len() != 3 {
                return Err(format!("expert_shapes['{k}'] shape {s:?} is not 3-D"));
            }
            expert_shapes.insert(k.clone(), (s[0], s[1], s[2]));
        }
        let mut shapes = HashMap::new();
        let Some(Json::Obj(sh_pairs)) = v.get("shapes") else {
            return Err("pack.json missing shapes".to_string());
        };
        for (k, val) in sh_pairs {
            shapes.insert(k.clone(), parse_shape(val)?);
        }
        let mut lookup = HashMap::new();
        let Some(Json::Obj(lk_pairs)) = v.get("lookup") else {
            return Err("pack.json missing lookup".to_string());
        };
        for (k, val) in lk_pairs {
            let f = val
                .as_str()
                .ok_or_else(|| format!("lookup['{k}'] not a string"))?;
            lookup.insert(k.clone(), f.to_string());
        }
        let ls = parse_shape(
            v.get("lookup_shape")
                .ok_or("pack.json missing lookup_shape")?,
        )?;
        if ls.len() != 2 {
            return Err(format!("lookup_shape {ls:?} is not 2-D"));
        }
        Ok(Spec {
            levels,
            signs,
            expert_shapes,
            shapes,
            lookup,
            lookup_rows: ls[0],
            lookup_width: ls[1],
        })
    }
}

// ---------------------------------------------------------------------------
// PackOpen — the packed folder: spec + an unpack.py-style `where` index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Loc {
    pub file: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: u64,
    pub end: u64,
}

pub struct PackOpen {
    dir: PathBuf,
    pub spec: Spec,
    files: Vec<SafeTensors>,
    /// tensor name → locations in `meta["files"]` order (the unpack.py
    /// `where` dict: expert parts appear once per shard file, in file order)
    index: HashMap<String, Vec<Loc>>,
}

impl PackOpen {
    pub fn open(dir: &Path) -> Result<PackOpen, String> {
        let meta_bytes =
            std::fs::read(dir.join("pack.json")).map_err(|e| format!("read pack.json: {e}"))?;
        let meta = json::parse(&meta_bytes).map_err(|e| format!("pack.json: {e}"))?;
        let spec = Spec::from_json(&meta)?;
        let file_names: Vec<String> = meta
            .get("files")
            .and_then(Json::as_arr)
            .map(|a| {
                a.iter()
                    .filter_map(|f| f.as_str().map(str::to_string))
                    .collect()
            })
            .ok_or("pack.json files is not a string array")?;
        if file_names.is_empty() {
            return Err("pack.json names no files".to_string());
        }
        let mut files = Vec::with_capacity(file_names.len());
        let mut index: HashMap<String, Vec<Loc>> = HashMap::new();
        for (fi, name) in file_names.iter().enumerate() {
            let st = SafeTensors::open(&dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
            for (tname, info) in st.iter() {
                index.entry(tname.clone()).or_default().push(Loc {
                    file: fi,
                    dtype: info.dtype,
                    shape: info.shape.clone(),
                    start: info.start,
                    end: info.end,
                });
            }
            files.push(st);
        }
        Ok(PackOpen {
            dir: dir.to_path_buf(),
            spec,
            files,
            index,
        })
    }

    fn locs(&self, name: &str) -> Result<Vec<Loc>, String> {
        self.index
            .get(name)
            .cloned()
            .ok_or_else(|| format!("tensor '{name}' not found in any packed file"))
    }

    fn read_loc(&mut self, loc: &Loc, buf: &mut Vec<u8>) -> Result<(), String> {
        let st = &mut self.files[loc.file];
        st.read_bytes_abs(loc.start, (loc.end - loc.start) as usize, buf)
    }

    // -- lookup --------------------------------------------------------------

    /// Decode a lookup shard into `out_bits` (bf16, rows×width elements).
    pub fn decode_lookup_into(&self, key: &str, out_bits: &mut [u16]) -> Result<(), String> {
        let file = self
            .spec
            .lookup
            .get(key)
            .ok_or_else(|| format!("'{key}' is not a lookup key"))?;
        let raw = std::fs::read(self.dir.join(file)).map_err(|e| format!("read {file}: {e}"))?;
        decode_lookup_bytes(key, &raw, &self.spec, out_bits)
    }

    /// PIN-3 structural check for one lookup shard (file size only).
    pub fn check_lookup_size(&self, key: &str) -> Result<(), String> {
        let file = self
            .spec
            .lookup
            .get(key)
            .ok_or_else(|| format!("'{key}' is not a lookup key"))?;
        let (rows, width) = (self.spec.lookup_rows, self.spec.lookup_width);
        let want = (rows * width).div_ceil(5) + rows * 2;
        let got = std::fs::metadata(self.dir.join(file))
            .map_err(|e| format!("{file}: {e}"))?
            .len() as usize;
        if got != want {
            return Err(format!(
                "{file}: {got} B, expected {want} B (codes + {rows} f16 scales)"
            ));
        }
        Ok(())
    }

    // -- q8 / raw ------------------------------------------------------------

    /// Decode a q8 key into `out_bits` (bf16, numel of shapes[key]).
    pub fn decode_q8_into(&mut self, key: &str, out_bits: &mut [u16]) -> Result<(), String> {
        let shape = self
            .spec
            .shapes
            .get(key)
            .ok_or_else(|| format!("'{key}' has no declared shape"))?
            .clone();
        let numel: usize = shape.iter().product();
        if out_bits.len() != numel {
            return Err(format!(
                "'{key}' out {} != declared {numel} elems",
                out_bits.len()
            ));
        }
        let q_locs = self.locs(&format!("{key}.q"))?;
        let s_locs = self.locs(&format!("{key}.s"))?;
        if q_locs.len() != 1 || s_locs.len() != 1 {
            return Err(format!("'{key}': expected one .q and one .s location"));
        }
        if q_locs[0].dtype != Dtype::U8 || s_locs[0].dtype != Dtype::F16 {
            return Err(format!(
                "'{key}': q8 dtypes are U8/F16, got {:?}/{:?}",
                q_locs[0].dtype, s_locs[0].dtype
            ));
        }
        let mut scales = Vec::new();
        self.read_loc(&s_locs[0], &mut scales)?;
        let scale_numel = scales.len() / 2;
        if numel != scale_numel * 128 {
            return Err(format!(
                "'{key}': {numel} codes not 128 × {scale_numel} scales"
            ));
        }
        // stream the codes in ~1 Mi-element chunks; write bf16 as we go
        const CHUNK: usize = 1 << 20;
        let mut codes = Vec::with_capacity(CHUNK);
        let mut done = 0usize;
        while done < numel {
            let take = CHUNK.min(numel - done);
            codes.resize(take, 0);
            {
                let st = &mut self.files[q_locs[0].file];
                st.read_bytes_abs(q_locs[0].start + done as u64, take, &mut codes)?;
            }
            for (i, slot) in out_bits[done..done + take].iter_mut().enumerate() {
                let block = (done + i) / 128;
                let sc = read_f16_le(&scales[block * 2..]);
                let sc = if sc < 1e-8 { 1e-8 } else { sc };
                let v = ((codes[i] as f32) - 127.0) * sc;
                *slot = bf16_bits(v);
            }
            done += take;
        }
        Ok(())
    }

    /// Read a raw tensor's bytes (passthrough — no transform).
    pub fn read_raw(&mut self, key: &str, buf: &mut Vec<u8>) -> Result<Dtype, String> {
        let locs = self.locs(key)?;
        if locs.len() != 1 {
            return Err(format!("'{key}': expected exactly one raw location"));
        }
        let dtype = locs[0].dtype;
        self.read_loc(&locs[0], buf)?;
        Ok(dtype)
    }

    // -- experts -------------------------------------------------------------

    fn expert_part_shapes(&mut self, key: &str) -> Result<Vec<(usize, usize)>, String> {
        let mut locs = self.locs(&format!("{key}.shape"))?;
        let mut out = Vec::with_capacity(locs.len());
        for loc in &locs {
            if loc.dtype != Dtype::I64 || loc.shape != [2] {
                return Err(format!("'{key}.shape': expected I64 [2]"));
            }
        }
        for loc in locs.drain(..) {
            let mut buf = Vec::new();
            self.read_loc(&loc, &mut buf)?;
            let o = i64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
            let n = i64::from_le_bytes(buf[8..16].try_into().unwrap()) as usize;
            out.push((o, n));
        }
        Ok(out)
    }

    /// Decode one expert key.
    ///
    /// `read.out` receives the final bf16 tensor (rows_total×n); `read.wpre`
    /// the post-signs pre-rotation f32 rows (full, PIN-1); `read.wpre0` the
    /// same for part 0 only; `read.wpost0` part 0's post-rotation f32 rows
    /// (band diagnostics); `read.want_diag` fills part 0's digits + per-group
    /// steps (PIN-1 intermediates).
    pub fn decode_expert(
        &mut self,
        key: &str,
        read: ExpertRead<'_>,
    ) -> Result<Option<ExpertDiag>, String> {
        let ExpertRead {
            mut out,
            mut wpre,
            mut wpre0,
            mut wpost0,
            want_diag,
        } = read;
        let (e, rows_pe, n_full) = *self
            .spec
            .expert_shapes
            .get(key)
            .ok_or_else(|| format!("'{key}' is not an expert key"))?;
        let rows_total = e * rows_pe;
        let parts = self.expert_part_shapes(key)?;
        if parts.len() != 4 {
            return Err(format!("'{key}': {} parts, expected 4", parts.len()));
        }
        let sum_o: usize = parts.iter().map(|(o, _)| o).sum();
        if sum_o != rows_total || parts.iter().any(|(_, n)| *n != n_full) {
            return Err(format!(
                "'{key}': parts {parts:?} do not tile rows_total {rows_total} × n {n_full}"
            ));
        }
        if let Some(buf) = out.as_ref() {
            if buf.len() != rows_total * n_full {
                return Err(format!(
                    "'{key}': out {} != {rows_total}×{n_full}",
                    buf.len()
                ));
            }
        }
        if let Some(buf) = wpre.as_ref() {
            if buf.len() != rows_total * n_full {
                return Err(format!(
                    "'{key}': wpre {} != {rows_total}×{n_full}",
                    buf.len()
                ));
            }
        }
        let (o0, _) = parts[0];
        if let Some(buf) = wpre0.as_ref() {
            if buf.len() != o0 * n_full {
                return Err(format!("'{key}': wpre0 {} != {o0}×{n_full}", buf.len()));
            }
        }
        if let Some(buf) = wpost0.as_ref() {
            if buf.len() != o0 * n_full {
                return Err(format!("'{key}': wpost0 {} != {o0}×{n_full}", buf.len()));
            }
        }

        let trit_locs = self.locs(&format!("{key}.trits"))?;
        let ratio_locs = self.locs(&format!("{key}.ratio"))?;
        let scale_locs = self.locs(&format!("{key}.scale"))?;
        if trit_locs.len() != 4 || ratio_locs.len() != 4 || scale_locs.len() != 4 {
            return Err(format!("'{key}': expected 4 trits/ratio/scale parts"));
        }
        for l in trit_locs.iter().chain(ratio_locs.iter()) {
            if l.dtype != Dtype::U8 {
                return Err(format!(
                    "'{key}': trits/ratio must be U8, got {:?}",
                    l.dtype
                ));
            }
        }
        for l in &scale_locs {
            if l.dtype != Dtype::F16 {
                return Err(format!("'{key}': scale must be F16, got {:?}", l.dtype));
            }
        }
        let signs = self
            .spec
            .signs
            .get(&(n_full as u32))
            .ok_or_else(|| format!("no signs[{n_full}] in pack.json"))?
            .clone();
        let levels = self.spec.levels;

        let mut diag = want_diag.then(|| ExpertDiag {
            digits: Vec::new(),
            steps: Vec::new(),
            rows: 0,
            n: 0,
        });
        if let Some(d) = diag.as_mut() {
            d.digits.reserve(o0 * n_full);
            d.steps.reserve(o0 * n_full / 4);
        }
        let mut row_w = vec![0f32; n_full];
        let mut row_rot = vec![0f32; n_full];
        let mut trits = Vec::new();
        let mut ratio = Vec::new();
        let mut scales = Vec::new();
        let mut at = 0usize;
        for p in 0..4 {
            let (o, n) = parts[p];
            let elems = o * n;
            // PIN-3 per-part pre-checks before any heavy decode
            let want_trits = elems.div_ceil(5);
            let want_ratio = elems / 16;
            let want_scale_rows = elems / SCALE_GROUP;
            if (trit_locs[p].end - trit_locs[p].start) as usize != want_trits {
                return Err(format!(
                    "'{key}' part {p}: trits {} B, expected {want_trits}",
                    trit_locs[p].end - trit_locs[p].start
                ));
            }
            if (ratio_locs[p].end - ratio_locs[p].start) as usize != want_ratio {
                return Err(format!(
                    "'{key}' part {p}: ratio {} B, expected {want_ratio}",
                    ratio_locs[p].end - ratio_locs[p].start
                ));
            }
            if (scale_locs[p].end - scale_locs[p].start) as usize != want_scale_rows * 2 {
                return Err(format!(
                    "'{key}' part {p}: scale {} B, expected {want_scale_rows} f16",
                    scale_locs[p].end - scale_locs[p].start
                ));
            }
            self.read_loc(&trit_locs[p], &mut trits)?;
            self.read_loc(&ratio_locs[p], &mut ratio)?;
            self.read_loc(&scale_locs[p], &mut scales)?;
            let scale_per_row = n / SCALE_GROUP;
            let ratio_per_row = n / (STEP_GROUP * CODES_PER_RATIO_BYTE);
            let capture = p == 0 && (wpre0.is_some() || wpost0.is_some() || diag.is_some());
            for r in 0..o {
                decode_row_w(
                    &trits,
                    &ratio,
                    &scales,
                    r,
                    n,
                    scale_per_row,
                    ratio_per_row,
                    &levels,
                    &signs,
                    &mut row_w,
                    &mut row_rot,
                );
                if let Some(buf) = wpre.as_deref_mut() {
                    buf[(at + r) * n..(at + r + 1) * n].copy_from_slice(&row_w);
                }
                if let Some(buf) = out.as_deref_mut() {
                    let dst = &mut buf[(at + r) * n..(at + r + 1) * n];
                    for (i, slot) in dst.iter_mut().enumerate() {
                        *slot = bf16_bits(row_rot[i]);
                    }
                }
                if capture {
                    if let Some(buf) = wpre0.as_deref_mut() {
                        buf[r * n..(r + 1) * n].copy_from_slice(&row_w);
                    }
                    if let Some(buf) = wpost0.as_deref_mut() {
                        buf[r * n..(r + 1) * n].copy_from_slice(&row_rot);
                    }
                    if let Some(d) = diag.as_mut() {
                        for g in 0..n / 4 {
                            for t in 0..4 {
                                d.digits.push(tern_digit(&trits, r * n + g * 4 + t));
                            }
                            d.steps.push(steps_of_group(
                                &trits,
                                &ratio,
                                r,
                                n,
                                ratio_per_row,
                                g,
                                &levels,
                            ));
                        }
                        d.rows += 1;
                        d.n = n;
                    }
                }
            }
            at += o;
        }
        Ok(diag)
    }

    // -- P3 streaming row access (plan 001) ----------------------------------

    /// Per-part row geometry for [`PackOpen::read_expert_row_payload`].
    pub fn expert_row_layout(&mut self, key: &str) -> Result<ExpertRowLayout, String> {
        let (_, _, _) = *self
            .spec
            .expert_shapes
            .get(key)
            .ok_or_else(|| format!("'{key}' is not an expert key"))?;
        let trit_locs = self.locs(&format!("{key}.trits"))?;
        let ratio_locs = self.locs(&format!("{key}.ratio"))?;
        let scale_locs = self.locs(&format!("{key}.scale"))?;
        if trit_locs.len() != 4 || ratio_locs.len() != 4 || scale_locs.len() != 4 {
            return Err(format!("'{key}': expected 4 trits/ratio/scale parts"));
        }
        let parts = self.expert_part_shapes(key)?;
        let mut out = Vec::with_capacity(4);
        let mut at = 0usize;
        for p in 0..4 {
            let (o, n) = parts[p];
            let tloc = &trit_locs[p];
            out.push(PartRows {
                first_row: at,
                rows: o,
                n,
                trit_file: tloc.file,
                trit_start: tloc.start,
                trit_bytes: (tloc.end - tloc.start) as usize,
                ratio_file: ratio_locs[p].file,
                ratio_start: ratio_locs[p].start,
                ratio_row_bytes: n / (STEP_GROUP * CODES_PER_RATIO_BYTE),
                scale_file: scale_locs[p].file,
                scale_start: scale_locs[p].start,
                scale_row_bytes: (n / SCALE_GROUP) * 2,
            });
            at += o;
        }
        Ok(ExpertRowLayout { parts: out })
    }

    /// Read one expert row's payload spans (trits are NOT byte-aligned across
    /// rows — n/5 is fractional — so the caller gets the element offset `d0`
    /// of the row start inside the returned trits slice).
    /// Returns `(n, d0)`.
    pub fn read_expert_row_payload(
        &mut self,
        lay: &ExpertRowLayout,
        row: usize,
        trits: &mut Vec<u8>,
        ratio: &mut Vec<u8>,
        scales: &mut Vec<u8>,
    ) -> Result<(usize, usize), String> {
        let part = lay
            .parts
            .iter()
            .find(|p| row >= p.first_row && row < p.first_row + p.rows)
            .ok_or_else(|| format!("row {row} outside layout"))?;
        let local = row - part.first_row;
        let n = part.n;
        let b0 = local * n / 5;
        let b1 = ((local + 1) * n).div_ceil(5).min(part.trit_bytes);
        let d0 = (local * n) % 5;
        trits.resize(b1 - b0, 0);
        ratio.resize(part.ratio_row_bytes, 0);
        scales.resize(part.scale_row_bytes, 0);
        {
            let st = &mut self.files[part.trit_file];
            st.read_bytes_abs(part.trit_start + b0 as u64, b1 - b0, trits)?;
        }
        {
            let st = &mut self.files[part.ratio_file];
            st.read_bytes_abs(
                part.ratio_start + (local * part.ratio_row_bytes) as u64,
                part.ratio_row_bytes,
                ratio,
            )?;
        }
        {
            let st = &mut self.files[part.scale_file];
            st.read_bytes_abs(
                part.scale_start + (local * part.scale_row_bytes) as u64,
                part.scale_row_bytes,
                scales,
            )?;
        }
        Ok((n, d0))
    }

    /// Read the payload spans covering global rows [r0, r1). Rows may split
    /// across the 4 shard parts; returns one [`SpanRead`] per overlapping
    /// part (<= 2 spans for the row ranges this cell uses). Decode a span's
    /// row j (global `first_row + j`) with [`decode_row_wpre_fast`] over
    /// `&span.trits[boff..]` where `boff = (first_row + j - span first local
    /// row) * n / 5 - span_b0` and `d0 = ((local row) * n) % 5` — the helper
    /// [`span_row_offset`] returns both.
    pub fn read_expert_row_span(
        &mut self,
        lay: &ExpertRowLayout,
        r0: usize,
        r1: usize,
    ) -> Result<Vec<SpanRead>, String> {
        let mut out = Vec::new();
        for part in &lay.parts {
            let lo = r0.max(part.first_row);
            let hi = r1.min(part.first_row + part.rows);
            if lo >= hi {
                continue;
            }
            let l0 = lo - part.first_row;
            let l1 = hi - part.first_row;
            let n = part.n;
            let tb0 = l0 * n / 5;
            let tb1 = (l1 * n).div_ceil(5).min(part.trit_bytes);
            let mut trits = vec![0u8; tb1 - tb0];
            {
                let st = &mut self.files[part.trit_file];
                st.read_bytes_abs(part.trit_start + tb0 as u64, tb1 - tb0, &mut trits)?;
            }
            let mut ratio = vec![0u8; (l1 - l0) * part.ratio_row_bytes];
            {
                let st = &mut self.files[part.ratio_file];
                st.read_bytes_abs(
                    part.ratio_start + (l0 * part.ratio_row_bytes) as u64,
                    ratio.len(),
                    &mut ratio,
                )?;
            }
            let mut scales = vec![0u8; (l1 - l0) * part.scale_row_bytes];
            {
                let st = &mut self.files[part.scale_file];
                st.read_bytes_abs(
                    part.scale_start + (l0 * part.scale_row_bytes) as u64,
                    scales.len(),
                    &mut scales,
                )?;
            }
            out.push(SpanRead {
                first_row: lo,
                rows: hi - lo,
                n,
                base_elem: l0 * n,
                base_byte: tb0,
                trits,
                ratio,
                scales,
            });
        }
        Ok(out)
    }

    /// Reference decode of a row range through the FROZEN [`decode_row_w`]
    /// kernel over whole-part slices — the P3 fast kernel's correctness
    /// anchor. Returns (row, wpre) pairs in the requested order.
    pub fn decode_rows_wpre_ref(
        &mut self,
        key: &str,
        rows: &[usize],
    ) -> Result<Vec<(usize, Vec<f32>)>, String> {
        let (_, _, n_full) = *self
            .spec
            .expert_shapes
            .get(key)
            .ok_or_else(|| format!("'{key}' is not an expert key"))?;
        let trit_locs = self.locs(&format!("{key}.trits"))?;
        let ratio_locs = self.locs(&format!("{key}.ratio"))?;
        let scale_locs = self.locs(&format!("{key}.scale"))?;
        let parts = self.expert_part_shapes(key)?;
        let signs = self
            .spec
            .signs
            .get(&(n_full as u32))
            .ok_or_else(|| format!("no signs[{n_full}] in pack.json"))?
            .clone();
        let levels = self.spec.levels;

        let mut trits = Vec::new();
        let mut ratio = Vec::new();
        let mut scales = Vec::new();
        let mut row_w = vec![0f32; n_full];
        let mut row_rot = vec![0f32; n_full];
        let mut out = Vec::with_capacity(rows.len());
        let mut at = 0usize;
        for p in 0..4 {
            let (o, n) = parts[p];
            self.read_loc(&trit_locs[p], &mut trits)?;
            self.read_loc(&ratio_locs[p], &mut ratio)?;
            self.read_loc(&scale_locs[p], &mut scales)?;
            let scale_per_row = n / SCALE_GROUP;
            let ratio_per_row = n / (STEP_GROUP * CODES_PER_RATIO_BYTE);
            let want: Vec<usize> = rows
                .iter()
                .filter(|r| **r >= at && **r < at + o)
                .map(|r| r - at)
                .collect();
            for r in want {
                decode_row_w(
                    &trits,
                    &ratio,
                    &scales,
                    r,
                    n,
                    scale_per_row,
                    ratio_per_row,
                    &levels,
                    &signs,
                    &mut row_w,
                    &mut row_rot,
                );
                out.push((at + r, row_w.clone()));
            }
            at += o;
        }
        Ok(out)
    }
}

/// Per-part row geometry for streaming reads (plan 001 P3).
#[derive(Clone, Copy)]
pub struct PartRows {
    pub first_row: usize,
    pub rows: usize,
    pub n: usize,
    pub trit_file: usize,
    pub trit_start: u64,
    pub trit_bytes: usize,
    pub ratio_file: usize,
    pub ratio_start: u64,
    pub ratio_row_bytes: usize,
    pub scale_file: usize,
    pub scale_start: u64,
    pub scale_row_bytes: usize,
}

/// Whole-tensor row layout for [`PackOpen::read_expert_row_payload`].
#[derive(Clone)]
pub struct ExpertRowLayout {
    pub parts: Vec<PartRows>,
}

/// One part-overlapping payload span from
/// [`PackOpen::read_expert_row_span`].
#[derive(Clone)]
pub struct SpanRead {
    /// first global row covered by this span
    pub first_row: usize,
    /// rows covered
    pub rows: usize,
    /// row width
    pub n: usize,
    /// element index (within the part) of the span's first row start
    pub base_elem: usize,
    /// byte index (within the part's trits) of the span's first byte
    pub base_byte: usize,
    /// trit bytes of the span
    pub trits: Vec<u8>,
    /// ratio bytes, row-aligned (n/16 per row)
    pub ratio: Vec<u8>,
    /// f16 scale bytes, row-aligned ((n/256)*2 per row)
    pub scales: Vec<u8>,
}

impl SpanRead {
    /// Byte offset of row `j` (0-based within the span) inside `trits`, and
    /// the element offset `d0` of the row start within that slice — the two
    /// arguments [`decode_row_wpre_fast`] needs beyond the slice.
    pub fn row_offset(&self, j: usize) -> (usize, usize) {
        let abs = self.base_elem + j * self.n;
        let boff = abs / 5 - self.base_byte;
        let d0 = abs % 5;
        (boff, d0)
    }

    /// Per-row ratio bytes and scale bytes (both row-aligned).
    pub fn ratio_row(&self, j: usize) -> (&[u8], &[u8]) {
        let rb = self.n / (STEP_GROUP * CODES_PER_RATIO_BYTE);
        let sb = (self.n / SCALE_GROUP) * 2;
        (
            &self.ratio[j * rb..(j + 1) * rb],
            &self.scales[j * sb..(j + 1) * sb],
        )
    }
}

/// Fast streaming decode of one row's PRE-rotation weights
/// (`digits·(scale·step)·signs`) — the LEG-4 row unit (plan 001 P3): the
/// signs stay in the row and the Hadamard is applied to the ACTIVATION once
/// per layer, never per row. Bit-identical to the wpre half of
/// [`decode_row_w`] (same expressions, same order); `d0` is the row's element
/// offset inside `trits[0]` (rows are not byte-aligned: n/5 is fractional).
#[allow(clippy::too_many_arguments)]
pub fn decode_row_wpre_fast(
    trits: &[u8],
    d0: usize,
    ratio: &[u8],
    scales_f16: &[u8],
    n: usize,
    levels: &[f32; 4],
    signs: &[f32],
    row_w: &mut [f32],
) {
    assert_eq!(row_w.len(), n);
    for (g, chunk) in row_w.as_chunks_mut::<STEP_GROUP>().0.iter_mut().enumerate() {
        let mut nnz = 0i32;
        let mut digits = [0i8; STEP_GROUP];
        for (t, slot) in digits.iter_mut().enumerate() {
            let d = tern_digit(trits, d0 + g * STEP_GROUP + t);
            if d != 0 {
                nnz += 1;
            }
            *slot = d;
        }
        let code =
            ((ratio[g / CODES_PER_RATIO_BYTE] >> (2 * (g % CODES_PER_RATIO_BYTE))) & 3) as usize;
        let used = (if nnz < 1 { 1.0f32 } else { nnz as f32 }).sqrt();
        let step = (1.0f32 + levels[code] / used).clamp(0.125, 2.0);
        let sc = read_f16_le(&scales_f16[(g / 64) * 2..]);
        let sc = if sc < 1e-8 { 1e-8 } else { sc };
        let m = sc * step;
        for (t, slot) in chunk.iter_mut().enumerate() {
            *slot = digits[t] as f32 * m;
        }
    }
    for (slot, s) in row_w.iter_mut().zip(signs.iter()) {
        *slot *= *s;
    }
}

/// The P4b fused kernel: decode each STEP_GROUP inline and accumulate the
/// dot products per column — no `row_w` materialization. The rounding chain
/// per element is BIT-IDENTICAL to `decode_row_wpre_fast` + `dot_cols`:
/// `(digits*m)` rounds, `*signs[k]` rounds, each MAC rounds, and each
/// column's accumulator sees the terms in the same ascending-k order
/// (groups ascending, elements ascending within a group). Gated by the
/// plan 001 P4b pre-registration (G1 anchor below; the caller's selfcheck
/// refuses on any drift).
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub fn decode_row_wpre_fast_fused_dot(
    trits: &[u8],
    d0: usize,
    ratio: &[u8],
    scales_f16: &[u8],
    n: usize,
    levels: &[f32; 4],
    signs: &[f32],
    cols: &[&[f32]],
    out: &mut [f32],
) {
    assert_eq!(out.len(), cols.len());
    for (o, col) in cols.iter().enumerate() {
        assert_eq!(col.len(), n, "col {o} width");
    }
    for slot in out.iter_mut() {
        *slot = 0.0;
    }
    let mut accs = vec![0f32; cols.len()];
    let groups = n / STEP_GROUP;
    for g in 0..groups {
        let mut nnz = 0i32;
        let mut digits = [0i8; STEP_GROUP];
        for (t, slot) in digits.iter_mut().enumerate() {
            let d = tern_digit(trits, d0 + g * STEP_GROUP + t);
            if d != 0 {
                nnz += 1;
            }
            *slot = d;
        }
        let code =
            ((ratio[g / CODES_PER_RATIO_BYTE] >> (2 * (g % CODES_PER_RATIO_BYTE))) & 3) as usize;
        let used = (if nnz < 1 { 1.0f32 } else { nnz as f32 }).sqrt();
        let step = (1.0f32 + levels[code] / used).clamp(0.125, 2.0);
        let sc = read_f16_le(&scales_f16[(g / 64) * 2..]);
        let sc = if sc < 1e-8 { 1e-8 } else { sc };
        let m = sc * step;
        for t in 0..STEP_GROUP {
            let k = g * STEP_GROUP + t;
            // the same two-rounding chain the unfused path stores into row_w
            let w = digits[t] as f32 * m * signs[k];
            for (o, col) in cols.iter().enumerate() {
                accs[o] += w * col[k];
            }
        }
    }
    out.copy_from_slice(&accs);
}

/// The optional output buffers for one expert decode.
#[derive(Default)]
pub struct ExpertRead<'a> {
    pub out: Option<&'a mut [u16]>,
    pub wpre: Option<&'a mut [f32]>,
    pub wpre0: Option<&'a mut [f32]>,
    pub wpost0: Option<&'a mut [f32]>,
    pub want_diag: bool,
}

pub struct ExpertDiag {
    /// part-0 ternary digits (o0·n)
    pub digits: Vec<i8>,
    /// part-0 per-group steps (o0·n/4)
    pub steps: Vec<f32>,
    pub rows: usize,
    pub n: usize,
}

// ---------------------------------------------------------------------------
// pure decode kernels (unit-tested without files)
// ---------------------------------------------------------------------------

/// steps for group `g` of row `r` — unpack.py order:
/// `clamp(1 + levels[code]/sqrt(max(nnz,1)), 0.125, 2.0)`, all f32.
#[inline]
pub fn steps_of_group(
    trits: &[u8],
    ratio: &[u8],
    r: usize,
    n: usize,
    ratio_per_row: usize,
    g: usize,
    levels: &[f32; 4],
) -> f32 {
    let mut nnz = 0i32;
    for t in 0..4 {
        if tern_digit(trits, r * n + g * 4 + t) != 0 {
            nnz += 1;
        }
    }
    let rb = ratio[r * ratio_per_row + g / CODES_PER_RATIO_BYTE];
    let code = ((rb >> (2 * (g % CODES_PER_RATIO_BYTE))) & 3) as usize;
    let used = (if nnz < 1 { 1.0f32 } else { nnz as f32 }).sqrt();
    (1.0f32 + levels[code] / used).clamp(0.125, 2.0)
}

/// One row's weights — unpack.py's elementwise chain, bit-exact:
/// digits → `w = trits·(scale·steps)` → `× signs` into `row_w`; then the
/// Hadamard rotation into `row_rot` (butterfly per 512-slab, then the
/// matrix scale — a different summation order than torch's gemm by design:
/// the measured-band pin).
#[allow(clippy::too_many_arguments)]
pub fn decode_row_w(
    trits: &[u8],
    ratio: &[u8],
    scales_f16: &[u8],
    r: usize,
    n: usize,
    scale_per_row: usize,
    ratio_per_row: usize,
    levels: &[f32; 4],
    signs: &[f32],
    row_w: &mut [f32],
    row_rot: &mut [f32],
) {
    for (g, chunk) in row_w.as_chunks_mut::<STEP_GROUP>().0.iter_mut().enumerate() {
        let mut nnz = 0i32;
        let mut digits = [0i8; 4];
        for (t, slot) in digits.iter_mut().enumerate() {
            let d = tern_digit(trits, r * n + g * 4 + t);
            if d != 0 {
                nnz += 1;
            }
            *slot = d;
        }
        let rb = ratio[r * ratio_per_row + g / CODES_PER_RATIO_BYTE];
        let code = ((rb >> (2 * (g % CODES_PER_RATIO_BYTE))) & 3) as usize;
        let used = (if nnz < 1 { 1.0f32 } else { nnz as f32 }).sqrt();
        let step = (1.0f32 + levels[code] / used).clamp(0.125, 2.0);
        let sc = read_f16_le(&scales_f16[(r * scale_per_row + g / 64) * 2..]);
        let sc = if sc < 1e-8 { 1e-8 } else { sc };
        let m = sc * step;
        for (t, slot) in chunk.iter_mut().enumerate() {
            *slot = digits[t] as f32 * m;
        }
    }
    for (slot, s) in row_w.iter_mut().zip(signs.iter()) {
        *slot *= *s;
    }
    row_rot.copy_from_slice(row_w);
    for slab in row_rot.as_chunks_mut::<ROTATION_BLOCK>().0 {
        wht512(slab);
    }
    for slot in row_rot.iter_mut() {
        *slot *= rotation_scale();
    }
}

/// Lookup decode over an in-memory .tern image (pure, file-free for tests).
pub fn decode_lookup_bytes(
    key: &str,
    raw: &[u8],
    spec: &Spec,
    out_bits: &mut [u16],
) -> Result<(), String> {
    let (rows, width) = (spec.lookup_rows, spec.lookup_width);
    if out_bits.len() != rows * width {
        return Err(format!("'{key}': out {} != {rows}×{width}", out_bits.len()));
    }
    let size = (rows * width).div_ceil(5);
    if raw.len() != size + rows * 2 {
        return Err(format!(
            "'{key}': {} B, expected {size} code B + {rows} f16 scales",
            raw.len()
        ));
    }
    let (codes, scales) = raw.split_at(size);
    for r in 0..rows {
        let sc = read_f16_le(&scales[r * 2..]);
        let sc = if sc < 1e-8 { 1e-8 } else { sc };
        for c in 0..width {
            let d = tern_digit(codes, r * width + c);
            out_bits[r * width + c] = bf16_bits(d as f32 * sc);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P4b G1: the fused kernel's dot output must be BIT-IDENTICAL to
    /// decode_row_wpre_fast + a sequential dot, on deterministic pseudo
    /// payloads of both widths (2048 gate_up / 512 down), 8 columns.
    #[test]
    fn fused_dot_bit_exact_vs_unfused() {
        let levels = [0.0f32, 0.0625, 0.25, 1.0];
        // deterministic pseudo-random payload (SplitMix64)
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for &n in &[2048usize, 512] {
            let groups = n / STEP_GROUP;
            let trit_bytes = (n + 4).div_ceil(5);
            let trits: Vec<u8> = (0..trit_bytes).map(|_| (rnd() & 0xFF) as u8).collect();
            let ratio_bytes = groups / CODES_PER_RATIO_BYTE;
            let ratio: Vec<u8> = (0..ratio_bytes).map(|_| (rnd() & 0xFF) as u8).collect();
            let scale_bytes = (groups / 64) * 2;
            // f16 scales: 256-entry spread, never below 1e-8
            let mut scales = Vec::with_capacity(scale_bytes);
            for _i in 0..scale_bytes / 2 {
                let bits = 0x3000u16 + ((rnd() % 0x0FFF) as u16);
                scales.extend_from_slice(&bits.to_le_bytes());
            }
            let signs: Vec<f32> = (0..n).map(|_| if rnd() & 1 == 0 { 1.0 } else { -1.0 }).collect();
            let cols: Vec<Vec<f32>> = (0..8)
                .map(|c| (0..n).map(|_| ((rnd() >> (c % 8)) & 0xFF) as f32 / 128.0 - 1.0).collect())
                .collect();
            let col_refs: Vec<&[f32]> = cols.iter().map(|v| v.as_slice()).collect();
            let mut out_fused = vec![0f32; 8];
            decode_row_wpre_fast_fused_dot(
                &trits, 0, &ratio, &scales, n, &levels, &signs, &col_refs, &mut out_fused,
            );
            let mut w = vec![0f32; n];
            decode_row_wpre_fast(&trits, 0, &ratio, &scales, n, &levels, &signs, &mut w);
            for (o, col) in col_refs.iter().enumerate() {
                let mut acc = 0f32;
                for k in 0..n {
                    acc += w[k] * col[k];
                }
                assert_eq!(
                    out_fused[o].to_bits(),
                    acc.to_bits(),
                    "fused mismatch n={n} col={o}"
                );
            }
        }
    }

    // --- bit conversions ----------------------------------------------------

    #[test]
    fn f16_widening_goldens() {
        let cases: [(u16, u32); 9] = [
            (0x0000, 0x0000_0000), // +0
            (0x0001, 0x3380_0000), // smallest subnormal → 2^-24
            (0x03FF, 0x387F_C000), // largest subnormal
            (0x0400, 0x3880_0000), // min normal 2^-14
            (0x3C00, 0x3F80_0000), // 1.0
            (0xC000, 0xC000_0000), // -2.0
            (0x7C00, 0x7F80_0000), // inf
            (0x7BFF, 0x477F_E000), // 65504
            (0x7E00, 0x7FC0_0000), // NaN (quiet)
        ];
        for (h, want) in cases {
            let got = f16_to_f32_bits(h);
            assert_eq!(got.to_bits(), want, "f16 {h:#06X}");
        }
    }

    #[test]
    fn bf16_rne_goldens() {
        let cases: [(u32, u16); 10] = [
            (0x3F80_0000, 0x3F80), // 1.0
            (0xBF80_0000, 0xBF80), // -1.0
            (0x0000_0000, 0x0000), // +0
            (0x8000_0000, 0x8000), // -0
            (0x3F80_7FFF, 0x3F80), // below tie → down
            (0x3F80_8000, 0x3F80), // tie, LSB 0 → even (down)
            (0x3F81_8000, 0x3F82), // tie, LSB 1 → up
            (0x7F7F_FFFF, 0x7F80), // carry to inf
            (0x0DA2_4260, 0x0DA2), // 1e-30 down
            (0x7149_F2CA, 0x714A), // 1e30 up
        ];
        for (bits, want) in cases {
            let got = bf16_bits(f32::from_bits(bits));
            assert_eq!(got, want, "f32 {bits:#010X}");
        }
        let nan = bf16_bits(f32::from_bits(0x7F81_2345));
        assert_eq!(nan, ((0x7F81_2345u32 >> 16) as u16) | 0x0040);
    }

    // --- ternary digits -------------------------------------------------------

    #[test]
    fn tern_digits_lowest_first() {
        // 0→[0,0,0,0,0]; 1→[1,0,0,0,0]; 2→[2,0,0,0,0]; 3→[0,1,0,0,0];
        // 81→[0,0,0,0,1]; 242 = 2·81+2·27+2·9+2·3+2 → [2,2,2,2,2]
        let packed = [0u8, 1, 2, 3, 81, 242];
        let want: [i8; 30] = [
            -1, -1, -1, -1, -1, //
            0, -1, -1, -1, -1, //
            1, -1, -1, -1, -1, //
            -1, 0, -1, -1, -1, //
            -1, -1, -1, -1, 0, //
            1, 1, 1, 1, 1,
        ];
        for (i, w) in want.iter().enumerate() {
            assert_eq!(tern_digit(&packed, i), *w, "elem {i}");
        }
    }

    // --- steps / multiplier chain ----------------------------------------------

    /// Packs TRITS (0/1/2 — not signed digits) five per byte, lowest first.
    fn pack_trits(seq: &[i8]) -> Vec<u8> {
        let mut out = vec![0u8; seq.len().div_ceil(5)];
        for (i, trit) in seq.iter().enumerate() {
            assert!((0..=2).contains(trit), "pack_trits takes trits, got {trit}");
            out[i / 5] += (*trit as u32 * POW3[i % 5]) as u8;
        }
        out
    }

    /// f32 goldens precomputed oracle-side in true f32 semantics (plan 001
    /// P2a pins): levels f32, sqrt(3), steps(code, used=√3), 0.5 × steps.
    #[test]
    fn steps_and_multiplier_goldens() {
        let levels: [f32; 4] = [
            (-0.478715181350708f64) as f32,
            (-0.10835796594619751f64) as f32,
            (0.3102559745311737f64) as f32,
            (0.83894282579422f64) as f32,
        ];
        assert_eq!(
            levels.map(|l| l.to_bits()),
            [0xbef51a28u32, 0xbdddeac8, 0x3e9ed9df, 0x3f56c4f5]
        );
        // four groups, each with digits [1,0,-1,1] (trits 2,1,0,2 → nnz=3),
        // ratio byte 0xE4 → codes [0,1,2,3] for groups 0..3
        let group = [2i8, 1, 0, 2];
        let seq: Vec<i8> = group.iter().cycle().take(16).copied().collect();
        let trits = pack_trits(&seq);
        let ratio = [0xE4u8];
        let (n, rpr) = (16usize, 1usize);
        // goldens computed in true f32 semantics (numpy float32 ops — IEEE
        // f32 division/sqrt, matching torch's f32 tensor ops; an f64-then-
        // round methodology double-rounds the division by one ulp on code 0)
        let steps_want = [0x3f393ebeu32, 0x3f6ffc09, 0x3f96ed9d, 0x3fbdffa3];
        let mult_want = [0x3eb93ebeu32, 0x3eeffc09, 0x3f16ed9d, 0x3f3dffa3];
        let sc = 0.5f32; // f16 0x3800
        assert_eq!(f16_to_f32_bits(0x3800).to_bits(), sc.to_bits());
        for g in 0..4 {
            let s = steps_of_group(&trits, &ratio, 0, n, rpr, g, &levels);
            assert_eq!(s.to_bits(), steps_want[g], "steps group {g}");
            assert_eq!((sc * s).to_bits(), mult_want[g], "mult group {g}");
        }
    }

    // --- Hadamard ---------------------------------------------------------------

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 33) as f32) / (u32::MAX as f32) - 0.5
    }

    /// Exact-arithmetic input (dyadic rationals well inside f32): butterfly,
    /// naive sequential dot, and the closed-form parity identity must agree
    /// BIT-exactly, because every partial sum is exact.
    #[test]
    fn wht512_exact_agrees_with_naive_and_identity() {
        let mut state = 0x9E3779B97F4A7C15u64;
        let v: Vec<f32> = (0..512)
            .map(|_| {
                let d = (lcg(&mut state) * 4.0).round(); // small integers ±2
                d * (1.0 / 64.0) // dyadic; 512·2/64 = 16 max — exact in f32
            })
            .collect();
        let mut got = v.clone();
        wht512(&mut got);
        for (i, g) in got.iter().enumerate() {
            let mut acc = 0f32;
            for (k, vk) in v.iter().enumerate() {
                let h = if (i & k).count_ones() % 2 == 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                acc += vk * h;
            }
            assert_eq!(g.to_bits(), acc.to_bits(), "row {i}");
        }
    }

    /// Random data: butterfly and a sequential dot differ in the last ulps
    /// (different summation orders, amplified by cancellation), so the band
    /// is measured against an f64-exact reference in relative terms.
    /// Structural bugs (a wrong sign convention, a mis-sized slab) blow past
    /// it by orders of magnitude; last-ulp summation noise is PIN-2's job
    /// against torch, never this test's.
    #[test]
    fn wht512_random_tracks_exact_reference() {
        let mut state = 0xDEADBEEFCAFEF00Du64;
        let v: Vec<f32> = (0..512).map(|_| lcg(&mut state)).collect();
        let mut got = v.clone();
        wht512(&mut got);
        let scale: f64 = v.iter().map(|x| x.abs() as f64).sum();
        let tol = 1e-2 * scale;
        for (i, g) in got.iter().enumerate() {
            let mut exact = 0f64;
            for (k, vk) in v.iter().enumerate() {
                let h = if (i & k).count_ones() % 2 == 0 {
                    1.0f64
                } else {
                    -1.0f64
                };
                exact += *vk as f64 * h;
            }
            let err = (*g as f64 - exact).abs();
            assert!(err <= tol, "row {i}: |{g} − {exact}| = {err} > {tol}");
        }
    }

    #[test]
    fn rotation_constant_golden() {
        assert_eq!(rotation_scale().to_bits(), 0x3d3504f3);
        let rot = sylvester_rotation();
        // row 0 is ALL +C: H[0][k] = (−1)^parity(0∧k) = +1
        assert_eq!(rot[0].to_bits(), 0x3d3504f3);
        assert_eq!(rot[1].to_bits(), 0x3d3504f3);
        assert_eq!(rot[511].to_bits(), 0x3d3504f3);
        // row 1 alternates +C −C …
        assert_eq!(rot[512].to_bits(), 0x3d3504f3);
        assert_eq!(rot[513].to_bits(), 0xbd3504f3);
    }

    // --- decode_row_w -----------------------------------------------------------

    /// n=512 row, digits cycling [1,0,-1,1] (nnz=3 → used=√3), codes cycling
    /// 0..3 via ratio bytes 0xE4, scales 0.5 — sample positions pinned to the
    /// python goldens; the rotated row checked against the naive ±C matvec.
    #[test]
    fn decode_row_w_golden_and_rotation() {
        let levels: [f32; 4] = [
            (-0.478715181350708f64) as f32,
            (-0.10835796594619751f64) as f32,
            (0.3102559745311737f64) as f32,
            (0.83894282579422f64) as f32,
        ];
        let n = 512usize;
        let seq: Vec<i8> = [2i8, 1, 0, 2].iter().cycle().take(n).copied().collect();
        let trits = pack_trits(&seq);
        let ratio = vec![0xE4u8; n / 16];
        let scales = 0x3800u16.to_le_bytes().repeat(n / 256); // 0.5 ×2
        let signs = vec![1.0f32; n];
        let mut row_w = vec![0f32; n];
        let mut row_rot = vec![0f32; n];
        decode_row_w(
            &trits,
            &ratio,
            &scales,
            0,
            n,
            n / 256,
            n / 16,
            &levels,
            &signs,
            &mut row_w,
            &mut row_rot,
        );
        let mult = [0x3eb93ebeu32, 0x3eeffc09, 0x3f16ed9d, 0x3f3dffa3];
        // group g has code g%4; digit at 4g+t is seq[t] = [1,0,−1,1][t]
        for g in 0..4 {
            let m = f32::from_bits(mult[g % 4]);
            for (t, d) in [(0usize, 1.0f32), (1, 0.0), (2, -1.0), (3, 1.0)] {
                let want = if d == 0.0 {
                    0.0f32.to_bits()
                } else {
                    (d * m).to_bits()
                };
                assert_eq!(row_w[g * 4 + t].to_bits(), want, "pos {}", g * 4 + t);
            }
        }
        // rotation: butterfly ±C vs the f64-exact reference — structural
        // errors blow past the band; summation-order noise is PIN-2's job.
        let c = rotation_scale();
        let wsum: f64 = row_w.iter().map(|x| x.abs() as f64).sum();
        let tol = 1e-2 * wsum;
        for (i, rr) in row_rot.iter().enumerate() {
            let mut exact = 0f64;
            for (k, wk) in row_w.iter().enumerate() {
                let h = if (i & k).count_ones() % 2 == 0 {
                    c as f64
                } else {
                    -c as f64
                };
                exact += *wk as f64 * h;
            }
            let err = (*rr as f64 - exact).abs();
            assert!(err <= tol, "rot row {i}: |{rr} − {exact}| = {err} > {tol}");
        }
    }

    // --- lookup decode --------------------------------------------------------

    fn test_spec(rows: usize, width: usize) -> Spec {
        Spec {
            levels: [0.0; 4],
            signs: HashMap::new(),
            expert_shapes: HashMap::new(),
            shapes: HashMap::new(),
            lookup: HashMap::new(),
            lookup_rows: rows,
            lookup_width: width,
        }
    }

    #[test]
    fn lookup_decode_golden() {
        let spec = test_spec(2, 4);
        // r0 digits [1,-1,0,1] (trits 2,0,1,2) + d4=1; r1 = d4, d0..d2 = [0,1,1,1]
        let b0: u32 = 2 + 9 + 2 * 27 + 81; // 221
        let b1: u32 = 2 + 2 * 3 + 2 * 9; // 26
        let mut raw = vec![b0 as u8, b1 as u8];
        raw.extend_from_slice(&0x3C00u16.to_le_bytes()); // r0 scale 1.0
        raw.extend_from_slice(&0x4000u16.to_le_bytes()); // r1 scale 2.0
        let mut out = [0u16; 8];
        decode_lookup_bytes("t", &raw, &spec, &mut out).unwrap();
        assert_eq!(
            out,
            [0x3F80, 0xBF80, 0x0000, 0x3F80, 0x0000, 0x4000, 0x4000, 0x4000]
        );
        // wrong size refuses loud
        assert!(decode_lookup_bytes("t", &raw[..raw.len() - 1], &spec, &mut out).is_err());
    }

    #[test]
    fn lookup_scale_clamp() {
        let spec = test_spec(2, 4);
        // r0 scale 0x0000 (0.0) → clamped to 1e-8. This is the ONLY
        // reachable clamp case for an f16 scale: f16's smallest positive
        // (2^-24 ≈ 5.96e-8) already sits above the 1e-8 floor, so the
        // unpack.py clamp_min_(1e-8) guards zero/negative scales, and this
        // test pins exactly that reading.
        let mut raw = vec![0u8, 0u8];
        raw.extend_from_slice(&0x0000u16.to_le_bytes());
        raw.extend_from_slice(&0x3C00u16.to_le_bytes()); // r1 = 1.0
        let mut out = [0u16; 8];
        decode_lookup_bytes("t", &raw, &spec, &mut out).unwrap();
        assert_eq!(out[0], bf16_bits(-1e-8f32));
        assert_eq!(out[4], bf16_bits(-1.0f32)); // r1 uses its own 1.0 scale
    }

    // --- q8 --------------------------------------------------------------------

    #[test]
    fn q8_math_golden() {
        let sc = 0.5f32;
        let cases: [(u8, u16); 4] = [
            (128, bf16_bits(1.0 * sc)),   // 0.5
            (127, bf16_bits(0.0)),        // 0.0
            (0, bf16_bits(-127.0 * sc)),  // -63.5
            (255, bf16_bits(128.0 * sc)), // 64.0
        ];
        for (code, want) in cases {
            let v = ((code as f32) - 127.0) * sc;
            assert_eq!(bf16_bits(v), want, "code {code}");
        }
    }
}
