//! Minimal zero-dependency GGUF header reader.
//!
//! Reads ONLY the header plane (magic, version, KV walk, tensor-info table).
//! Tensor data is never read — the reader answers "what is in this file and
//! how is it packed" (the plan 001 P1 census), which needs no weights license
//! consideration beyond having the file on disk.
//!
//! Spec: GGUF v3 (revision-dated format; the `general.architecture` KV and the
//! tensor-info table are the stable plane this reader consumes). Unsupported KV
//! value types refuse LOUD with the type id — never a silent skip (absence is
//! an answer).

use std::fmt;

/// Value types from the GGUF spec (v3). Negative/marker ids absent by design —
/// the reader refuses unknown positive ids by name (the closed-list law).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KvType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    U64 = 10,
    I64 = 11,
    F64 = 12,
    Array = 13,
}

impl KvType {
    fn from_u32(v: u32) -> Option<KvType> {
        Some(match v {
            0 => KvType::U8,
            1 => KvType::I8,
            2 => KvType::U16,
            3 => KvType::I16,
            4 => KvType::U32,
            5 => KvType::I32,
            6 => KvType::F32,
            7 => KvType::Bool,
            8 => KvType::String,
            10 => KvType::U64,
            11 => KvType::I64,
            12 => KvType::F64,
            13 => KvType::Array,
            _ => return None,
        })
    }
}

/// A parsed KV value. Arrays carry their element type + count; elements of
/// scalar arrays are NOT materialized (the census reads counts, never payloads).
#[derive(Debug, Clone, PartialEq)]
pub enum KvValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// element type, element count. Elements are skipped, not stored.
    Array(KvType, u64),
}

impl fmt::Display for KvValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvValue::U8(v) => write!(f, "{v}"),
            KvValue::I8(v) => write!(f, "{v}"),
            KvValue::U16(v) => write!(f, "{v}"),
            KvValue::I16(v) => write!(f, "{v}"),
            KvValue::U32(v) => write!(f, "{v}"),
            KvValue::I32(v) => write!(f, "{v}"),
            KvValue::F32(v) => write!(f, "{v}"),
            KvValue::Bool(v) => write!(f, "{v}"),
            KvValue::String(s) => write!(f, "\"{s}\""),
            KvValue::U64(v) => write!(f, "{v}"),
            KvValue::I64(v) => write!(f, "{v}"),
            KvValue::F64(v) => write!(f, "{v}"),
            // The skip count is the honest rendering: what the census wants.
            KvValue::Array(t, n) => write!(f, "<array {t:?} × {n}>"),
        }
    }
}

/// One tensor-info row: name, shape, GGML element type id, and the data offset
/// relative to the start of the data section (alignment from `general.alignment`).
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    /// GGML type id (e.g. 0=F32, 12=Q4_K family ids live in ggml's own table —
    /// this reader reports the raw id; naming is the census step's job).
    pub ggml_type: u32,
    pub offset: u64,
}

/// Parsed header plane.
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    /// (key, value) in file order.
    pub kvs: Vec<(String, KvValue)>,
    pub tensors: Vec<TensorInfo>,
    /// Byte offset where the data section starts (header end, pre-alignment).
    pub data_start: u64,
}

#[derive(Debug)]
pub struct GgufError(pub String);

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "gguf: {}", self.0)
    }
}

impl std::error::Error for GgufError {}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn new(b: &'a [u8]) -> Self {
        Cursor { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.p + n > self.b.len() {
            return Err(GgufError(format!(
                "truncated: need {n} bytes at {}, have {}",
                self.p,
                self.b.len()
            )));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
    fn string(&mut self) -> Result<String, GgufError> {
        let n = self.u64()? as usize;
        let s = self.take(n)?;
        String::from_utf8(s.to_vec()).map_err(|_| GgufError("kv string not utf-8".into()))
    }
}

fn scalar_len(t: KvType) -> Option<usize> {
    Some(match t {
        KvType::U8 | KvType::I8 | KvType::Bool => 1,
        KvType::U16 | KvType::I16 => 2,
        KvType::U32 | KvType::I32 | KvType::F32 => 4,
        KvType::U64 | KvType::I64 | KvType::F64 => 8,
        _ => return None,
    })
}

fn read_scalar(c: &mut Cursor, t: KvType) -> Result<KvValue, GgufError> {
    Ok(match t {
        KvType::U8 => KvValue::U8(c.u8()?),
        KvType::I8 => KvValue::I8(c.u8()? as i8),
        KvType::U16 => {
            let lo = c.u8()? as u16;
            KvValue::U16(lo | ((c.u8()? as u16) << 8))
        }
        KvType::I16 => match read_scalar(c, KvType::U16)? {
            KvValue::U16(v) => KvValue::I16(v as i16),
            _ => unreachable!(),
        },
        KvType::U32 => {
            let mut a = [0u8; 4];
            a.copy_from_slice(c.take(4)?);
            KvValue::U32(u32::from_le_bytes(a))
        }
        KvType::I32 => match read_scalar(c, KvType::U32)? {
            KvValue::U32(v) => KvValue::I32(v as i32),
            _ => unreachable!(),
        },
        KvType::F32 => match read_scalar(c, KvType::U32)? {
            KvValue::U32(v) => KvValue::F32(f32::from_bits(v)),
            _ => unreachable!(),
        },
        KvType::Bool => KvValue::Bool(c.u8()? != 0),
        KvType::String => KvValue::String(c.string()?),
        KvType::U64 => {
            let mut a = [0u8; 8];
            a.copy_from_slice(c.take(8)?);
            KvValue::U64(u64::from_le_bytes(a))
        }
        KvType::I64 => match read_scalar(c, KvType::U64)? {
            KvValue::U64(v) => KvValue::I64(v as i64),
            _ => unreachable!(),
        },
        KvType::F64 => match read_scalar(c, KvType::U64)? {
            KvValue::U64(v) => KvValue::F64(f64::from_bits(v)),
            _ => unreachable!(),
        },
        KvType::Array => {
            let et = KvType::from_u32(c.u32()?)
                .ok_or_else(|| GgufError("array element type unknown".into()))?;
            let n = c.u64()?;
            if et == KvType::Array {
                return Err(GgufError(
                    "nested arrays refused (never seen in practice)".into(),
                ));
            }
            if let Some(w) = scalar_len(et) {
                let bytes = (n as usize)
                    .checked_mul(w)
                    .ok_or_else(|| GgufError("array size overflow".into()))?;
                c.take(bytes)?;
            } else {
                // array of strings: n × (u64 len + bytes) — walk to stay exact.
                for _ in 0..n {
                    c.string()?;
                }
            }
            KvValue::Array(et, n)
        }
    })
}

/// Parse the header plane from a full file image (mmap or read bytes).
/// Only the leading bytes are touched; the data section is never read.
pub fn parse(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    let mut c = Cursor::new(bytes);
    let magic = c.u32()?;
    if &magic.to_le_bytes() != b"GGUF" {
        return Err(GgufError(format!("bad magic {magic:#010x} — not GGUF")));
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError(format!(
            "unsupported GGUF version {version} (read 2..=3)"
        )));
    }
    let tensor_count = c.u64()?;
    let kv_count = c.u64()?;

    let mut kvs = Vec::new();
    for _ in 0..kv_count {
        let key = c.string()?;
        let vt = KvType::from_u32(c.u32()?)
            .ok_or_else(|| GgufError(format!("kv `{key}`: unknown value type id")))?;
        let val = read_scalar(&mut c, vt)?;
        kvs.push((key, val));
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(1 << 20) as usize);
    for _ in 0..tensor_count {
        let name = c.string()?;
        let n_dims = c.u32()?;
        if n_dims > 8 {
            return Err(GgufError(format!(
                "tensor `{name}`: absurd n_dims {n_dims}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.push(TensorInfo {
            name,
            n_dims,
            dims,
            ggml_type,
            offset,
        });
    }

    Ok(GgufHeader {
        version,
        tensor_count,
        kv_count,
        kvs,
        tensors,
        data_start: c.p as u64,
    })
}

impl GgufHeader {
    pub fn kv(&self, key: &str) -> Option<&KvValue> {
        self.kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    /// `general.alignment` (default 32 per spec).
    pub fn alignment(&self) -> u64 {
        match self.kv("general.alignment") {
            Some(KvValue::U32(v)) if *v != 0 => *v as u64,
            _ => 32,
        }
    }
    pub fn architecture(&self) -> Option<&str> {
        match self.kv("general.architecture") {
            Some(KvValue::String(s)) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Build a tiny in-memory GGUF image (v3) for the selftest: two KVs of every
/// supported scalar shape + one string array + one 1-D tensor row. Exercises
/// every path `parse` has, license-free.
pub fn synthetic_fixture() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    b.extend_from_slice(&8u64.to_le_bytes()); // kv_count

    let put_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let kv = |b: &mut Vec<u8>, k: &str, t: u32, v: &[u8]| {
        put_str(b, k);
        b.extend_from_slice(&t.to_le_bytes());
        b.extend_from_slice(v);
    };

    {
        let mut s = Vec::new();
        put_str(&mut s, "packofpups_test");
        kv(&mut b, "general.architecture", 8, &s);
    }
    kv(&mut b, "general.alignment", 4, &32u32.to_le_bytes());
    kv(&mut b, "test.u8", 0, &[7]);
    kv(&mut b, "test.bool", 7, &[1]);
    kv(&mut b, "test.u32", 4, &1234u32.to_le_bytes());
    kv(&mut b, "test.f32", 6, &0.5f32.to_le_bytes());
    kv(&mut b, "test.u64", 10, &9_999_999u64.to_le_bytes());
    // array of strings × 3
    {
        put_str(&mut b, "test.str_arr");
        b.extend_from_slice(&13u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes()); // String
        b.extend_from_slice(&3u64.to_le_bytes());
        for s in ["a", "bb", "ccc"] {
            put_str(&mut b, s);
        }
    }

    // tensor row: name, n_dims=1, dim=[4], type=F32(0), offset=0
    put_str(&mut b, "blk.0.attn_q.weight");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());

    b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_round_trip() {
        let img = synthetic_fixture();
        let h = parse(&img).expect("fixture must parse");
        assert_eq!(h.version, 3);
        assert_eq!(h.tensor_count, 1);
        assert_eq!(h.kv_count, 8);
        assert_eq!(h.architecture(), Some("packofpups_test"));
        assert_eq!(h.alignment(), 32);
        assert_eq!(h.kv("test.u64"), Some(&KvValue::U64(9_999_999)));
        assert_eq!(h.kv("test.f32"), Some(&KvValue::F32(0.5)));
        assert_eq!(h.kv("test.bool"), Some(&KvValue::Bool(true)));
        assert_eq!(
            h.kv("test.str_arr"),
            Some(&KvValue::Array(KvType::String, 3))
        );
        let t = &h.tensors[0];
        assert_eq!(t.name, "blk.0.attn_q.weight");
        assert_eq!(t.dims, vec![4]);
        assert_eq!(t.ggml_type, 0);
        assert_eq!(t.offset, 0);
        // data starts right after the header plane
        assert_eq!(h.data_start as usize, img.len());
    }

    #[test]
    fn bad_magic_refuses() {
        let mut img = synthetic_fixture();
        img[0] = b'X';
        let err = parse(&img).unwrap_err();
        assert!(err.0.contains("bad magic"), "{err}");
    }

    #[test]
    fn unknown_kv_type_refuses_by_id() {
        // Purpose-built poison image (mutating the fixture would misplace the
        // ghost kv AFTER the tensor table — GGUF orders kvs before tensors).
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        b.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        b.extend_from_slice(&(5u64).to_le_bytes()); // key len
        b.extend_from_slice(b"ghost");
        b.extend_from_slice(&9u32.to_le_bytes()); // unassigned type id
        let err = parse(&b).unwrap_err();
        assert!(err.0.contains("unknown value type"), "{err}");
    }

    #[test]
    fn truncation_refuses() {
        let img = synthetic_fixture();
        let err = parse(&img[..img.len() - 4]).unwrap_err();
        assert!(err.0.contains("truncated"), "{err}");
    }
}
