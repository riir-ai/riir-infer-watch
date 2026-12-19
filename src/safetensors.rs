//! Minimal zero-dependency safetensors reader.
//!
//! Reads the 8-byte header length + JSON header, resolves tensor byte
//! ranges, and serves ranged reads (seek + read_exact — no mmap in the
//! std-only core; plan 001 P3 owns the streaming posture). Dtypes are the
//! closed set this corpus uses; anything else refuses LOUD by name (the
//! closed-list law). Header offsets are relative to the data section per
//! the safetensors spec; this reader stores absolute file offsets.

use crate::json::{self, Json};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    U8,
    I64,
    F16,
    Bf16,
    F32,
}

impl Dtype {
    pub fn from_name(name: &str) -> Option<Dtype> {
        Some(match name {
            "U8" => Dtype::U8,
            "I64" => Dtype::I64,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            "F32" => Dtype::F32,
            _ => return None,
        })
    }

    pub fn elem_size(&self) -> usize {
        match self {
            Dtype::U8 => 1,
            Dtype::I64 => 8,
            Dtype::F16 | Dtype::Bf16 => 2,
            Dtype::F32 => 4,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Dtype::U8 => "U8",
            Dtype::I64 => "I64",
            Dtype::F16 => "F16",
            Dtype::Bf16 => "BF16",
            Dtype::F32 => "F32",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// absolute file offsets
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug)]
pub struct SafeTensors {
    file: File,
    info: BTreeMap<String, TensorInfo>,
}

impl SafeTensors {
    /// Header-plane cap: the biggest header here is shared.safetensors
    /// (848 tensors ≈ 150 KB of JSON); anything over 64 MiB is not a header.
    const MAX_HEADER: u64 = 64 * 1024 * 1024;

    pub fn open(path: &Path) -> Result<SafeTensors, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_be = [0u8; 8];
        file.read_exact(&mut len_be)
            .map_err(|e| format!("{}: short header length: {e}", path.display()))?;
        let n = u64::from_le_bytes(len_be);
        if n > Self::MAX_HEADER {
            return Err(format!(
                "{}: header {} B over the {} cap",
                path.display(),
                n,
                Self::MAX_HEADER
            ));
        }
        let mut hdr = vec![0u8; n as usize];
        file.read_exact(&mut hdr)
            .map_err(|e| format!("{}: short header: {e}", path.display()))?;
        let base = 8 + n;
        let v = json::parse(&hdr).map_err(|e| format!("{}: header json: {e}", path.display()))?;
        let mut info = BTreeMap::new();
        let Json::Obj(pairs) = v else {
            return Err(format!("{}: header is not an object", path.display()));
        };
        let file_len = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        for (name, val) in pairs {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(Json::as_str)
                .and_then(Dtype::from_name)
                .ok_or_else(|| {
                    format!(
                        "{}: tensor '{name}' dtype {:?} is outside the closed set (U8/I64/F16/BF16/F32)",
                        path.display(),
                        val.get("dtype").map(|d| d.as_str().unwrap_or("?"))
                    )
                })?;
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(Json::as_arr)
                .map(|a| a.iter().map(|d| d.as_usize().unwrap_or(0)).collect())
                .ok_or_else(|| format!("{}: '{name}' has no shape", path.display()))?;
            let offsets: Vec<f64> = val
                .get("data_offsets")
                .and_then(Json::as_arr)
                .map(|a| a.iter().map(|d| d.as_f64().unwrap_or(-1.0)).collect())
                .ok_or_else(|| format!("{}: '{name}' has no data_offsets", path.display()))?;
            if offsets.len() != 2 || offsets[0] < 0.0 || offsets[1] < offsets[0] {
                return Err(format!("{}: '{name}' bad data_offsets", path.display()));
            }
            let start = base + offsets[0] as u64;
            let end = base + offsets[1] as u64;
            if end > file_len {
                return Err(format!(
                    "{}: '{name}' range [{start},{end}) exceeds file len {file_len}",
                    path.display()
                ));
            }
            let numel: usize = shape.iter().product();
            if numel * dtype.elem_size() != (end - start) as usize {
                return Err(format!(
                    "{}: '{name}' shape {:?} ({numel} × {} B) != byte range {}",
                    path.display(),
                    shape,
                    dtype.elem_size(),
                    end - start
                ));
            }
            info.insert(
                name,
                TensorInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(SafeTensors { file, info })
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.info.keys()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &TensorInfo)> {
        self.info.iter()
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.info.get(name)
    }

    /// Read `len` bytes at absolute file offset `off`, resizing `buf`.
    pub fn read_bytes_abs(
        &mut self,
        off: u64,
        len: usize,
        buf: &mut Vec<u8>,
    ) -> Result<(), String> {
        buf.resize(len, 0);
        self.file
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek to {off}: {e}"))?;
        self.file
            .read_exact(buf)
            .map_err(|e| format!("read {} B at {off}: {e}", buf.len()))
    }

    /// Read `elems` elements starting at element offset `elem_off` into
    /// `buf` (bytes). Refuses loud on any range mismatch.
    pub fn read_range(
        &mut self,
        name: &str,
        elem_off: usize,
        elems: usize,
        buf: &mut [u8],
    ) -> Result<(), String> {
        let t = self
            .info
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found"))?;
        let es = t.dtype.elem_size();
        if elem_off + elems > t.numel() {
            return Err(format!(
                "'{name}' range [{elem_off},{}) over {} elems",
                elem_off + elems,
                t.numel()
            ));
        }
        if buf.len() != elems * es {
            return Err(format!(
                "'{name}' read buffer {} B != {} elems × {} B",
                buf.len(),
                elems,
                es
            ));
        }
        let mut tmp = Vec::with_capacity(elems * es);
        self.read_bytes_abs(t.start + (elem_off * es) as u64, elems * es, &mut tmp)?;
        buf.copy_from_slice(&tmp);
        Ok(())
    }

    /// Whole-tensor read.
    pub fn read_into(&mut self, name: &str, buf: &mut Vec<u8>) -> Result<(), String> {
        let t = self
            .info
            .get(name)
            .ok_or_else(|| format!("tensor '{name}' not found"))?;
        let len = (t.end - t.start) as usize;
        self.read_bytes_abs(t.start, len, buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        // pid-scoped: two processes running the same test must never share a path
        std::env::temp_dir().join(format!(
            "riiw_st_{}_{}.safetensors",
            tag,
            std::process::id()
        ))
    }

    #[test]
    fn round_trip_header_and_ranges() {
        let path = temp_path("rt");
        let mut f = File::create(&path).unwrap();
        // two tensors: F16 [2,3] then U8 [4]; offsets relative to data start.
        // real f16 LE pairs: elements 0..6 (reading elems 2,3 → u16 2,3)
        let f16: Vec<u8> = (0u16..6).flat_map(|v| v.to_le_bytes()).collect();
        let u8s: [u8; 4] = [9, 8, 7, 6];
        let mut hdr = String::from("{");
        hdr += "\"a\":{\"dtype\":\"F16\",\"shape\":[2,3],\"data_offsets\":[0,12]},";
        hdr += "\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[12,16]}}";
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&f16).unwrap();
        f.write_all(&u8s).unwrap();
        drop(f);

        let mut st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.get("a").unwrap().dtype, Dtype::F16);
        assert_eq!(st.get("a").unwrap().numel(), 6);
        let mut buf = vec![0u8; 4];
        st.read_range("b", 0, 4, &mut buf).unwrap();
        assert_eq!(buf, vec![9, 8, 7, 6]);
        let mut buf2 = vec![0u8; 4]; // middle of "a" (2 f16 = 4 B)
        st.read_range("a", 2, 2, &mut buf2).unwrap();
        let got: Vec<u16> = buf2
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(got, vec![2, 3]);
        assert!(st.read_range("b", 0, 5, &mut [0u8; 5]).is_err());
        assert!(st.get("zzz").is_none());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn refuses_unknown_dtype_by_name() {
        let path = temp_path("dt");
        let mut f = File::create(&path).unwrap();
        let hdr = r#"{"a":{"dtype":"F8_E4M3","shape":[1],"data_offsets":[0,1]}}"#;
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&[0u8]).unwrap();
        drop(f);
        let err = SafeTensors::open(&path).unwrap_err();
        assert!(
            err.contains("F8_E4M3"),
            "error should name the dtype: {err}"
        );
        std::fs::remove_file(&path).ok();
    }
}
