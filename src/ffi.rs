//! The watchOS app shell's C-ABI seam (plan 001 P4; BOUNDARY.md carves Swift
//! glue to the shell — this module is the Rust side of that carve, host
//! plumbing only, never substrate). One entry: run the P3 stream instrument
//! and return its CSV. No allocation crosses the boundary (the caller owns
//! the output buffer); the instrument's panics are caught at the seam.

use std::ffi::c_char;
/// Run the P3 postures and copy the CSV (NUL-terminated) into `out`.
///
/// Returns the number of bytes WRITTEN excluding the NUL on success; if the
/// buffer is too small, returns the NEGATIVE required size (incl. NUL) and
/// writes nothing; on instrument panic/error returns i32::MIN.
///
/// # Safety
/// `pack_dir` must be a valid NUL-terminated C string; `out` must be
/// writable for `cap` bytes. Standard C-ABI contract, called only from the
/// generated shell.
#[no_mangle]
pub unsafe extern "C" fn riiw_p3_stream_summary(
    pack_dir: *const c_char,
    steps: u32,
    out: *mut c_char,
    cap: usize,
) -> i32 {
    let pack = std::ffi::CStr::from_ptr(pack_dir);
    let pack_dir = match pack.to_str() {
        Ok(s) => s.to_string(),
        Err(_) => return i32::MIN,
    };
    let steps = (steps as usize).clamp(1, 64);
    let csv = std::panic::catch_unwind(move || {
        crate::stream::run(&pack_dir, steps, None)
    });
    let csv = match csv {
        Ok(s) => s,
        _ => return i32::MIN,
    };
    let need = csv.len() + 1;
    if cap < need {
        return -(need as i32);
    }
    std::ptr::copy_nonoverlapping(csv.as_ptr(), out.cast::<u8>(), csv.len());
    *out.add(csv.len()) = 0;
    csv.len() as i32
}
