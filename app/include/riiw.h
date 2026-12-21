/* The Rust static lib's C-ABI seam (src/ffi.rs) — the shell's ONLY Rust surface. */
#ifndef RIIW_H
#define RIIW_H
#include <stdint.h>

/* Run the P3 stream instrument; copy the CSV (NUL-terminated) into out.
   Returns bytes written (excl. NUL), or the NEGATIVE required size when
   out is too small, or INT32_MIN on instrument failure. */
int32_t riiw_p3_stream_summary(const char *pack_dir, uint32_t steps, char *out, uint32_t cap);

#endif
