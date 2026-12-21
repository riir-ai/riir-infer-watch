# Bench 004 — P4 app shell: the watchOS simulator cell (plan 001)

**Status:** DONE — the shell + FFI seam LANDED; the 1-step simulator cell ran the FULL
P3 instrument (selfcheck included) inside the Apple Watch Ultra 4 (49mm) simulator and
returned the CSV through the C-ABI seam.

**Date:** 2026-12-22 (cell run ~05:5x +07). Box: m3; Xcode 27.3 (27C47), watchOS 27.3
simulator, XcodeGen 2.49.1 (installed this lane via brew — the P4 toolchain probe found
it absent); Rust lib built at the 1.99.0 toolchain pin (the plan's note: watchos rust-std
lives there, not stable), `aarch64-apple-watchos-sim`, release staticlib.

## What landed (the P4 residue — plan 001)

- **`src/stream.rs`** — the P3 instrument's core moved VERBATIM out of the bin (one
  instrument, two front ends: the `p3-stream` bin CLI byte-identical, and the new
  `crate::stream::run(pack_dir, steps, report) -> String`). The math, constants, posture
  list, kernel bit-anchor selfcheck and output shape are unchanged; the bin smoke-run on
  m3 reproduced the instrument's CSV shape (1-step: stream 2.3 @ 65 MB — consistent with
  the bench-003 variance addendum's fresh read).
- **`src/ffi.rs`** — the watchOS shell's C-ABI seam (`riiw_p3_stream_summary(pack_dir,
  steps, out, cap) -> i32`, the documented two-call contract: negative = required size,
  INT32_MIN = refusal; no allocation crosses the boundary; instrument panics caught at
  the seam). BOUNDARY.md's carve: host plumbing, never substrate.
- **`app/`** — `project.yml` (XcodeGen: watchOS `application` target, WKWatchOnly,
  arm64 sim), `Sources/WatchApp.swift` (SwiftUI: pack path + steps fields, run button,
  auto-run at launch, CSV text), `include/riiw.h` + `module.modulemap` (the Swift-facing
  module). The generated `riiw-shell.xcodeproj` and `.dd/` are NOT committed (regenerable:
  `xcodegen generate`).
- **One instrument fix of record**: `rss_kb()` degraded gracefully — the watch-sim shell
  has NO `ps`, and the old `expect("ps")` panicked the instrument in-sim (caught by the
  seam as INT32_MIN, which is how the failure surfaced). The CSV keeps its column; the
  bin's host behavior is byte-identical (ps present, same parse).

## The cell (1-step posture, sim run through the seam)

| posture | steps | batch | wall_s | steps_per_s | tokens_per_s | payload_MB | cache | rss_kb |
|---|---|---|---|---|---|---|---|---|
| stream | 1 | 1 | 0.354 | 2.824 | **2.8** | 272.1 | 0/0 | 0* |
| prefill | 1 | 32 | 2.978 | 0.336 | **10.7** | 272.1 | 0/0 | 0* |
| cache | 1 | 1 | 0.386 | 2.593 | **2.6** | 147.1 | 294/640 | 0* |

\* rss_kb = 0 is the DISCLOSED in-sim degradation (no `ps` on the sim runtime) — the
shell cell's RSS claim is therefore UNMEASURED here; the host RSS rows (bench 003:
71 MB stream / 78 MB prefill) remain the memory rows of record. The sim numbers sit
on the same Apple-silicon class as the m3 host rows (2.8/10.3/2.6) — sim-vs-host deltas
are noise-class at 1 step and carry NO promotion or claim.

## Honest scope

The app shell is SCAFFOLD + CELL, not a product UI: one screen, two fields, a run
button. The device cell (P5) stays owner-gated — the simulator does NOT measure the
device bar (≥ 0.47 tok/s on-device) or the jetsam budget; those need the physical watch
(the owner's pairing prerequisites list stands in plan 001). The pack path in-sim reads
HOST paths (the simulator shares the filesystem); a device run provisions a subset via
USB-C per the plan.

## Instruments + commands of record

- lib: `rustup run 1.99.0-aarch64-apple-darwin cargo build --release --target
  aarch64-apple-watchos-sim` (release staticlib `libriir_infer_watch.a`)
- shell: `(cd app && xcodegen generate && xcodebuild -project riiw-shell.xcodeproj
  -scheme riiw-shell -destination 'platform=watchOS Simulator,id=E4A00F02-…' -derivedDataPath .dd build)`
- run: `xcrun simctl install <UD> …/riiw-shell.app && xcrun simctl launch <UD>
  ai.riir.riiw-shell` (the app auto-runs 1 step at launch and writes the CSV to its
  container `tmp/riiw_out.csv` — console-pty capture proved unreliable on watchOS sim;
  the file is the machine-verifiable channel).
