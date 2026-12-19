# riir-infer-watch

On-device streaming inference POC: **Pack of Pups on an Apple Watch**.

The vendor (Loyal AI, 2026-12-17) claims their 35B ternary-MoE + Engram-lookup model runs on
an Apple Watch Ultra 4 at **0.47 tok/s**, reading most shared weights from storage. This repo
POCs that claim: read the ternary weights, stream them, run the forward, measure it on the
watch. Bar of record: **reproduce or beat 0.47 tok/s on the device, RSS within the watch app
budget** — or explain the gap with a measured number.

Context: `../katgpt-rs/.research/718_Pack_of_Pups_Ternary_MoE_Engram_Validation.md` (fusion
map), `.plans/001_watch_streaming_poc.md` (the plan), `.research/001_weights_provenance.md`
(license + card facts + the vendor-surface discrepancy).

## Status

- **P0 license gate: RESOLVED** — weights are Apache-2.0 (HF card, fetched 2026-12-19).
- Weights NOT downloaded yet; `hf download LoyalAI/Pack-of-Pups --local-dir weights/Pack-of-Pups`
  is the restore command (`weights/` is gitignored, re-downloadable — never committed).
- Reader scaffold: `pups-probe` bin (zero-dep GGUF header probe) with an in-memory selftest.
- watchOS: SDK 27.3 present; `aarch64-apple-watchos` rust target added 2026-12-19.

## Quick start

```sh
cargo test                                  # the reader selftest (license-free, no weights)
cargo run --bin pups-probe -- --selftest    # the same, as a CLI
cargo run --bin pups-probe -- weights/Pack-of-Pups/<file>.gguf   # real-file census (P1)
```

## Laws

1. **Zero sibling cargo deps** — `std`-only core (leaf law, reference-port style).
2. **Weights never enter the repo** — `weights/` gitignored; hashes pinned in `.research/001`.
3. **License wall** — upstream is Apache-2.0 (Pups ← Qwen4-35B-A3B); lifted code carries
   attribution here, never upstream edits.
4. **A missing thing is said, never faked** — no Metal claim on watch (CPU-only POC), no
   invented memory numbers; the watch app budget is MEASURED at P4/P5.
5. **Numbering discipline** — monotonic, never reused; read the dir's `.highwater` first.
