# 003 — P3 streaming cell (bench 003)

**Status:** CLOSED — **P3 DONE** (2026-12-20; m3, three postures measured, kernel
anchor bit-exact). Method pre-registered below BEFORE the run; PROVENANCE quoted.
No pass/fail bands — a measurement cell; the vendor row is a comparison on
DIFFERENT silicon, never a bar.

## What

The expert-STREAMING subsystem on m3, per plan 001 P3: per decode step, 40
layers × 8 experts streamed from the pack's safetensors shards (ranged reads,
no expert residency), decoded with the fast LEG-4 kernel and dotted against
deterministic synthetic activations; the Engram side streams a 64-row window
from a rotating `.tern` shard per step. NOT a full-model forward (the plan's
honest-scope note stands — attention/hc/ple live in the substrate lanes).

## Pre-registered method (pinned before the run)

- **Forward form**: LEG-4 (`wpre·(H·x)`) — bench 002's in-band diagnostic
  (3.8e-3 / 7.2e-3, ρ 0.99999): signs stay in the streamed rows, the 512-wide
  Hadamard hits the activation ONCE per layer, never per row. The run-1
  refutation of raw-payload streaming (bench 002 LEG-1) is what pins this —
  payload rows are NEVER dotted against raw activations.
- **Kernel anchor**: `decode_row_wpre_fast` must equal the FROZEN
  `decode_row_w` bit-exactly on sampled rows of both widths (n = 2048 and
  512) — asserted at startup before any measurement; a mismatch aborts the
  cell.
- **Workloads** (fixed, no tuning):
  - `stream` — 12 steps, no cache, worst-case locality (seeded distinct 8 of
    256 per layer per step; every expert touched over the run).
  - `prefill` — 4 steps × 32-token batch: one dequant pass per weight row
    against 32 activation columns (the real prefill amortization).
  - `cache` — 12 steps, global LRU payload cache 512 entries (≈ 0.56 GB,
    watch-plausible), hot-set selection (64 hot experts per layer, disjoint
    per layer, p_hot 0.6) targeting ~60% hits; the MEASURED hit rate is
    reported, and at most ONE capacity adjustment is allowed if it lands
    below 0.5 (record states the change; no iterative tuning).
- **Steps**: 1 step = 40 layers × (8 experts × [1024 gate_up + 2048 down rows])
  ≈ 273 MB payload touched + 8 router-selected expert forwards + one Engram
  window.
- **Threads**: 8 scoped workers, one pack handle each (payload reads stay
  parallel; std-only — no rayon in this leaf).
- **Metrics**: wall, steps/s, tokens/s (steps × batch), payload MB + lookup MB
  touched, cache hits/lookups, RSS via `ps -o rss=` at posture end.
- **PROVENANCE**: `scripts/bench_preflight.sh` (the fleet gate) must PASS and
  its PROVENANCE line is quoted beside the numbers; a mid-run load watch
  applies (REFLEX-style discipline) — the cell is single-process CPU, no GPU.
- **Vendor comparison row**: Loyal's published 14 tok/s decode @ 3.4 GB on M5
  Max — DIFFERENT silicon, quoted as context only, never a bar or gate.
- **Out of scope** (recorded, not measured here): tokenizer/chat, attention +
  hc/ple layers, real-router locality (synthetic selections stand in), Metal
  (CPU-only on this lane), the device itself (P5, owner-gated).

## Results (run of record)

PROVENANCE: `power=AC Power load=3.20 swap=460.19M canary=skipped powermode=2(high)
ane=ok` — preflight PASSED (riir-reflex `bench_preflight.sh`, quoted verbatim).
Kernel anchor: `[p3] selfcheck OK (fast kernel == frozen decode_row_w, 6 rows)`
— `decode_row_wpre_fast` is f32-bit-identical to the frozen `decode_row_w` on
sampled rows of both widths before any measurement.

| posture | steps×batch | wall | steps/s | tokens/s | payload MB | cache hits | RSS |
|---|---|---|---|---|---|---|---|
| stream (no cache, worst-case locality) | 12×1 | 4.26 s | 2.81 | **2.8** | 3265 (272/step) | — | **71 MB** |
| prefill (32-token batch) | 4×32 | 12.39 s | 0.32 | **10.3** | 1088 (272/step) | — | 78 MB |
| cache (LRU 512, hot-set 64/layer @ p 0.6) | 12×1 | 4.34 s | 2.77 | **2.8** | 218 (18/step) | **7168/7680 = 93.3%** | 288 MB |

Findings of record:

1. **RSS is the headline**: the no-cache stream posture holds **71 MB** while
   touching 272 MB of expert payload per step — the streaming thesis (the
   model's expert bulk never resides) holds on macOS; the vendor's 3.4 GB
   working set is an expert-cache design, ours is stream-through. 17 GB of
   model behind a 71 MB process.
2. **Dequant dominates, I/O does not (on m3)**: the cache arm hits 93.3% but
   buys ~0 tok/s (2.8 = 2.8) — the page cache already absorbs the reads and
   the fast kernel's decode+dot is the wall. The cache question moves to the
   DEVICE (P5) where flash reads cost energy, not to this box. The measured
   93.3% exceeds the ~60% sketch because the hot-set scheme (per-layer
   disjoint 64) has stronger temporal locality than the uniform-Zipf sketch —
   reported as measured, no capacity adjustment (the pre-registered adjustment
   rule armed only below 0.5).
3. **Prefill amortization**: 2.8 → 10.3 tok/s at batch 32 (3.7×) — one decode
   pass per weight row against 32 columns, exactly the prefill economics.
4. **The named next lever** (recorded, not built): fuse the decode into the
   dot pass (llama.cpp's vec_dot shape — one pass over the payload, no w[]
   materialization). The oracle's step did the same expert math in 0.118 s
   (8.5 steps/s) vs our 0.36 s — the ~3× constant-factor gap is the fusion;
   the P2b parity anchor does not depend on it (bit-exactness is per-row
   decode, which stays frozen).
5. **Vendor comparison row**: Loyal's 14 tok/s decode @ 3.4 GB is an M5 Max
   full-model reference — different silicon, different scope (full model vs
   our expert-stream subsystem). Context only, never a bar.
6. Engram window traffic is negligible per step (1.8 KB × 40-layer-equivalent
   work) — the lookup stream is real but cheap at this access pattern; its
   cost profile matters on device flash, not here.

Instruments: `src/bin/p3_stream.rs` (postures, LRU, hot-set selection, Engram
window, RSS probe); pack.rs additions `expert_row_layout` /
`read_expert_row_payload` / `read_expert_row_span` / `decode_rows_wpre_ref` /
`decode_row_wpre_fast` (the fast kernel, bit-anchored to the frozen
`decode_row_w`). Raw report: /tmp/pups-p3/report.csv (teardown-on-close;
numbers live in this record).


## Addendum — 2026-12-20 re-run variance (zed-8c19dbee@m3, P5 staging)

A fresh 2-step re-run on m3 during P5 device-cell staging (same commit lineage,
default release posture, no bench_preflight — a spot check, not a re-measure)
read stream 2.3 tok/s @ 62 MB RSS / cache 2.5 tok/s: ~18% wall-clock spread vs
the recorded 2.8 @ 71 MB, plausible box-state variance. Discipline per the
handover: the DEVICE row (`.benchmarks/004`) cites ITS OWN fresh m3 comparison
numbers with their own provenance — never this record's 2.8 silently.
selfcheck OK re-asserted on the re-run (kernel anchor holds).