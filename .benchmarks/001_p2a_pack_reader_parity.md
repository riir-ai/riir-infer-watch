# Bench 001 — P2a pack-reader parity cell (plan 001)

**Status:** PASS — 46/46 oracle rows, PIN-1 bit-exact everywhere; PIN-2 inside the corrected band; PIN-3 128/128.

Date: 2026-12-20 (cell run 17:5xZ). Box: m3 (Apple M3 Max, 16 cores, AC;
`PROVENANCE: power=AC Power load=1.68 swap=460.19M canary=skipped
powermode=2(high) ane=ok` — riir-reflex `bench_preflight.sh` PASSED).
Oracle: the weights dir's own `unpack.py` (Apache-2.0, hash-pinned at P0b)
run through `tools/oracle_dump.py` (hooked `Pack` class — dumps inserted,
decode math is unpack.py's own), torch 2.11.0, dumps in `/tmp/pups-oracle/`
(19 GB, regenerable, never committed). Rust side: `pups-probe parity`
(release build), zero-dep reader `src/{json,safetensors,pack}.rs`.

## Verdicts

| pin | rows | verdict |
|---|---|---|
| PIN-1 constants | 5 (rotation 512², signs 512/2048/4096, levels) | bit-exact |
| PIN-1 digits | 2 keys (201M i8 total) | bit-exact |
| PIN-1 steps | 2 keys (50M f32 groups) | bit-exact |
| PIN-1 pre-rotation w | layer-0 full ×2 (2.15 GB + 1.07 GB f32) + part-0 ×6 | bit-exact |
| PIN-1 lookup | 5 shards (000/001/063/064/127, 320 MB bf16 each) | bit-exact |
| PIN-1 q8 | embed_tokens + lm_head (508.5M elems each) + 3 shared | bit-exact |
| PIN-1 raw | A_log, hc_norm, **mlp.gate.weight (router)** | bit-exact |
| PIN-2 bf16 finals | 8 expert keys (layers 0/1/17/39 × gate_up/down) | band PASS (below) |
| PIN-3 structural | 128 .tern shards + every expert part | PASS |

## PIN-2 measured band + the falsifier that fired

First run REJECTED on the as-registered reject "max drift > 2 bf16 ulp"
measured in element-relative ulps (max 366–481 ulp-elem). The metric was
wrong, not the decode: the Hadamard rotation is a 512-term sum whose exact
value on cancellation-heavy rows lands near zero, so a fixed absolute
summation-order drift is many ulps of THAT element while being a fraction of
one bf16 ulp of the ROW scale. Corrected band re-registered in the plan
BEFORE re-adjudication, then enforced in the bin:

- pct differing ≤ 0.1% → measured **0.0241–0.0247%** (uniform across layers
  and shapes; ≈ the f32-straddle prediction family)
- max |a−b| ≤ 2^-8 × row_max (one bf16 ulp of row scale) → measured
  **rel 8.5e-4 – 1.9e-3** (max 3.91e-3 on layer-39 gate_up), i.e. 0.25–0.5
  bf16 ulp of the row scale
- element-relative max-ulp stays a printed diagnostic (366–481 ulp-elem —
  expected, never a reject)
- f32-space diagnostic (pre-bf16, part-0 rows): 90.6% of f32 elements differ
  at maxAbs ≤ 2.5e-6 (rel ≤ 2.2e-6) — summation-order noise, collapsed by
  bf16 rounding to the 0.024% straddle.

## Format facts discovered (record of the P1b census corrections)

- `.ratio` is **1 byte per 16 trits** (four 2-bit step codes for four
  consecutive 4-trit groups) — not "per 4" as the P1b summary line said.
- The **router is raw BF16, not q8** (`mlp.gate.weight` lives unquantized in
  small.safetensors) — full-precision routing; consumed verbatim in P2b.
- `signs` covers widths {512, 2048, 4096}; 4096 is unused by any expert
  shape sampled (down=512, gate_up=2048).
- The `clamp_min_(1e-8)` on lookup/q8 scales only ever fires on ZERO (or
  negative) scales: f16's smallest positive (2^-24 ≈ 5.96e-8) is already
  above the floor. The guard is a zero-scale guard, not a precision guard.

## Runtime (informational, same box state as above)

Rust parity cell end-to-end ≈ 35 s (release, single-threaded decode ~1.6B
elements + butterfly + reads of the 19 GB oracle dumps). Oracle dump ≈ 4 min
(torch CPU). The butterfly decode is the production posture for P3 streaming
(O(n log n)); a sequential-dot reference was measured only in unit tests.

## Cleanup

No worktrees/target dirs created; `/tmp/pups-oracle` (19 GB) kept while plan
001 P2b/P3 are open (the parity cell re-runs against it), removed at plan
close per the teardown law. Repo tree committed clean.
