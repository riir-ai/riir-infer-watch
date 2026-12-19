# 002 — P2b one-layer forward parity (lane A oracle, bench 002)

**Status:** CLOSED — **P2b PASS** (all gates, layers 0 + 17, 2026-12-20). Thresholds
pinned below BEFORE any comparison ran (PIN-2 / verdict `b281dca0` r2); the first
run refuted the pre-registered LEG-1 primary reading, the pre-declared diagnostic
legs adjudicated the convention (see "Convention correction"), and the corrected
primary passes every gate with the SAME bands. Never re-tuned.

## What

One-layer MoE forward parity: our Rust decode+forward over the NATIVE Pack-of-Pups
vs the prism-fork llama.cpp oracle over the LOCALLY CONVERTED GGUF (lane A of the
pre-registered ladder in plan 001; lane C = PyTorch reference is the DROP-TARGET on
any A failure, escalation B = the patch's CUDA lane on the 4090).

## Oracle materialization (the failure gate — PASSED)

- fork at pinned commit `751851bfd6e0cb217eadcb5d086b5affc391db66`, patch applied,
  CPU cmake build (Metal initialized for aux ops; PTQ1_S has no Metal kernel — the
  expert matmuls run the ggml-cpu generic scalar path by construction).
- conversion `pups2gguf.py` → `weights/pack-of-pups-PTQ1_S.gguf` 17,131,740,704 B
  (882 tensors; the repo's own published size), `--verify-only` round-trip VERIFIED
  (experts L0/L17/L39 gate_up+down bit-exact vs the pack payload reference; lookup
  shards 0/127).
- GGUF KV: expert_count 256, expert_used 8, n_ff_exp 512, n_ff_shexp 512, 40 layers,
  hidden 2048; `expert_weights_scale` ABSENT (w_scale skip), `swiglu_clamp_exp`
  ABSENT (plain swiglu_split path).
- GGUF tensor types (blk.0): `ffn_gate_inp.weight` F32 [2048,256] (the GGUF stage
  wrote the router as F32; the pack's raw BF16 → f32 is exact, same values),
  `ffn_gate/up_exps` PTQ1_S [2048,512,256], `ffn_down_exps` PTQ1_S [512,2048,256],
  shared expert Q8_0, `ffn_gate_inp_shexp` F32 [2048].
- Oracle run: ONE token ("Hello"[0], pos 0), eval-callback dump at
  `hc_mixed-{0,17}` (pin i — llama.cpp's OWN FFN input, never our embedding/attention
  path) + logits/probs/topk/weights/gate/up/swiglu/down/moe_out/shexp/gated/ffn_out
  for layers 0 and 17. Decode wall 0.118 s (no latency claim — parity cell only).

## Comparability pins (declared before the run)

**(ii) BASIS.** Pinned from the converter source (`pups2gguf.py::expert_blocks`):
the GGUF ternary payload decodes to the **pre-signs, pre-Hadamard** weight
(`ref = trits·(scale·steps)` — the verify reference is literally "unpack.py
Pack.expert **before the sign / rotation step**"). The patch computes
`W_f = W·H·D`, `x̃ = D⊙(H·x)` ⇒ `W_f·x̃ = W·(H·H)·x = W·x` — the **net expert
operator is `Q_raw·x`**, the no-signs ternary decode dotted against the raw
captured activation. Declared comparison forms on our side (same decoder, same
payload, PIN-1-proven):
- **LEG-1 (PRIMARY, gated)** — `Q_raw·x`: `wpre·signs` to strip signs (s²=I),
  raw x. Expected agreement with the oracle within the q8-activation band.
- **LEG-2 (diagnostic, ungated)** — `wpre·x` (signs kept).
- **LEG-3 (diagnostic, ungated, P3-decision data)** — `out·x` (the pack's final
  post-rotation bf16 weight vs raw x). If LEG-3 also passes the band, P3 streaming
  may consume `out` directly with NO activation transform; if it fails, P3 carries
  the activation transform (form = whichever diagnostic leg agrees).

**(iii) BANDS (pre-registered, numeric, BEFORE adjudication).**

| metric | gate | band |
|---|---|---|
| A-lane expert + shared-expert outputs & intermediates (`ffn_moe_out`, `ffn_shexp_gated`, `ffn_out`, `ffn_shexp`, `ffn_moe_gate/up/swiglu/down`) | rel_rms ≤ **2e-2** ∧ Pearson ρ ≥ **0.999** | q8-activation construction band: the CPU PTQ1_S dot quantizes activations to Q8_0 (per-32-group, d = fp16(max)/127, per-element err ≤ d/2 ⇒ dot rel err ~ rms(δ)/rms(x) ~ 1e-2 worst case; 2× headroom). "bit-exact" is unreachable on A and is NOT the goal. |
| router `ffn_moe_logits` + `ffn_moe_probs` (F32 weights both sides, identical values) | rel_rms ≤ **1e-3** | accumulation-order only |
| `ffn_moe_weights_norm` (renorm, per matched expert id) | rel_rms ≤ **1e-3** | exact probs renorm (clamp Σ ≥ 6.103515625e-5) |
| router top-8 SET | equality, OR exactly-one-pair adjacent (rank8,rank9) swap with oracle \|p8−p9\| < **5e-4** | tie margin (BF16-free F32 router; near-ties flip legitimately). Measured oracle L0 gap 3.3e-5 — inside margin. |

rel_rms = ‖ours − oracle‖ / (‖oracle‖ + 1e-9), oracle row RMS as the scale.
max_abs is recorded as a diagnostic, never a gate (near-zero elements explode it).

**Adjudication rule.** P2b PASSES iff LEG-1 passes every gate above on BOTH layers
(0 and 17). A LEG-1 failure triggers the plan's triage (decode vs unpack.py anchor
first → converter check → patch-side bug candidate → drop to C); tuning either
side toward the other is forbidden.

**C-band (registered, unrun).** Lane C (PyTorch reference forward from
unpack.py-decoded tensors) carries the f32 accumulation bound: rel_rms ≤ 1e-4
per output tensor (f32 sequential vs torch matmul order), ρ ≥ 0.99999. Armed
only on an A failure.

## Box state (provenance)

m3 / macOS 27.2.1 / Apple M3 Max 16 cores / 64 GiB; AC power, charged; load ~4%
at harness start; `/tmp/pups-p2b` work dir (fork 226 MB + stage ~22 GB + GGUF
17.1 GB + dump <1 MB); commit of record lands at completion (no remote — the
local commit is the arbiter). No latency claims are made by this record.

## Convention correction (from run 1 — recorded, not re-tuned)

Run 1 gated LEG-1 (`Q_raw·x` — my reading of the patch comment with W = the
stored payload) as primary and **FAILED it honestly**: rel_rms ~1.0–1.4, ρ ≈ 0.06,
while router/shared/q8 legs all passed. Per the pre-declared diagnostic legs +
the plan's triage rule, the failure was attributable to the basis reading, not
the decode (PIN-1 anchor green) nor the converter (verify bit-exact):

- **The patch comment's `W` is the ORIGINAL weight, not the payload.**
  `W_f = W·H·D` **is the stored ternary payload** (P ≈ quantize(W_orig·H·D) —
  incoherence processing for ternary quantization), and `x̃ = D⊙(H·x)` is the
  paired activation transform: net = `W_f·x̃ = W_orig·H·D·D·H·x = W_orig·x`.
- On our side the same operator is `row_rot·x` — the pack's final post-rotation
  weight (`out`) against the RAW captured activation — and, algebraically
  identically, `wpre·(H·x)` (LEG-4).
- Confirmed empirically: PRIMARY (`out·x`) 4.0e-3/7.5e-3 ρ 0.99999; LEG-4
  3.8e-3/7.2e-3 ρ 0.99999 (identical product, different fp order); LEG-1/LEG-2
  (raw-x payload forms) ρ ≈ 0 — O(1) disagreement, an unambiguous disambiguation.
- No band moved, no threshold re-typed; the FORM selection flipped per the
  pre-registered structure. The pin (ii) clause ("a basis mismatch must never
  read as a decode bug") is exactly what fired.

## Results (run 2 — corrected primary, same bands)

| leg | L0 rel_rms | L0 ρ | L17 rel_rms | L17 ρ | gate |
|---|---|---|---|---|---|
| router logits | 6.7e-7 | 1.000000 | 6.4e-7 | 1.000000 | PASS (≤1e-3) |
| probs | 3.5e-6 | 1.000000 | 2.8e-6 | 1.000000 | PASS (≤1e-3) |
| top-8 SET | equal | — | equal | — | PASS |
| weights_norm | 2.6e-6 | — | 2.0e-6 | — | PASS (≤1e-3) |
| moe_gate | 4.7e-3 | 0.999988 | 4.2e-3 | 0.999987 | PASS (≤2e-2, ρ≥0.999) |
| moe_up | 5.0e-3 | 0.999987 | 5.2e-3 | 0.999986 | PASS |
| moe_swiglu | 3.0e-3 | 0.999995 | 6.7e-3 | 0.999978 | PASS |
| moe_down | 5.3e-3 | 0.999986 | 8.5e-3 | 0.999964 | PASS |
| **ffn_moe_out** | **4.0e-3** | **0.999992** | **7.5e-3** | **0.999972** | **PASS** |
| ffn_shexp | 4.5e-3 | 0.999990 | 1.3e-2 | 0.999915 | PASS |
| ffn_shexp_gated | 4.5e-3 | 0.999990 | 1.3e-2 | 0.999915 | PASS |
| **ffn_out** | **4.1e-3** | **0.999992** | **7.6e-3** | **0.999971** | **PASS** |

Diagnostics (ungated): LEG-4 moe_out 3.8e-3 / 7.2e-3 (ρ 0.99999) — the payload
form of the same product; LEG-1 ρ 0.063 / 0.041; LEG-2 ρ 0.019 / −0.027.
shared_expert_gate sigmoid: ours 0.344404 vs oracle 0.344404 (L0), 0.090799 vs
0.090799 (L17) — exact to printed precision.

All residuals sit in the q8-activation class as predicted (the oracle's CPU
PTQ1_S dot quantizes activations to Q8_0; our f32 dot does not). No C-lane run
needed — A passed.

## P3 consequence (the LEG-3/PRIMARY finding)

The pack's final bf16 weight (`out`) consumed DIRECTLY with raw activations
reproduces the oracle within band — **no activation-side Hadamard/sign
transform is needed on the streaming path**. P3's mmap-streaming forward should
decode experts to `out` (or cache it) and matmul raw activations. The payload
form (`wpre·(H·x)`) is the equivalent alternative but costs a per-token H·x
(2048² MACs) — strictly worse for streaming. The run-1 refutation of the
"Q_raw·x" reading also settles the P3 pre-registration: do NOT stream payload
rows against raw activations.

## Instruments

- Oracle harness: `tools/p2b_oracle_harness.cpp` (eval-callback dump; build line
  in the file header) — dumped layers 0/17 at a single token.
- Cell: `src/bin/p2b_cell.rs` (`cargo run --release --bin p2b-cell --
  weights/Pack-of-Pups <dump-dir>`).
- Work dir `/tmp/pups-p2b` (fork + stage + converted GGUF + dumps) is
  teardown-on-close per the cleanup law; the GGUF itself lives in gitignored
  `weights/` (reconvertible with the documented converter command).
