# Plan 001 — riir-infer-watch: Pack of Pups on-device streaming POC

**Status:** OPEN — P0a RESOLVED; P0b DONE (149/149 SHA256SUMS verified); P1a proven; P1b DONE; **P2a DONE (46/46 parity rows, PIN-1 bit-exact, PIN-2 in corrected band, PIN-3 128/128 — `.benchmarks/001`)**; P2b DONE (lane A PASS — router exact, MoE block 3.0e-3–8.5e-3 / ρ≥0.99997 on the corrected `out·x` form, both layers; convention correction of record in `.benchmarks/002`); **P3 DONE (`.benchmarks/003`: stream 2.8 tok/s @ 71 MB RSS — no expert residency; prefill 10.3 tok/s @ batch 32; cache 93.3% hits but 0 tok/s gain on m3 — dequant dominates, cache question moves to device; kernel bit-anchored to frozen decode_row_w)**; P4 core-half DONE (device + sim rlibs cross-compile clean at 1.99.0); **P4 shell DONE (XcodeGen app + Swift glue + C-ABI seam landed; the sim cell ran the full instrument — `.benchmarks/004`)**; P5 open (owner-gated device cell — simulator numbers are NOT device claims).
**Claimed:** zed-8c19dbee@m3, 1797794700, expires 2026-12-21T14:00:00Z
**Claimed:** riir-infer-watch@m3, 1798234800, expires 2026-12-25T21:00Z — renewal 2026-12-24 (boundary-guard sweep 1233 reply): the lane is parked-of-record (P4b G2 window-gated, daily 02:30+07 check) and this lease covers the remaining items of record only — the G2 cell + bench 005 + plan-close cleanup; P5 stays owner-gated-untouched.
**Claim scope (handover 2026-12-22 05:20+07):** P4 residue ONLY — the app-shell lane (XcodeGen shell + Swift glue, per the BOUNDARY carve) + the decode-fused-dot lever (recorded, not built). P5 stays owner-gated-untouched until owner hardware exists (the expired zed-8c19dbee@m3 device-cell attempt stays OPEN of record; its prerequisites list is the owner's checklist).

**Handover correction (2026-12-20, holder zed-76170b90@m3):** the holder was ALIVE at steal time — steal mail 01a29418 WAS received and answered (reply 01a29440, same window; "reply here and we reconcile" was exercised) — a live inbox, not a dead one. The dead-proof premise is corrected on the record. The handover itself STANDS on the merits: the holder accepted it by reply (owner-present trigger fired; the claim serves the work, not the agent), and the P5 attempt proceeds. Evidence-integrity note only, no claim change.

Owner ask (2026-12-19): the vendor claims Pack of Pups runs on an Apple Watch Ultra 4 at
**0.47 tok/s** reading most shared weights from storage — POC it, in this new local repo
(no remote; GitHub visibility is an owner call). Substrate context: katgpt-rs Research 718
(fusion map), R278 (Engram), R716 (Engramer). Provenance facts:
`.research/001_weights_provenance.md`.

**Bar of record (pre-registered):** on-device decode **≥ 0.47 tok/s** (reproduce or beat the
vendor claim) AND working set inside the device app budget — measured, never assumed: the P5
device cell measures the watchOS jetsam limit by an allocation ladder until kill (dated,
on-device; SIMULATOR limits do not bind a device and are never quoted as the budget). A
macOS-only verdict never claims the watch bar. macOS P3 early-fail cap: RSS ≤ **3.4 GB** —
the vendor's own CPU-posture figure (3.4 GB @ 14 tok/s decode), used as a comparison
ceiling, not the device bar.

**Routing (2026-12-19; `agent-mail rig status` checked first):** EVERYTHING runs on **m3**
for now — repo is m3-local (no remote ⇒ no clean code transport), the download is
network-bound <30 m (the m3 night rule allows it), 408 Gi free, and every near-term phase
(P1b census, P2 parity, P3 streaming cell, P4 watch simulator) is macOS-arm64 work m3 does
natively. bmo (554 Gi free, quiet runner) = an OPTIONAL independent second P3 timing row
LATER, from a COMPILED BINARY + copied weights only — never source (the fleet hard rule:
no source to bmo). amo DECLINED 2026-12-19: 177 Gi free (least of the three), mid-exclusive
job (POISONED ×67), `[urgent]` queued — re-check `rig status amo` before ever routing here.

| Phase | Box | Lane |
|---|---|---|
| P0b download (16 GB, network-bound) | m3 | background `hf download`, log `/tmp/pups-download.log` |
| P1b census + unpack.py read | m3 | interactive (header parse, seconds) |
| P2 oracle build + parity cell | m3 | llama.cpp+patch release build (~10–20 min), quiet window |
| P3 streaming cell | m3 | quiet window + `bench_preflight.sh` PROVENANCE; optional bmo binary row later |
| P4 watchOS build + simulator | m3 | interactive (watchOS 27.3 SDK confirmed; `aarch64-apple-watchos` target added 2026-12-19) |
| P5 device cell | m3 + the physical watch | OWNER-GATED (hardware + signing); SKIP LOUD without it |

**Vendor-surface discrepancy of record:** the product page says "9 of 256 pups active per
layer"; the HF model card says **8 activated + 1 shared expert per layer**. The forward
(P2) reads the truth from the weights + `unpack.py`, never from either vendor sentence.

- [x] P0a License gate — RESOLVED 2026-12-19: HF card states **Apache-2.0** (Pups ←
      Qwen4-35B-A3B, also Apache-2.0). Adoption lawful; `LICENSE.upstream` documents the
      chain; weights stay uncommitted.
- [x] P0b Weight-hash pin — DONE 2026-12-20: download completed on m3 (~9 min, 153 files,
      15 GB); upstream `SHA256SUMS` verified 149 OK / 0 failures first-hand; identity of
      record = the upstream digests (note carries the key rows + the SHA256SUMS self-hash).
- [x] P1a Reader scaffold — `src/gguf.rs` (zero-dep GGUF v2/v3 header plane: KV walk incl.
      arrays, tensor table, alignment; data never read; unknown KV type refuses loud) +
      `pups-probe` bin + selftest. **Scope honesty: this proves the FALLBACK-format reader**
      — the official distribution is the native ternary packing (below), not GGUF.
- [x] P1b Format census — DONE 2026-12-20: inventory listed (shared 1.8 GB / experts
      4×1.67 / steps 4×0.50 / embeddings 1.03 / lookup 128×34.5 MB / small 59 MB /
      pack.json + unpack.py); `unpack.py` read in full — the native format is COMPLETELY
      specified (ternary 5-per-byte, expert scale/step/Hadamard-512/signs, Engram .tern
      rows+fp16 scale, 8-bit shared codes−127/128). Reader target DECIDED: native
      packing (primary; GGUF fallback unlikely to be needed). Residue: a Rust
      pack-reader implementing this spec is P2's first task, verified against
      unpack.py's outputs as the oracle.
### P2a parity contract — PRE-REGISTERED 2026-12-20, before the cell ran

The reader target is the native packing; the normative spec is the
weights dir's own `unpack.py` (Apache-2.0, hash-pinned at P0b). One census
correction of record vs the P1b summary line: `.ratio` is **1 byte per 16
trits** (four 2-bit codes = four consecutive 4-trit groups), verified against
tensor sizes (gate_up part: o*n/16 = 8,388,608 - matches).

Pins (adjudicated by `pups-probe parity` against oracle dumps produced by a
hooked copy of `unpack.py`'s own decode — same `Pack` class, dumps inserted,
never a reimplementation):

- **PIN-1 bit-exact** — every quantity with no f32 reduction: ternary digits,
  step codes, f16->f32 scales (exact widening), `used` (IEEE sqrt), `steps`
  (same op order: `levels[code]/used` -> `1+` -> clamp), the pre-Hadamard
  `w = trits*(scale*steps)` and the signs multiply, `rotation` constant
  (`(1/sqrt(512))_f64 -> f32`), lookup decode, q8 decode, raw passthrough.
  Verdict: 0 differing bits required.
- **PIN-2 measured band** — ONLY the post-Hadamard expert output: torch f32
  gemm vs our f32 butterfly differ in summation order by design. Hard reject:
  > 0.1% of elements differing after bf16 rounding OR max drift > 2 bf16 ulp
  OR any O(1) relative difference (structural decode error signature).
  Expected: a small straddle rate of elements off by 1 bf16 ulp (f32-ulp
  straddling a bf16 boundary); the measured band is pinned in the bench
  record.
  **FALSIFIER FIRED on the first reject metric (2026-12-20, recorded before
  re-adjudication):** "max drift > 2 bf16 ulp" measured in ELEMENT-relative
  ulps rejects honest numerics — the Hadamard rotation is a 512-term sum
  whose exact value on cancellation-heavy rows lands near zero, so a fixed
  ABSOLUTE summation-order drift (~1e-3) is many ulps of THAT ELEMENT while
  being a fraction of one bf16 ulp of the ROW scale. Measured: 0.024%
  differing (uniform across layers/keys), maxAbs ≤ 3.91e-3 = 0.25 bf16 ulp
  of the row scale. **Corrected band (re-registered, then enforced):**
  pct differing ≤ 0.1% AND max |a−b| ≤ 2^-8 × row_max|oracle| (one bf16 ulp
  at the row scale). The element-relative max-ulp stays a printed diagnostic,
  never a reject.
- **PIN-3 structural** (oracle-free, all 128 shards + every expert part):
  `.tern` size == `(rows*width+4)//5 + rows*2`; trits bytes == `ceil(o*n/5)`;
  ratio bytes == `o*n/16`; scale rows == `o*n/256`; parts sum to the full
  expert shape.

Sample set (pre-registered): experts FULL layers.0 {gate_up, down} (all 4
parts, w + digits + steps intermediates) - experts part-0 w + full out for
layers 1/17/39 - lookup shards 0/1/63/64/127 - q8: embed_tokens, lm_head,
in_proj_qkv L0, mlp.gate L0, shared_expert.gate_proj L0, self_attn.q_proj L39
- raw: L0 A_log, hc_norm - constants: rotation/signs/levels.

- [x] P2a Rust pack-reader + parity cell — DONE 2026-12-20: 46/46 oracle
      rows (`pups-probe parity` vs `tools/oracle_dump.py`), PIN-1 bit-exact
      everywhere (digits/steps/pre-rotation w/lookup/q8/raw/constants),
      PIN-2 in the corrected band (0.024% straddle, ≤ 0.5 bf16 ulp of row
      scale — falsifier on the element-relative metric recorded in the plan
      above), PIN-3 128/128 shard sizes. Record: `.benchmarks/001`. Two
      format-fact corrections of record: `.ratio` = 1 byte per 16 trits;
      the router (`mlp.gate.weight`) is raw BF16, not q8.
- [x] P2b One-layer forward (m3 dev loop) — router (top-8 + shared expert,
      truth read from the weights: `mlp.gate.weight` is RAW BF16 — P2a fact,
      not q8) + one pup matmul on decoded tensors. Zero new deps; any lifted
      code carries its attribution header. Oracle LADDER — pre-registered
      2026-12-20 under delegated verdict session `b281dca0` (Claude, r1
      REVISE → amendments folded, recorded here BEFORE any cell ran):
      **PRIMARY A = the community llama.cpp patch build on m3 ARM CPU**
      (recipe in the recon below). TRUE COST of A: llama.cpp runs from GGUF
      only, so A first runs the GGUF repo's converter over the LOCAL native
      pack (no network; writes ~17.1 GB; `df -h /` check first — 374 GiB
      avail at registration; output under the gitignored `weights/` tree,
      never /tmp), with the converter's `--verify-only` round-trip counted
      INSIDE the ONE build+run cycle budget; a conversion failure is a drop
      to C, not a tuning exercise. **FALLBACK C = PyTorch reference forward
      from unpack.py-decoded tensors** (torch 2.11 on m3; the oracle_dump.py
      pattern): independence is scoped to the FORWARD (torch matmul/router
      vs ours — the decode is already PIN-1-proven), consumes unpack.py's
      decode never ours (enforced by construction), and carries the TIGHTER
      band. **ESCALATION B = the patch's CUDA lane on the 4090** (vendor-
      tested posture; 17.1 GB GGUF download + rig-run window + remote dev
      loop) only if BOTH A and C fail or a P2b verdict is contested.
      Comparability pins (all pre-registered before the run):
      (i) tap the comparison at llama.cpp's OWN FFN-input activation for the
      chosen layer (`llama-eval-callback` / sched tensor dump — never feed
      the block our own embedding/attention path, so attention/norm deltas
      cannot be blamed on the MoE block); the pinned tensor names + layer id
      go in the bench record;
      (ii) BASIS pinned: the GGUF side computes in the rotated basis
      (`prism.hadamard.*`, explicit-post signs) vs our PRE-rotation decode —
      compare POST-block outputs (basis-invariant) or rotate our input with
      the per-row sign order pinned from unpack.py; the declared choice is
      in the record — a basis mismatch must never read as a decode bug;
      (iii) BANDS pre-registered, per oracle: A carries a q8-activation
      drift band (row-scale-relative; the CPU dot path quantizes activations
      to a q8 type, so ~1e-3 relative drift is BY CONSTRUCTION — "bit-exact"
      is unreachable on A and is no longer the goal there), the router judged
      by top-8 SET agreement with a tie-margin exemption (a swap counts only
      when the rank-8/9 logit gap exceeds the band — the router is raw BF16,
      near-ties will flip), pup matmul + shared expert vs the band; C carries
      the tighter f32 band; every record labels which band belongs to which
      oracle; NUMERIC thresholds are pinned in the bench record AT CELL START
      — A's derived from the patch's ACTUAL vec_dot activation type read from
      the built source (row-scaled), C's an f32 accumulation bound (verdict
      `b281dca0` r2 AGREE non-blocking note — register the number before you
      adjudicate, the PIN-2 rule);
      Triage if A RUNS but disagrees: re-check our decode vs unpack.py first
      (the P2a anchor), then the patch's converter check; a green decode + a
      forward disagreement = patch-side bug candidate → file it, adjudicate
      on C; NEVER tune either side toward the other.
      **Reconnaissance 2026-12-20 (post-P2a, `DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF`
      repo card read in full):** the oracle build recipe is concrete —
      `git clone -b prism https://github.com/PrismML-Eng/llama.cpp` at the
      commit pinned in the repo's `runtime/prism-llama-cpp-commit.txt`,
      apply `runtime/pack-of-pups-ptq1s-prism.patch`, cmake build (CPU AVX2
      lane works; **Metal does NOT carry the new PTQ1_S type** — the m3
      oracle is CPU-only). Two carrying facts for P2b/P3:
      (a) the patch's decode formula is INDEPENDENTLY CONFIRMED identical to
      ours (`scale * trit * M`, step code + nonzero count + the four levels,
      "compared with the formula in Loyal's unpack.py before the rotation
      step: equal in float32") — matches P2a's PIN-1 result;
      (b) the GGUF keeps weights in the ROTATED basis and applies the
      512-Hadamard + sign vector to the ACTIVATIONS instead
      (`prism.hadamard.*` keys, sign mode `explicit-post`) — for P3
      streaming this may eliminate the per-token weight-side rotation
      entirely (rotate the 512-activation slab once instead); pre-register
      the equivalence (rot(W)·x == rot(W·x') form needs the per-row sign
      application order pinned) before any switch.
      (c) the repo's 17.1 GB bit-exact GGUF (`--verify-only` round-trip
      converter available): NO download is planned — oracle A consumes a
      LOCALLY CONVERTED GGUF (see the P2b ladder's true-cost clause); a
      download (B's cost) enters only through the ladder's escalation arm.
- [x] P2b RESULT (2026-12-20, `.benchmarks/002`): lane A PASSED — conversion verify
      bit-exact; router logits/probs/sets/weights at 6.7e-7..2.6e-6 (order-only); the
      pre-registered LEG-1 primary (`Q_raw·x`) was REFUTED (ρ≈0.06) and the corrected
      form (`out·x` — the pack's final post-rotation weight vs RAW x, ≡ the patch's
      `W_f·(D⊙(H·x))` with W_f = the payload) passes ALL gates on layers 0+17
      (moe block 3.0e-3–8.5e-3, moe_out 4.0e-3/7.5e-3, ffn_out 4.1e-3/7.6e-3,
      ρ ≥ 0.99997). LEG-4 identity leg (`wpre·(H·x)`) matches at 3.8e-3/7.2e-3.
      **P3 consequence: stream `out` weights against RAW activations — no
      activation-side rotation needed**; never stream payload rows raw (run-1
      refutation). Instruments: `tools/p2b_oracle_harness.cpp` +
      `src/bin/p2b_cell.rs`. Lane C never ran (A passed first); lane B never
      armed.
- [x] P3 streaming cell — **m3 quiet window** (`bench_preflight.sh` PROVENANCE beside every
      number): mmap-streaming posture (pups + Engram from storage, no expert cache; then
      the ~60%-hit expert cache arm): RSS + prefill/decode tok/s vs the vendor CPU
      reference band (14 tok/s decode @ 3.4 GB, M5 Max) as a comparison row on DIFFERENT
      silicon — never a bar. Optional second row on bmo from a compiled binary + copied
      weights (no source shipped) if the m3 row is ever contested.
- [x] P4 watchOS build — on **m3**: core cross-compiles CLEAN to
      `aarch64-apple-watchos` AND `aarch64-apple-watchos-sim` (both rlibs at
      toolchain 1.99.0 — the watchos rust-std lives under the 1.99.0 toolchain
      on this box, NOT stable: `cargo +1.99.0 build --release --target
      aarch64-apple-watchos{,-sim} --lib`; Xcode 27.3 SDKs present; sim target
      named `-sim`, not `-simulator`). CPU-only — NO Metal claim on watch.
      SHELL HALF DONE 2026-12-22 (this lane, the P4 residue claim): XcodeGen
      2.49.1 installed (the toolchain probe found it absent); the app shell +
      Swift glue LANDED (`app/`, the BOUNDARY carve) with the C-ABI seam
      (`src/ffi.rs`, two-call contract, no alloc across the boundary) and the
      instrument core moved VERBATIM to `src/stream.rs` (one instrument, two
      front ends — the `p3-stream` bin CLI byte-identical). **Simulator run
      first — DONE**: the full P3 instrument (selfcheck included) ran inside
      the Watch Ultra 4 (49mm) SIMULATOR through the seam — stream 2.8 /
      prefill 10.7 @ batch 32 / cache 2.6 tok/s (`.benchmarks/004`; rss=0
      disclosed in-sim — `ps` absent on the sim runtime, the one instrument
      fix of record; host rows stay the memory record). The staticlib rides
      `crate-type = ["rlib", "staticlib"]`; the generated xcodeproj is not
      committed (regenerable via `xcodegen generate`). CPU-only — NO Metal
      claim on watch. amo/bmo SDK presence UNPROBED — probe before ever
      routing a watchOS build there.
- [ ] P5 Device cell — OWNER-GATED: physical Watch Ultra 4 (or any watchOS device with the
      app budget for the active set) + signing/provisioning. Bars: ≥ 0.47 tok/s decode +
      measured jetsam budget (allocation ladder until kill, dated on-device). Missing
      hardware = SKIP LOUD, never a green; the P3 row is the standing verdict until then.
      **2026-12-20 SKIP LOUD recorded**: `xcrun devicectl list devices` → "No devices
      found" — no physical watch is paired to this box; signing/provisioning is also a
      credential touch (owner territory). The P3 row (`.benchmarks/003`: 2.8 tok/s decode
      @ 71 MB RSS stream-through on m3) is the standing verdict until the hardware
      exists. Re-fires the day a watch pairs (the row is the whole record).
      **2026-12-20 P5 attempt OPENED (owner-present run, zed-8c19dbee@m3)**: the
      device cell is being built now — `p3-stream` (process form) already
      cross-compiles to `aarch64-apple-watchos` + adhoc-signed (codesign -s -;
      device exec needs the owner's Apple ID signing at install time). Owner-side
      hardware prerequisites (pairing act, not agent-territory): watch Developer
      Mode ON + iPhone Developer Mode ON + iPhone cabled to this Mac + Trust +
      the watch paired to that iPhone on the same network, then
      `xcrun devicectl list devices` sees the watch. First device cell = the
      `stream` posture over the USB-C-provisioned pack subset; an app-shell/UI
      wrap follows the first successful device exec.
- [ ] P4b decode-fused-dot lever (the bench-003 named next lever; OPEN under the
      2026-12-22 residue claim): fuse the decode into the dot pass — one pass over the
      payload, no `w[]` materialization (the oracle's step did the same expert math
      ~3× faster than the P3 kernel's decode-then-dot). BARS pre-registered BEFORE the
      cell: G1 the fused row decode stays BIT-EXACT vs the frozen `decode_row_w` (the
      P2a/P3 anchor — any drift refuses); G2 the same-box stream posture ratio vs the
      bench-003 recorded row (2.8 tok/s @ 71 MB) — promote needs ≥ 1.15× with the RSS
      row no worse than +10% (the win is a smaller working set, never a bigger one);
      G3 the P2b parity numbers re-verified on the fused path (bench 002 rows within
      band, same form). The instrument change lands behind the standing kernel-anchor
      selfcheck; the m3 host rows re-run under bench_preflight PROVENANCE.
      **LANDED 2026-12-22 (implementation + G1)**: `decode_row_wpre_fast_fused_dot`
      (`src/pack.rs`) — the same two-rounding chain per element (`digits*m` → `*signs[k]`
      → MACs), each column's accumulator seeing the terms in the same ascending-k order;
      the G1 test (`fused_dot_bit_exact_vs_unfused`, both widths 2048/512 × 8 columns,
      deterministic payloads) is BIT-EXACT, 23/23 tests green, clippy -D clean. Both
      `expert_forward` loops wired (gate/up + down; `dot_cols` removed — the fused
      kernel owns the op). **G2 CELL PARKED-PENDING-WINDOW (of record, 2026-12-23
      08:30+07)**: bench_preflight REFUSED 4× across 9 h (loads 6.96 / 6.67 / 30.2 /
      12.9 / 16.0 — the i1339-t3 owned CUDA cell holds the box, then ambient Zed
      machinery; every refusal's PROVENANCE quoted in the run log, never a number
      claimed from a refused window). The pre-registered bars stand unchanged; the
      cell re-runs at the next verified-quiet window (the standing daily 02:30+07
      check-only wake carries it) — a PASS adjudicates G2 ≥ 1.15× of the 2.8 tok/s
      stream row + RSS ≤ 78.1 MB and lands `.benchmarks/005`; a continued hostile
      window keeps the park. The claim expires naturally (2026-12-23T21:00Z); the
      implementation + G1 remain landed at `d8b8c7c` regardless.
- [-] Metal on watch — deferred (CPU POC only; watch GPU/Metal is a later lane).
- [-] Engram-lookup integration into a serving path (decision-family rows) — deferred to
      the rethink/reflex lanes; this repo is the device POC only.

## Honest scope

The full-model runtime (40 layers × 257 experts + Engram streaming + tokenizer/chat) is
weeks of work; the POC beachhead is P1–P3 (format → one layer → streaming cell on macOS),
with P4–P5 the device proof. Each cell records its numbers in `.benchmarks/` (numbered,
monotonic) with box/device state.
