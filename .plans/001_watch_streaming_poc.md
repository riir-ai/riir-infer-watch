# Plan 001 — riir-infer-watch: Pack of Pups on-device streaming POC

**Status:** OPEN — P0a RESOLVED; P0b DONE (149/149 SHA256SUMS verified 2026-12-20); P1a proven (4/4 tests); P1b core DONE (pack.json + unpack.py decoded, reader target = native packing); P2–P5 open.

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
- [ ] P2 One-layer forward (m3 dev loop) — ternary dequant + router (top-8 + shared expert
      per the card's own wording, verified against the weights) + one pup matmul. Oracle:
      the community llama.cpp patch build on m3; parity tolerance PINNED before the cell
      (bit-exact goal, documented drift band fallback). Zero new deps; any lifted code
      carries its attribution header.
- [ ] P3 streaming cell — **m3 quiet window** (`bench_preflight.sh` PROVENANCE beside every
      number): mmap-streaming posture (pups + Engram from storage, no expert cache; then
      the ~60%-hit expert cache arm): RSS + prefill/decode tok/s vs the vendor CPU
      reference band (14 tok/s decode @ 3.4 GB, M5 Max) as a comparison row on DIFFERENT
      silicon — never a bar. Optional second row on bmo from a compiled binary + copied
      weights (no source shipped) if the m3 row is ever contested.
- [ ] P4 watchOS build — on **m3** (watchOS 27.3 SDK + simulator confirmed): core
      cross-compiles to `aarch64-apple-watchos`; XcodeGen app shell wrapping the lib (Swift
      glue is the shell's job per BOUNDARY.md); simulator run first. CPU-only — NO Metal
      claim on watch. amo/bmo SDK presence UNPROBED — probe before ever routing a watchOS
      build there.
- [ ] P5 Device cell — OWNER-GATED: physical Watch Ultra 4 (or any watchOS device with the
      app budget for the active set) + signing/provisioning. Bars: ≥ 0.47 tok/s decode +
      measured jetsam budget (allocation ladder until kill, dated on-device). Missing
      hardware = SKIP LOUD, never a green; the P3 row is the standing verdict until then.
- [-] Metal on watch — deferred (CPU POC only; watch GPU/Metal is a later lane).
- [-] Engram-lookup integration into a serving path (decision-family rows) — deferred to
      the rethink/reflex lanes; this repo is the device POC only.

## Honest scope

The full-model runtime (40 layers × 257 experts + Engram streaming + tokenizer/chat) is
weeks of work; the POC beachhead is P1–P3 (format → one layer → streaming cell on macOS),
with P4–P5 the device proof. Each cell records its numbers in `.benchmarks/` (numbered,
monotonic) with box/device state.
