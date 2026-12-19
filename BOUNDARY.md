# BOUNDARY.md — riir-infer-watch

**Domain test:** is this **on-device (Apple Watch / edge-class) streaming inference for
ternary-MoE + lookup-memory models** — the Pack-of-Pups-on-Watch POC surface (format readers,
mmap-streaming forwards, watchOS app-shell glue, memory/throughput cells)? NO → it belongs in
another repo; file there.

Born 2026-12-19 (local repo, no remote yet — GitHub visibility is an owner call). Owner ask:
the vendor claims Pack of Pups runs on an Apple Watch Ultra 4 at 0.47 tok/s reading most
shared weights from storage — POC it. Fusion map + substrate context:
`../katgpt-rs/.research/718_Pack_of_Pups_Ternary_MoE_Engram_Validation.md`.

## Owns

- The watch/edge streaming-inference POC: weight-format readers (GGUF/native ternary packing
  probe), mmap-streaming forward experiments, the watchOS app-shell glue, and the device
  memory/throughput cells (`.benchmarks/`).
- Its own fixtures, plans, research records (`.plans/`, `.research/`).

## Does not own (correct home)

- **The base inference substrate** (kernels, loaders, quant formats) → `../riir-infer`
  (consume, never fork; reference-port style like `pixel-omni-rs` — lifted code is credited).
- **The model itself** → upstream `LoyalAI/Pack-of-Pups` (Apache-2.0, verified on the HF card
  2026-12-19). Weights are NEVER committed — `weights/` is gitignored and re-downloadable
  (`hf download LoyalAI/Pack-of-Pups --local-dir weights/Pack-of-Pups`).
- **Decision serving** (ESC lanes, seating) → `../riir-rethink` / `../riir-instinct`.
- **Distillation of the hybrid** → `../katgpt-rs/.research/` (R718/R278/R716).
- **Training** → `../riir-train`.

## May depend on

| Crate | Scope |
|---|---|
| Rust standard library | the ``std``-only core (the manifest carries no ``[dependencies]`` rows) |

No sibling cargo deps, ever — leaf law, reference-port style (lifted code is credited,
never forked by path dep). Swift glue is carved to the watchOS app shell only (plan 001
P4) — no Swift in the Rust core; the shell is host plumbing, not substrate.

## Inherited boundaries

None — a standalone workspace root with its own ``.plans/``/``.research/`` highwaters (fresh
at 001). Weights license: Apache-2.0 (upstream ``LICENSE.upstream`` documents the chain:
Pups Apache-2.0 ← Qwen4-35B-A3B Apache-2.0); any code lifted from the upstream
``unpack.py`` or the community llama.cpp patch carries its Apache-2.0 attribution here,
never upstream edits.

## Drift ledger

None.
