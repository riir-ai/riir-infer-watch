# Research 001 — Pack of Pups weights provenance (this repo's P0 record)

**Status:** License RESOLVED (Apache-2.0). File hashes pending download (plan 001 P0b).

Fetched 2026-12-19 from <https://huggingface.co/LoyalAI/Pack-of-Pups> (the HF model card —
the authoritative surface; the loyal.ai/packofpups product page is marketing).

## License (the R718 blocking gate — CLOSED)

> License: **apache-2.0**
> "Pack of Pups is licensed under the Apache License 2.0. It is built on **Qwen4-35B-A3B**
> by the Qwen team, also under Apache 2.0. We changed the weights and left out the vision parts."

Adoption lawful for this repo (reading + linking, never redistributing — `weights/`
gitignored). katgpt-rs Research 718 named this gate as the weakest point; this row closes it.

## Card facts (deltas vs the product page)

| Fact | HF card | Product page (loyal.ai/packofpups) |
|---|---|---|
| Active experts/layer | **8 activated + 1 shared expert** ("the router in each layer activates 8 pups"; "Each layer also has one shared expert that works on every token") | "9 of 256 pups active" — no shared-expert mention |
| Weights size | **11.6 GB** (pups 8.71 + attention/shared 2.92) | "16.05 GB the whole model" (incl. Engram 4.42 + tokenizer) |
| Active params | ~3B of 35B per token | same |
| Runtime path | `unpack.py` → bf16 folder → **vLLM** (`Qwen4ExpForConditionalGeneration` arch override) | their own runtime; GGUF repack + llama.cpp patch (community) |
| Revision | "updates 22 attention projections to address refusals on factual history questions" (the factuality checkpoint; benchmarks NOT rerun — still first-checkpoint numbers) | same scores |

The **9-vs-8+shared** discrepancy is of record: the forward (plan 001 P2) reads the truth
from the weights + `unpack.py`, never from either vendor sentence. The arithmetic sanity
note: 32.2B/(256×40) ≈ 3.14M params/pup; 9 experts × 40 layers × 3.14M ≈ 1.13B ≠ 3B —
so the shared expert is plausibly much larger than a routed pup (or the "3B" is rounded
across a different counting); the P2 read settles it.

## Format

- Native distribution: custom ternary packing + **`unpack.py`** in the HF repo (native →
  standard bf16 for vLLM). `unpack.py` is the de-facto spec of the native packing — read it
  at P1b before choosing the reader target.
- Community: `DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF` — claimed bit-exact GGUF repack +
  llama.cpp patch (PTQ1_S ternary format). Fallback only; our parity oracle is a patched
  llama.cpp build, and hashes of whatever we use are pinned here at P0b.

## File inventory + hashes (P0b — fill after download)

Pending `hf download LoyalAI/Pack-of-Pups --local-dir weights/Pack-of-Pups`
(16.05 GB total; disk had 408 Gi free at scaffold time). sha256 each file into the table
below; the hash row is the identity of record for every later cell.

| file | bytes | sha256 |
|---|---|---|
| (pending) | | |
