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

## File inventory + hashes (P0b — PINNED 2026-12-20)

Download DONE 2026-12-20 00:03+07 (background `hf download`, ~9 min wall, 153 files,
15 GB on disk). **Verification: upstream `SHA256SUMS` (149 entries) checked with
`shasum -a 256 -c` — 149 OK / 0 failures first-hand.** The table below carries the
UPSTREAM hashes (our identity of record = upstream's own digest; re-download then
re-verify against this same file). SHA256SUMS itself self-hashed separately.

Key rows (full set lives in `weights/Pack-of-Pups/SHA256SUMS`, itself pinned here):

| file | bytes | sha256 (prefix) |
|---|---|---|
| shared.safetensors | 1,806,824,480 | `69d4546ba406286d…` |
| experts-00001..4-of-00004.safetensors | 4 × 1,673,559,088 | (per-file in SHA256SUMS) |
| expert-steps-00001..4-of-00004.safetensors | 4 × 503,327,032 | (per-file in SHA256SUMS) |
| embeddings.safetensors | 1,033,011,616 | `de95165c49c3a544…` |
| small.safetensors | 58,710,536 | `32a811fded0e6cd4…` |
| lookup/000..127.tern | 128 × 34,500,773 ≈ 4.42 GB | (per-file in SHA256SUMS) |
| pack.json | 229,870 | `048334d6b7a723d9…` |
| unpack.py | (146 lines) | `8564f9b29fb43fe1…` |
| SHA256SUMS | 12,384 | `ba793eeceadd148d…` |

## Format facts (P1b first read — from pack.json + unpack.py, 2026-12-20)

- `pack.json` IS the packing spec: format "pack-of-pups" v2.
- **Ternary codes**: five base-3 digits per byte, lowest first, −1/0/+1 (digit−1).
- **Experts**: trits + scale per 256 + **2-bit step codes per 4**
  (`steps = (1 + levels[code]/√nnz).clamp(0.125, 2.0)`), then a **512-wide Hadamard
  rotation** (h/√512, rotation_block 512 — the same Hadamard-fold family as our Bonsai
  PQ2_0 league lane) and a per-width `signs[n]` sign vector.
- **Engram lookup**: `lookup/NNN.tern`, 128 shards × 34.5 MB, `lookup_shape [1250028, 128]`
  (20.5B entries ≈ 1250028×128×128 = 20.48B ✓): codes at 5/byte then a 16-bit scale per
  row, `codes.float() * scale.clamp_min(1e-8)` — the gate lives model-side (the card's
  `ple.ple_embedding.ngram_embedding` shard naming confirms the PLE/n-gram block).
- **Shared/attention**: 8-bit codes − 127, scale per 128.
- Reader-target decision (P1b): **native packing (primary)** — fully specified by
  pack.json + 146 lines of unpack.py; the GGUF fallback path is unlikely to be needed.
- Vendor arithmetic note: experts ≈ 6.7 GB + steps 2.0 GB + shared 1.8 GB + embeddings
  1.0 GB + lookup 4.4 GB + small/misc ≈ 16 GB ✓ consistent with the card.
