"""Oracle dump harness for the P2a parity cell (plan 001).

Runs the weights dir's own `unpack.py` Pack class (the normative spec,
Apache-2.0, hash-pinned at P0b) and dumps raw bit-exact snapshots of the
decode stages the Rust pack-reader must reproduce. The decode math here is
unpack.py's own — this file only inserts dump hooks around `Pack.expert`
(reimplemented as `dump_expert` calling the SAME pack.* primitives: ternary,
levels, signs, rotation) and reuses `Pack.lookup` / the q8 branch verbatim.

Dump contract (plan 001 P2a pins):
  __digits / __steps      part-0 intermediates          -> PIN-1 bit-exact
  __wpre                  post-signs PRE-rotation f32   -> PIN-1 bit-exact
  __wpost0                part-0 POST-rotation f32      -> band (f32 space)
  __out                   final bf16                    -> band (bf16 space)
  const__* / lookup / q8 / raw                          -> PIN-1 bit-exact

Usage:  python3 tools/oracle_dump.py <weights-dir> <out-dir>
Dumps are regenerable measurement artifacts — never committed. Skips rows
whose dump files already exist, so an interrupted run resumes cheaply.
"""

import json
import sys
from pathlib import Path

WEIGHTS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
if WEIGHTS is None or OUT is None:
    raise SystemExit("usage: oracle_dump.py <weights-dir> <out-dir>")

sys.path.insert(0, str(WEIGHTS))
import torch  # noqa: E402
import unpack as U  # noqa: E402  — the weights dir's own spec file

OUT.mkdir(parents=True, exist_ok=True)
pack = U.Pack(WEIGHTS, "cpu")
print(f"oracle: pack loaded from {WEIGHTS}", flush=True)

# --- pre-registered sample set (plan 001 P2a) -------------------------------
EXPERT_FULL = [
    "model.language_model.layers.0.mlp.experts.gate_up_proj",
    "model.language_model.layers.0.mlp.experts.down_proj",
]
EXPERT_PART0_W = [
    f"model.language_model.layers.{l}.mlp.experts.{p}"
    for l in (1, 17, 39)
    for p in ("gate_up_proj", "down_proj")
]
LOOKUP_SAMPLE = [0, 1, 63, 64, 127]
Q8_SAMPLE = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.39.self_attn.q_proj.weight",
]
RAW_SAMPLE = [
    "model.language_model.layers.0.linear_attn.A_log",
    "model.language_model.hyper_connection_mixer.hc_norm.weight",
    # the ROUTER is raw BF16, not q8 (format fact: full-precision routing —
    # mlp.gate.weight lives in small.safetensors unquantized)
    "model.language_model.layers.0.mlp.gate.weight",
]


def sanitize(key: str) -> str:
    return key.replace(".", "__")


def dump_bits(name: str, tensor) -> Path:
    """Raw little-endian bits of a tensor (dtype carried by the manifest)."""
    path = OUT / f"{name}.bin"
    if path.exists():
        return path
    if tensor.dtype == torch.bfloat16:
        raw = tensor.view(torch.int16).contiguous().numpy().tobytes()
    else:
        raw = tensor.contiguous().numpy().tobytes()
    path.write_bytes(raw)
    return path


def dump_expert(key: str, full_w: bool):
    """unpack.py Pack.expert verbatim, with dump hooks at each stage."""
    out = torch.empty(pack.meta["expert_shapes"][key], dtype=torch.bfloat16)
    rows = out.view(-1, out.shape[-1])
    at = 0
    wpre_parts = [] if full_w else None
    for pi, (part, extra) in enumerate(
        zip(pack.where[key + ".trits"], pack.where[key + ".ratio"], strict=True)
    ):
        o, n = part.get_tensor(key + ".shape").tolist()
        trits_packed = part.get_tensor(key + ".trits")
        if pi == 0 and full_w:
            dump_bits(f"{sanitize(key)}__digits", U.Pack.ternary(trits_packed, o * n))
        trits = U.Pack.ternary(trits_packed.to(pack.device), o * n).view(-1, 4)
        scale = part.get_tensor(key + ".scale").to(pack.device).float().reshape(-1, 1)
        codes = extra.get_tensor(key + ".ratio").to(pack.device).reshape(-1)
        codes = torch.stack([(codes >> (2 * i)) & 3 for i in range(4)], -1).flatten().long()
        used = (trits != 0).sum(1, dtype=torch.int32).float().clamp_min_(1).sqrt()
        steps = (1 + pack.levels[codes] / used).clamp_(0.125, 2.0)
        if pi == 0 and full_w:
            dump_bits(f"{sanitize(key)}__steps", steps.reshape(-1))
        wpre = trits.float() * (scale * steps.view(-1, 64)).reshape(-1, 1)
        wpre = wpre.view(-1, n) * pack.signs[n]
        if full_w:
            wpre_parts.append(wpre.detach().clone())
        if pi == 0:
            dump_bits(f"{sanitize(key)}__wpre0", wpre)
        w = wpre.view(-1, 512) @ pack.rotation
        if pi == 0:
            dump_bits(f"{sanitize(key)}__wpost0", w)
        rows[at : at + o].copy_(w.view(o, n).bfloat16())
        at += o
    if at != rows.shape[0]:
        raise SystemExit(f"{key} is incomplete.")
    if full_w:
        dump_bits(f"{sanitize(key)}__wpre", torch.cat(wpre_parts, 0))
    dump_bits(f"{sanitize(key)}__out", out)
    return out


rows = []


def row(key, kind, mode, file, shape, note=""):
    rows.append(
        {"key": key, "kind": kind, "mode": mode, "file": file.name, "shape": list(shape), "note": note}
    )
    print(f"  dumped {kind:10s} {key} ({file.name}, {list(shape)})", flush=True)


# --- constants (PIN-1) -------------------------------------------------------
print("constants…", flush=True)
p = dump_bits("const__rotation", pack.rotation)
row("(rotation)", "const", "f32", p, list(pack.rotation.shape))
for n, s in sorted(pack.signs.items(), key=lambda kv: int(kv[0])):
    p = dump_bits(f"const__signs{n}", s)
    row(f"(signs[{n}])", "const", "f32", p, list(s.shape))
p = dump_bits("const__levels", pack.levels)
row("(levels)", "const", "f32", p, list(pack.levels.shape))

# --- experts -----------------------------------------------------------------
for key in EXPERT_FULL:
    print(f"expert full {key}…", flush=True)
    out = dump_expert(key, full_w=True)
    shape = pack.meta["expert_shapes"][key]
    n = shape[-1]
    rows_total = shape[0] * shape[1]
    o0 = pack.where[key + ".shape"][0].get_tensor(key + ".shape").tolist()[0]
    row(key, "expert-digits", "i8", OUT / f"{sanitize(key)}__digits.bin", [o0 * n])
    row(key, "expert-steps", "f32", OUT / f"{sanitize(key)}__steps.bin", [o0 * n // 4])
    row(key, "expert-wpre", "f32", OUT / f"{sanitize(key)}__wpre.bin", [rows_total, n])
    row(key, "expert-wpost0", "f32-band", OUT / f"{sanitize(key)}__wpost0.bin", [o0, 512])
    row(key, "expert", "bf16-band", OUT / f"{sanitize(key)}__out.bin", shape)
for key in EXPERT_PART0_W:
    print(f"expert part0 {key}…", flush=True)
    dump_expert(key, full_w=False)
    shape = pack.meta["expert_shapes"][key]
    n = shape[-1]
    o0 = pack.where[key + ".shape"][0].get_tensor(key + ".shape").tolist()[0]
    row(key, "expert-wpre0", "f32", OUT / f"{sanitize(key)}__wpre0.bin", [o0, n])
    row(key, "expert-wpost0", "f32-band", OUT / f"{sanitize(key)}__wpost0.bin", [o0, 512])
    row(key, "expert", "bf16-band", OUT / f"{sanitize(key)}__out.bin", shape)

# --- lookup ------------------------------------------------------------------
for i in LOOKUP_SAMPLE:
    key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
    print(f"lookup shard_{i}…", flush=True)
    t = pack.lookup(key)
    p = dump_bits(f"lookup__shard{i}", t)
    row(key, "lookup", "bits", p, list(t.shape))

# --- q8 ----------------------------------------------------------------------
for key in Q8_SAMPLE:
    print(f"q8 {key}…", flush=True)
    codes = pack.where[key + ".q"][0].get_tensor(key + ".q")
    scale = pack.where[key + ".s"][0].get_tensor(key + ".s").float().clamp_min_(1e-8)
    values = (codes.float().view(scale.numel(), -1) - 127) * scale.view(-1, 1)
    t = values.view(pack.meta["shapes"][key]).bfloat16()
    p = dump_bits(f"q8__{sanitize(key)}", t)
    row(key, "q8", "bits", p, list(t.shape))

# --- raw ---------------------------------------------------------------------
for key in RAW_SAMPLE:
    print(f"raw {key}…", flush=True)
    if key not in pack.where:
        raise SystemExit(f"raw sample {key} not in any packed file — fix the sample list")
    t = pack.where[key][0].get_tensor(key)
    p = dump_bits(f"raw__{sanitize(key)}", t)
    row(key, "raw", "bits", p, list(t.shape))

manifest = {
    "provenance": {
        "weights_dir": str(WEIGHTS),
        "unpack_py": "weights-dir copy, hash-pinned at plan 001 P0b",
        "torch": torch.__version__,
    },
    "rows": rows,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"manifest: {OUT}/manifest.json — {len(rows)} rows", flush=True)
