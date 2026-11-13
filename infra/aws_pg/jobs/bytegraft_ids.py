"""BYTEGRAFT J0a `ids` (studies/bytegraft/SPEC.md §7), about 0.25 instance-h on r7i.xlarge, no GPU.

    python -m infra.aws_pg.jobs.bytegraft_ids --out /work/out

G-BODY: S's body against O's, 176 tensors, both F32, plain hash. Label `BODY=O`, or `BODY=NEAR` with the tensor list. The identity pair
(S against S) must match, and the registered failing input (O with two layers swapped) must not.
Then per-tensor Δ = F − S: norm, cosine with −S, rank sketch, weight-decay fit c in Δ = −cS + rest. Per-neuron ‖Δ(n)‖ on the body. Low
16 bits of each model's values, to name its master dtype: a BF16 master cast to F32 has zero low bits everywhere.

Reads safetensors shards straight from the pinned snapshots, one tensor at a time, so no model code runs and no pickle is opened.
`metrics.json` is written after each step, and each step raises on failure. `tensors.jsonl` is written inside its loop.
Fail loud: no try/except, no fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import torch
from safetensors import safe_open

from infra.pg import bytegraft_models as M

SKETCH_RANK, SKETCH_OVER = 32, 8
N_LAYERS = 16
BF16_LOW, F32_LOW = 0.999, 0.01   # share of entries with zero low bits: at or above reads BF16, at or below reads F32


class Weights:
    """One snapshot's tensors by name, through its shard index or its single file."""

    def __init__(self, path):
        path = pathlib.Path(path)
        index = path / "model.safetensors.index.json"
        if index.exists():
            self.files = {k: path / v for k, v in json.loads(index.read_text())["weight_map"].items()}
        else:
            single = path / "model.safetensors"
            with safe_open(single, framework="pt") as f:
                self.files = {k: single for k in f.keys()}
        self.keys = sorted(self.files)

    def info(self, name: str) -> tuple:
        with safe_open(self.files[name], framework="pt") as f:
            s = f.get_slice(name)
            return s.get_dtype().upper(), tuple(s.get_shape())

    def get(self, name: str) -> torch.Tensor:
        with safe_open(self.files[name], framework="pt") as f:
            return f.get_tensor(name)


def body_keys(keys: list) -> list:
    return [k for k in keys if k.startswith("model.layers.")]


def swapped_name(name: str, a: int, b: int) -> str:
    """The failing input of G-BODY: read layer a under layer b's name, and the reverse."""
    for x, y in ((a, b), (b, a)):
        prefix = f"model.layers.{x}."
        if name.startswith(prefix):
            return f"model.layers.{y}." + name[len(prefix):]
    return name


def body_hashes(w: Weights, keys: list, rename=lambda k: k) -> dict:
    return {k: hashlib.sha256(w.get(rename(k)).numpy().tobytes()).hexdigest() for k in keys}


def body_label(a: dict, b: dict) -> dict:
    diff = sorted(k for k in a if a[k] != b[k])
    return {"label": "BODY=O" if not diff else "BODY=NEAR", "tensors_differ": diff}


def step_keys(s: Weights, f: Weights, o: Weights, n_keys: int, n_body: int) -> dict:
    assert len(s.keys) == n_keys and s.keys == f.keys, f"S {len(s.keys)} keys, F {len(f.keys)}, or the names differ"
    bs, bo = body_keys(s.keys), body_keys(o.keys)
    assert len(bs) == n_body and bs == bo, f"body keys: S {len(bs)}, O {len(bo)}, or the names differ"
    for k in s.keys:
        assert s.info(k) == f.info(k), k
    for k in bs:
        assert s.info(k) == o.info(k), k
        assert s.info(k)[0] == "F32", (k, s.info(k))
    return {"n_keys": len(s.keys), "n_body": len(bs), "dtypes_s": sorted({s.info(k)[0] for k in s.keys}),
            "dtypes_o": sorted({o.info(k)[0] for k in o.keys})}


def step_body(s: Weights, o: Weights, out: pathlib.Path) -> dict:
    keys = body_keys(s.keys)
    hs, ho = body_hashes(s, keys), body_hashes(o, keys)
    identity = body_label(hs, body_hashes(s, keys))
    assert identity["label"] == "BODY=O", "identity pair: S's body does not match itself"
    swapped = body_label(hs, body_hashes(o, keys, lambda k: swapped_name(k, 0, 1)))
    assert swapped["label"] != "BODY=O", "failing input: O with layers 0 and 1 swapped matches S"
    result = body_label(hs, ho)
    distance = {}
    for k in result["tensors_differ"]:
        a, b = s.get(k).double(), o.get(k).double()
        distance[k] = float((a - b).norm() / b.norm())
    (out / "body_hashes.json").write_text(json.dumps({"S": hs, "O": ho}, indent=0, sort_keys=True))
    return {**result, "relative_distance": distance, "identity": identity["label"], "failing_input_tensors": len(swapped["tensors_differ"])}


def rank_sketch(d: torch.Tensor) -> dict:
    """Randomized range finder, F32: top singular values, energy in the top 32, stable rank."""
    k = min(SKETCH_RANK + SKETCH_OVER, min(d.shape))
    gen = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(d @ torch.randn(d.shape[1], k, generator=gen))
    sv = torch.linalg.svdvals(q.T @ d).double()
    total = float((d.double() ** 2).sum())
    return {"top": sv[:8].tolist(), "energy_32": float((sv[:SKETCH_RANK] ** 2).sum() / total) if total else 0.0,
            "stable_rank": total / float(sv[0] ** 2) if total else 0.0}


def tensor_row(name: str, s: torch.Tensor, f: torch.Tensor) -> dict:
    d64, s64 = (f.double() - s.double()), s.double()
    s2, d2, dot = float((s64 * s64).sum()), float((d64 * d64).sum()), float((d64 * s64).sum())
    c = -dot / s2 if s2 else 0.0
    rest = float(((d64 + c * s64) ** 2).sum()) ** 0.5
    row = {"tensor": name, "part": M.part_of(name), "shape": list(s.shape), "norm_delta": d2 ** 0.5, "norm_s": s2 ** 0.5,
           "cos_neg_s": -dot / (d2 * s2) ** 0.5 if d2 and s2 else 0.0, "decay_c": c, "rest_norm": rest,
           "changed": int((f != s).sum())}
    if s.ndim == 2 and min(s.shape) > 1:
        row["rank"] = rank_sketch(f.float() - s.float())
    return row


def step_delta(s: Weights, f: Weights, out: pathlib.Path) -> dict:
    total, changed = 0.0, 0
    with open(out / "tensors.jsonl", "w") as log:
        for name in s.keys:
            row = tensor_row(name, s.get(name), f.get(name))
            log.write(json.dumps(row) + "\n")
            log.flush()
            total += row["norm_delta"] ** 2
            changed += row["changed"]
    return {"norm_delta": total ** 0.5, "changed_entries": changed, "file": "tensors.jsonl"}


def step_neurons(s: Weights, f: Weights, out: pathlib.Path, n_layers: int) -> dict:
    """Per-neuron ‖Δ(n)‖: row n of gate_proj and up_proj, column n of down_proj."""
    norms = []
    for layer in range(n_layers):
        name = f"model.layers.{layer}.mlp.%s.weight"
        total = None
        for part, dim in (("gate_proj", 1), ("up_proj", 1), ("down_proj", 0)):
            d = f.get(name % part).double() - s.get(name % part).double()
            term = (d * d).sum(dim)
            total = term if total is None else total + term
        norms.append(total.sqrt().numpy())
    norms = np.stack(norms)
    np.savez_compressed(out / "neuron_delta.npz", norms=norms.astype(np.float32))
    return {"shape": list(norms.shape), "median": float(np.median(norms)), "max": float(norms.max()), "file": "neuron_delta.npz"}


def low16_share(t: torch.Tensor) -> tuple:
    bits = t.float().view(-1).numpy().view(np.uint32)
    return int(((bits & 0xFFFF) == 0).sum()), bits.size


def master_dtype(w: Weights) -> dict:
    zero, total = 0, 0
    for name in w.keys:
        z, n = low16_share(w.get(name))
        zero, total = zero + z, total + n
    share = zero / total
    name = "BF16" if share >= BF16_LOW else "F32" if share <= F32_LOW else "MIXED"
    return {"zero_low16_share": share, "master": name}


def step_low16(s: Weights, f: Weights, o: Weights) -> dict:
    return {"S": master_dtype(s), "F": master_dtype(f), "O": master_dtype(o)}


def dump(path: pathlib.Path, m: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1, sort_keys=True))
    tmp.replace(path)


def run(paths: dict, out, n_keys: int = M.N_KEYS_BOLMO, n_body: int = M.N_KEYS_BODY, n_layers: int = N_LAYERS) -> dict:
    """`paths` maps S, F, O to snapshot directories."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s, f, o = Weights(paths["S"]), Weights(paths["F"]), Weights(paths["O"])
    m: dict = {"job": "J0a ids", "paths": {k: str(v) for k, v in paths.items()}, "pins": M.PINS, "steps_done": [], "seconds": {}}
    steps = [("keys", lambda: step_keys(s, f, o, n_keys, n_body)), ("body", lambda: step_body(s, o, out)),
             ("delta", lambda: step_delta(s, f, out)), ("neurons", lambda: step_neurons(s, f, out, n_layers)),
             ("low16", lambda: step_low16(s, f, o))]
    for name, fn in steps:
        t0 = time.time()
        m[name] = fn()
        m["seconds"][name] = time.time() - t0
        m["steps_done"].append(name)
        dump(out / "metrics.json", m)
    m["G_BODY"] = {"passed": True, "label": m["body"]["label"], "tensors": m["body"]["tensors_differ"]}
    dump(out / "metrics.json", m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(args)          # the command, beside the output, first thing
    paths = {"S": M.snapshot_path(M.PINS["stage1_1b"]), "F": M.snapshot_path(M.PINS["final_1b"]), "O": M.snapshot_path(M.PINS["token_1b"])}
    m = run(paths, args.out)
    print(json.dumps(m["G_BODY"]))
    print("BYTEGRAFT_IDS_OK")


if __name__ == "__main__":
    main()
