"""ALWAYSON items (studies/reproductions/alwayson/SPEC_qwen_alwayson.md §2, §4, §5): the loop set and the base-weight hashes, from the released logs.

    python3 studies/reproductions/alwayson/scripts/build_items.py --frozen studies/reproductions/alwayson/sources/frozen_weights_manifest.json \
        --edit-manifest studies/reproductions/alwayson/sources/edit_manifest.json --edit-npz studies/reproductions/alwayson/sources/edit_edit.npz --out studies/reproductions/alwayson/inputs

Sources, all from the logs at commit 4d09ba6d6a7e, each recorded with its sha256:
  frozen_weights_manifest.json  the loop set per block (`selected_neurons`) and `changed_values`. Its sha256 fields are of the edited
                                float32 tensors and are not used.
  edit_manifest.json            per tensor: name, shape, dtype bfloat16, changed_entries, changed_columns, base_sha256 and edited_sha256
                                (sha256 of the bfloat16 bytes, row-major, as apply_edit.py computes them). base_sha256 is the known-weights
                                reference of §5; edited_sha256 is the check of the rebuilt edited tensor.
  edit_edit.npz                 per tensor i: t{i}_idx (int32, flat row-major indices into [hidden, width]) and t{i}_val (uint16, the edited
                                values as bfloat16 bits). The job rebuilds the edited tensor from it (C_dir, §2).
Asserted: 64 selected neurons per block, 19 with index <= 100 per block (§0), changed_values 64 x 1,024; the edit manifest's names and shapes
equal the frozen manifest's; dtype bfloat16, form sparse; per tensor the npz holds changed_entries distinct in-range indices whose columns are
changed_columns (64) of the block's selected neurons. items.json also carries the model repo and revision, the corpus S3 path, the shape of
the model and the frozen rule constants the job and the verdict read. Prints BUILD_ITEMS_OK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np

MODEL = {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"}
CORPUS = "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz"
LOGS = {"repo": "github.com/RikiyaT/lm_understand-logs", "commit": "4d09ba6d6a7e",
        "paths": {"frozen_weights_manifest": "exp8_math/runs/p50c/work_notes/frozen_weights_manifest.json",
                  "edit_manifest": "exp8_math/runs/p50c/edit/manifest.json", "edit_npz": "exp8_math/runs/p50c/edit/edit.npz"}}
SHAPE = {"n_blocks": 24, "width": 3584, "hidden": 1024}
NAME = "model.language_model.layers.{}.mlp.down_proj.weight"
# §2, §5, §6. a_line: A1 and A2 lines (A2 is stamped "no room" when its bound, the sum over the loop blocks of min(64, the block's T2
# members), is under a_line); b1_margin: B1's "A1 - 16"; identity_windows: the first 20 windows read twice.
RULES = {"frac": 0.01, "k1": 36, "k2": 860, "a_line": 32, "b1_margin": 16, "b2_band": [-0.1, 0.1],
         "jaccard_min": 0.6, "identity_tol": 1e-5, "identity_windows": 20, "range_ratio": 10.0, "n_rand": 100, "n_boot": 2000,
         "boot_seed": 0, "window_seed": 0, "split_permutation_seed": 0}
PER_BLOCK, LOW_MAX, N_LOW = 64, 100, 19


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def build(frozen_path, edit_manifest_path, edit_npz_path, shape: dict, name_template: str, rules: dict, per_block: int, low_max: int,
          n_low: int, model: dict, corpus: str, logs: dict) -> dict:
    man = json.loads(pathlib.Path(frozen_path).read_text())
    edit = json.loads(pathlib.Path(edit_manifest_path).read_text())
    z = np.load(edit_npz_path)
    blocks = sorted(int(b) for b in man)
    W, H = shape["width"], shape["hidden"]
    assert rules["k1"] == round(rules["frac"] * W) and rules["k2"] == round(rules["frac"] * shape["n_blocks"] * W), rules
    tensors = {t["name"]: (i, t) for i, t in enumerate(edit["tensors"])}
    assert sorted(tensors) == sorted(name_template.format(b) for b in blocks), (sorted(tensors), blocks)
    assert sorted(z.files) == sorted(f"t{i}_{k}" for i in range(len(tensors)) for k in ("idx", "val")), z.files
    loop, entries, n, low = {}, {}, {}, {}
    for b in blocks:
        e = man[str(b)]
        assert e["name"] == name_template.format(b), (e["name"], name_template.format(b))
        assert e["shape"] == [H, W], (b, e["shape"])
        sel = e["selected_neurons"]
        assert sel == sorted(sel) and len(set(sel)) == len(sel) and all(0 <= k < W for k in sel), f"block {b}: selected_neurons not distinct, sorted and in range"
        assert len(sel) == per_block, f"block {b}: {len(sel)} selected neurons, expected {per_block}"
        assert e["changed_values"] == per_block * H, f"block {b}: changed_values {e['changed_values']}, expected {per_block * H}"
        n[str(b)], low[str(b)] = len(sel), sum(1 for k in sel if k <= low_max)
        assert low[str(b)] == n_low, f"block {b}: {low[str(b)]} with index <= {low_max}, expected {n_low}"
        i, t = tensors[e["name"]]
        assert t["shape"] == [H, W] and t["dtype"] == "bfloat16" and t["form"] == "sparse", (b, t["shape"], t["dtype"], t["form"])
        idx, val = z[f"t{i}_idx"], z[f"t{i}_val"]
        assert idx.dtype == np.int32 and val.dtype == np.uint16 and idx.shape == val.shape == (t["changed_entries"],), (b, idx.dtype, val.dtype, idx.shape)
        assert len(np.unique(idx)) == len(idx) and idx.min() >= 0 and idx.max() < H * W, f"block {b}: npz indices not distinct or out of range"
        cols = set((idx % W).tolist())
        assert cols <= set(sel) and len(cols) == t["changed_columns"], f"block {b}: the npz changes {len(cols)} columns, {len(cols - set(sel))} outside the loop set"
        loop[str(b)] = list(sel)
        entries[str(b)] = {"name": e["name"], "shape": e["shape"], "selected_neurons": sel, "changed_values": e["changed_values"],
                           "npz_key": f"t{i}", **{k: t[k] for k in ("dtype", "changed_entries", "changed_columns", "base_sha256", "edited_sha256")}}
    sources = {k: {"path": str(p), "sha256": sha256(p), "logs_path": logs["paths"][k]}
               for k, p in (("frozen_weights_manifest", frozen_path), ("edit_manifest", edit_manifest_path), ("edit_npz", edit_npz_path))}
    return {"spec": "studies/reproductions/alwayson/SPEC_qwen_alwayson.md", "model": model, "corpus": corpus, "logs": logs, "shape": shape,
            "name_template": name_template, "blocks": blocks, "loop_set": loop, "sources": sources, "manifest": {"blocks": entries},
            "counts": {"per_block": n, "low_index_max": low_max, "low_index": low, "total": sum(n.values())}, "rules": rules}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--edit-manifest", required=True)
    ap.add_argument("--edit-npz", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = build(a.frozen, a.edit_manifest, a.edit_npz, SHAPE, NAME, RULES, PER_BLOCK, LOW_MAX, N_LOW, MODEL, CORPUS, LOGS)
    assert items["blocks"] == [15, 19], items["blocks"]
    assert all(e["changed_columns"] == PER_BLOCK for e in items["manifest"]["blocks"].values()), "the edit does not change 64 columns per block"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    print("BUILD_ITEMS_OK", json.dumps({"items": str(out / "items.json"), "per_block": items["counts"]["per_block"],
                                        "low_index": items["counts"]["low_index"],
                                        "base_sha256": {b: e["base_sha256"] for b, e in items["manifest"]["blocks"].items()},
                                        "sources_sha256": {k: v["sha256"] for k, v in items["sources"].items()}}))


if __name__ == "__main__":
    main()
