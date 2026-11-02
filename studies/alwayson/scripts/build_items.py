"""ALWAYSON items (studies/alwayson/SPEC_qwen_alwayson.md §2, §4, §5): the loop set from the frozen manifest, with its hashes.

    python3 studies/alwayson/scripts/build_items.py --manifest studies/alwayson/sources/frozen_weights_manifest.json --out studies/alwayson/inputs

items.json: the loop set per block (`selected_neurons` of the manifest), the manifest's per-block name, sha256, shape and
`changed_values`, the manifest file's own sha256, the logs commit, the model repo and revision, the corpus S3 path, the shape of the
model, the frozen rule constants the job and the verdict read (set sizes, lines, tolerances), and the counts: n per block and the
number with index <= 100 (§0: 64 and 19 in each block; asserted). Prints BUILD_ITEMS_OK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

MODEL = {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"}
CORPUS = "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz"
LOGS = {"repo": "github.com/RikiyaT/lm_understand-logs", "commit": "4d09ba6d6a7e",
        "path": "exp8_math/runs/p50c/work_notes/frozen_weights_manifest.json"}
SHAPE = {"n_blocks": 24, "width": 3584, "hidden": 1024}
NAME = "model.language_model.layers.{}.mlp.down_proj.weight"
# §2, §5, §6. a_line: A1 and A2 lines; a2_no_room_below: the "no room" stamp when the loop blocks hold fewer T2 members; b1_margin: B1's
# "A1 - 16"; identity_windows: the first 20 windows read twice.
RULES = {"frac": 0.01, "k1": 36, "k2": 860, "a_line": 32, "a2_no_room_below": 64, "b1_margin": 16, "b2_band": [-0.1, 0.1],
         "jaccard_min": 0.6, "identity_tol": 1e-5, "identity_windows": 20, "range_ratio": 10.0, "n_rand": 100, "n_boot": 2000,
         "boot_seed": 0, "window_seed": 0, "split_permutation_seed": 0}
PER_BLOCK, LOW_MAX, N_LOW = 64, 100, 19


def build(manifest_path, shape: dict, name_template: str, rules: dict, per_block: int, low_max: int, n_low: int,
          model: dict, corpus: str, logs: dict) -> dict:
    raw = pathlib.Path(manifest_path).read_bytes()
    man = json.loads(raw)
    blocks = sorted(int(b) for b in man)
    W, H = shape["width"], shape["hidden"]
    assert rules["k1"] == round(rules["frac"] * W) and rules["k2"] == round(rules["frac"] * shape["n_blocks"] * W), rules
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
        loop[str(b)] = list(sel)
        entries[str(b)] = {k: e[k] for k in ("name", "sha256", "shape", "changed_values", "selected_neurons")}
    return {"spec": "studies/alwayson/SPEC_qwen_alwayson.md", "model": model, "corpus": corpus, "logs": logs, "shape": shape,
            "name_template": name_template, "blocks": blocks, "loop_set": loop,
            "manifest": {"path": str(manifest_path), "sha256": hashlib.sha256(raw).hexdigest(), "blocks": entries},
            "counts": {"per_block": n, "low_index_max": low_max, "low_index": low, "total": sum(n.values())}, "rules": rules}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = build(a.manifest, SHAPE, NAME, RULES, PER_BLOCK, LOW_MAX, N_LOW, MODEL, CORPUS, LOGS)
    assert items["blocks"] == [15, 19], items["blocks"]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    print("BUILD_ITEMS_OK", json.dumps({"items": str(out / "items.json"), "per_block": items["counts"]["per_block"],
                                        "low_index": items["counts"]["low_index"], "manifest_sha256": items["manifest"]["sha256"]}))


if __name__ == "__main__":
    main()
