"""ALWAYSON SPEC2 items (studies/reproductions/alwayson/SPEC2_edit.md §2, §5, §6): the column sets, the loop direction, the released edit's hashes and
the frozen constants the job and the verdict read.

    python3 studies/reproductions/alwayson/scripts/build_items_edit.py --abar studies/reproductions/alwayson/results/1/abar.npz \
        --editor-items studies/reproductions/alwayson/inputs/items.json --edit-manifest studies/reproductions/alwayson/sources/edit_manifest.json \
        --edit-npz studies/reproductions/alwayson/sources/edit_edit.npz --offline studies/reproductions/alwayson/results/edit/offline_fable.json --out studies/reproductions/alwayson/inputs

Per block b of the editor's blocks (15, 19), from the SPEC1 bank abar.npz (abar [24, 3584]; u [2, 3584 -> 1024] and u_proj [2, 3584] in
the order of the blocks) and SPEC1's items.json:
  S_on(b)   the 64 columns with the largest |abar[b]| (studies/reproductions/alwayson/code/pg/alwayson.top_idx: stable sort, ties to the lower index), sorted.
  S_ed(b)   the editor's 64 (`loop_set` of SPEC1's items.json, which equals the released manifest's selected_neurons).
  S_rand(b) alwayson.c_rand(3584, {15: 64, 19: 64}, seed 0): one default_rng(0), blocks ascending, rng.choice(3584, 64, replace=False).
  u(b)      the bank's u[i] as a list of floats (float32 values; the round trip back to float32 is asserted bitwise).
  expected  from u_proj (u . W_base[:, n], computed by SPEC1's job in fp32 from the stored tensors): ||dW||_F at strength 6 on S_on and on
            S_ed, and the matched strengths of A3 (S_rand) and A4 (S_ed), s = 6 sqrt(sum_{S_on} p^2 / sum_target p^2). The job recomputes
            them from the tensors on the instance and asserts agreement within frob_tol.
The released edit manifest's base_sha256 and edited_sha256 per block (asserted equal to SPEC1's items.json) and the npz key. The dataset,
its split, the permutation seed and the counts are the rule; the job draws the problems and banks the unique_ids and row hashes (the
laptop does not download the dataset).
Checks against offline_fable.json (the SPEC2 §0 offline gate): S_on and S_ed per block equal its indices; the expected norms at strength 6
agree within 1e-3. Prints BUILD_ITEMS_EDIT_OK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from studies.reproductions.alwayson.code.pg import alwayson as A  # noqa: E402
from studies.reproductions.alwayson.code.pg import alwayson_edit as E  # noqa: E402

MODEL = {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"}
SHAPE = {"n_blocks": 24, "width": 3584, "hidden": 1024}
NAME = "model.language_model.layers.{}.mlp.down_proj.weight"
PER_BLOCK = 64
ARMS = {"A0": "base", "A1": "the editor's edit, rebuilt from the released npz and hash-checked",
        "A2": "S_on at strength 6", "A3": "S_rand at the strength matching A2's ||dW||_F per block",
        "A4": "S_ed at the strength matching A2's ||dW||_F per block"}
DATASET = {"name": "HuggingFaceH4/MATH-500", "split": "test", "n_rows": 500, "fields": ["problem", "answer", "unique_id"], "streaming": True}
DRAW = {"permutation_seed": 0, "n_problems": 200, "n_pilot": 8,
        "rule": "np.random.default_rng(0).permutation(500), the first 200 rows; the pilot is the first 8; problem index = position in that order"}
PROMPT = {"suffix": " Please reason step by step, and put your final answer within \\boxed{}.", "role": "user", "add_generation_prompt": True,
          "chat_template_kwargs": {"enable_thinking": True},
          "rule": "user message = problem + suffix; tok.apply_chat_template([message], tokenize=False, add_generation_prompt=True, enable_thinking=True)"}
DECODING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 4096, "batch": 50, "seed_base": 1000,
            "padding_side": "left", "samples_per_problem": 1,
            "seed_rule": "torch.manual_seed(seed_base + the problem index of the batch's first problem) before each batch"}
RULES = {"strength": 6.0, "random_seed": 0, "pc_floor": 0.15, "room_floor": 0.5, "identity_tol": 1e-3, "e1_line": 0.5, "e2_line": 0.05,
         "n_boot": 2000, "boot_seed": 0, "interval": [2.5, 97.5], "rep": E.REP, "frob_tol": 1e-3, "proj_tol": 1e-5, "shuffle_seed": 0}
OFFLINE_TOL = 1e-3


def sha256(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def build(abar_path, editor_items_path, edit_manifest_path, edit_npz_path, *, shape: dict, name_template: str, per_block: int, model: dict,
          rules: dict = RULES, dataset: dict = DATASET, draw: dict = DRAW, prompt: dict = PROMPT, decoding: dict = DECODING) -> dict:
    z = np.load(abar_path)
    ed = json.loads(pathlib.Path(editor_items_path).read_text())
    em = {t["name"]: t for t in json.loads(pathlib.Path(edit_manifest_path).read_text())["tensors"]}
    blocks = list(ed["blocks"])
    W, H = shape["width"], shape["hidden"]
    abar, u, up = z["abar"], z["u"], z["u_proj"]
    assert abar.shape == (shape["n_blocks"], W) and u.shape == (len(blocks), H) and up.shape == (len(blocks), W), (abar.shape, u.shape, up.shape)
    assert u.dtype == np.float32 and np.all(np.abs(np.linalg.norm(u.astype(np.float64), axis=1) - 1) < 1e-5), "u is not float32 unit rows"
    s0 = rules["strength"]
    S_rand = A.c_rand(W, {b: per_block for b in blocks}, rules["random_seed"])
    sets, u_list, expected, manifest, overlap = {"S_on": {}, "S_ed": {}, "S_rand": {}}, {}, {}, {}, {}
    for i, b in enumerate(blocks):
        k = str(b)
        on = sorted(A.top_idx(np.abs(abar[b]).astype(np.float64), per_block).tolist())
        edt = sorted(ed["loop_set"][k])
        rnd = sorted(S_rand[b])
        assert len(set(edt)) == per_block and len(set(rnd)) == per_block and len(set(on)) == per_block
        sets["S_on"][k], sets["S_ed"][k], sets["S_rand"][k] = on, edt, rnd
        u_list[k] = [float(x) for x in u[i]]
        assert np.array_equal(np.asarray(u_list[k], np.float32).view(np.uint32), u[i].view(np.uint32)), "u does not survive the JSON round trip"
        expected[k] = {"frobenius_strength6": {"S_on": E.frobenius_from_proj(up[i], on, s0), "S_ed": E.frobenius_from_proj(up[i], edt, s0)},
                       "strength": {"A2": s0, "A3": E.strength_from_proj(up[i], rnd, on, s0), "A4": E.strength_from_proj(up[i], edt, on, s0)},
                       "share_sq": {n: float((up[i][s].astype(np.float64) ** 2).sum() / (up[i].astype(np.float64) ** 2).sum())
                                    for n, s in (("S_on", on), ("S_ed", edt), ("S_rand", rnd))}}
        overlap[k] = {"S_on_S_ed": len(set(on) & set(edt)), "S_on_S_rand": len(set(on) & set(rnd)), "S_ed_S_rand": len(set(edt) & set(rnd))}
        mb = ed["manifest"]["blocks"][k]
        t = em[name_template.format(b)]
        assert mb["name"] == name_template.format(b) and t["base_sha256"] == mb["base_sha256"] and t["edited_sha256"] == mb["edited_sha256"], b
        assert t["shape"] == [H, W] and t["dtype"] == "bfloat16" and t["form"] == "sparse", (t["shape"], t["dtype"], t["form"])
        manifest[k] = {"name": t["name"], "npz_key": mb["npz_key"], "base_sha256": t["base_sha256"], "edited_sha256": t["edited_sha256"],
                       "changed_entries": t["changed_entries"], "changed_columns": t["changed_columns"]}
    sources = {"abar_npz": {"path": str(abar_path), "sha256": sha256(abar_path)},
               "editor_items": {"path": str(editor_items_path), "sha256": sha256(editor_items_path)},
               "edit_manifest": {"path": str(edit_manifest_path), "sha256": sha256(edit_manifest_path)},
               "edit_npz": {"path": str(edit_npz_path), "sha256": sha256(edit_npz_path)}}
    assert sources["edit_npz"]["sha256"] == ed["sources"]["edit_npz"]["sha256"], "the edit npz is not SPEC1's"
    return {"spec": "studies/reproductions/alwayson/SPEC2_edit.md", "model": model, "shape": shape, "name_template": name_template, "blocks": blocks,
            "per_block": per_block, "arms": ARMS, "sets": sets, "u": u_list, "expected": expected, "overlap": overlap, "manifest": {"blocks": manifest},
            "sources": sources, "dataset": dataset, "draw": draw, "prompt": prompt, "decoding": decoding, "rules": rules,
            "set_rules": {"S_on": "the per_block columns with the largest |abar[b]| (stable sort, ties to the lower index)",
                          "S_ed": "SPEC1 items.json loop_set (the released manifest's selected_neurons)",
                          "S_rand": f"alwayson.c_rand(width, per block, seed {rules['random_seed']}): one default_rng, blocks ascending"}}


def check_offline(items: dict, offline_path) -> dict:
    off = json.loads(pathlib.Path(offline_path).read_text())["blocks"]
    out = {}
    for k in map(str, items["blocks"]):
        o = off[k]
        assert items["sets"]["S_on"][k] == o["sets"]["S_on_64"]["indices"], f"block {k}: S_on differs from offline_fable.json"
        assert items["sets"]["S_ed"][k] == o["sets"]["S_ed_64"]["indices"], f"block {k}: S_ed differs from offline_fable.json"
        mine, ref = items["expected"][k]["frobenius_strength6"], o["edit_frobenius_strength6"]
        d = {n: abs(mine[n] - ref[f"{n}_64"]) for n in ("S_on", "S_ed")}
        assert all(v < OFFLINE_TOL for v in d.values()), f"block {k}: expected norms {mine} vs offline {ref}"
        out[k] = {"S_on": [mine["S_on"], ref["S_on_64"]], "S_ed": [mine["S_ed"], ref["S_ed_64"]], "abs_diff": d}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abar", required=True)
    ap.add_argument("--editor-items", required=True)
    ap.add_argument("--edit-manifest", required=True)
    ap.add_argument("--edit-npz", required=True)
    ap.add_argument("--offline", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = build(a.abar, a.editor_items, a.edit_manifest, a.edit_npz, shape=SHAPE, name_template=NAME, per_block=PER_BLOCK, model=MODEL)
    assert items["blocks"] == [15, 19], items["blocks"]
    items["offline_check"] = check_offline(items, a.offline)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items_edit.json").write_text(json.dumps(items, indent=1))
    print("BUILD_ITEMS_EDIT_OK", json.dumps({"items": str(out / "items_edit.json"), "sha256": sha256(out / "items_edit.json"),
                                             "expected": items["expected"], "overlap": items["overlap"], "offline_check": items["offline_check"]}))


if __name__ == "__main__":
    main()
