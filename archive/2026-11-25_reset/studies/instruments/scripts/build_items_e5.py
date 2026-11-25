"""INSTRUMENTS E5 items (studies/instruments/SPEC_instruments.md, section "E5"). Offline: the Olmo-3 harvest bank's JSON and npz and E1b's banked
pairs; no model, no forward.

    <harvest venv python> studies/instruments/scripts/build_items_e5.py   # writes studies/instruments/inputs/e5_items.json and manifest_e5_<sha12>.json

models.o7  T4's items: build_items_e1b.build, unchanged, applied to the Olmo-3 harvest bank bank/neurons/w1/o7_t15 (allenai/Olmo-3-1025-7B at branch
           stage1-step1413814, revision 373bad25...; poles, top-50 contexts, manifest): 56 planted pairs (seed 4, 18/20/18 by layer thirds; each side
           its own neuron's top-50, separate documents, 12 per side), 30 singles (seed 5), 3 known poles, 200 background positions (seed 0). The record
           is E1b's per-model format, read by jobs.instruments_e1b.Job through the E5 job's t4 stage (model key o7); "branch" is added for the download.
t5         T5's inputs on gemma-3-4b-pt (g4) and Qwen3-4B-Base (q4b): the distinct high-background members of E1b's side-J unexcluded cross sets
           (set_J_members of every pair npz: the B_t members of D(O), B_t the model's global top 1% of |ā|), their banked ā (asserted equal to
           values.npz's), E1b's 200 background positions, the repo, revision, tokenizer and corpus hash (from e1b_items.json, whose sha256 is asserted
           equal to the E1b run's). Olmo's members come from the t12 stage in-job (E1's pairs, recomputed there).
Every input file is hashed into sources. E1b's bank is read by absolute path in the main worktree (read-only).
"""
import glob
import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "studies/instruments/scripts"))
import build_items_e1b as B  # noqa: E402  (build, unchanged)

OUT = REPO / "studies/instruments/inputs"
E1B_RUN = pathlib.Path("/Users/abaybektursun/projects/interp_research/studies/instruments/results/e1b/1")
E1B_ITEMS = REPO / "studies/instruments/inputs/e1b_items.json"
O7_KEY = "o7_t15"
O7 = {"repo": "allenai/Olmo-3-1025-7B", "arch": "olmo3", "nh_key": "O7"}
O7_BRANCH, O7_REVISION = "stage1-step1413814", "373bad25002f1624757a73235c5ca844c6375c25"
CORPUS = "s3://pg-lineage-769063704696/results/neurons/w1/q4b/1/out/corpus/corpus"
T5_MODELS = ("g4", "q4b")


def sha256(p) -> str:
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def o7_items() -> tuple[dict, dict]:
    B.MODELS[O7_KEY] = O7                                # build() reads its model spec from this table; nothing else in build_items_e1b changes
    rec, src = B.build(O7_KEY)
    man = json.loads((B.HV / O7_KEY / "1" / "out" / O7_KEY / "manifest.json").read_text())
    assert man["branch"] == O7_BRANCH and man["revision"] == O7_REVISION == rec["revision"], (man["branch"], man["revision"])
    assert rec["counts"]["planted"] == 56 and rec["counts"]["planted_by_tercile"] == [18, 20, 18] and rec["counts"]["singles"] == 30, rec["counts"]
    assert rec["bos_id"] == 100257 and rec["n_layers"] == 32 and rec["width"] == 11008 and rec["act_fn_measured"] == "silu", rec["bos_id"]
    rec.update({"model_key": "o7", "harvest_key": O7_KEY, "branch": O7_BRANCH})
    return rec, src


def t5_members(mk: str, e1b: dict) -> tuple[dict, dict]:
    d = E1B_RUN / mk
    m = json.loads((d / "metrics.json").read_text())
    assert m["status"] == "done" and m["items_sha256"] == sha256(E1B_ITEMS) and m["model_key"] == mk, (mk, m["status"], m["items_sha256"])
    ab = np.load(d / "values.npz")["abar"]
    files = sorted(glob.glob(str(d / "e1b" / mk / "pairs" / "*.npz")))
    assert len(files) == len(e1b["planted"]) == 56, (mk, len(files))
    mem, n_occ, pairs_with = {}, 0, 0
    src = {f"e1b/{mk}/metrics.json": {"path": str(d / "metrics.json"), "sha256": sha256(d / "metrics.json")},
           f"e1b/{mk}/values.npz": {"path": str(d / "values.npz"), "sha256": sha256(d / "values.npz")}}
    for f in files:
        z = np.load(f)
        src[f"e1b/{mk}/pairs/{pathlib.Path(f).name}"] = {"path": f, "sha256": sha256(f)}
        L = int(z["layer"])
        ls, ks, a = z["set_J_members_layer"], z["set_J_members_neuron"], z["set_J_members_abar"]
        assert bool(z["set_J_members_in_B"].all()) if len(ls) else True, (f, "a member outside B_t")
        pairs_with += bool(len(ls))
        for l, k, v in zip(ls.tolist(), ks.tolist(), a.tolist()):
            assert l < L and v == float(ab[l, k]), (f, l, k, v, float(ab[l, k]), "the member's banked ā differs from values.npz")
            mem[(l, k)] = v
            n_occ += 1
    keys = sorted(mem)
    rec = {"model_key": mk, "repo": e1b["repo"], "revision": e1b["revision"], "arch": e1b["arch"], "nh_key": e1b["nh_key"], "tokname": e1b["tokname"],
           "n_layers": e1b["n_layers"], "width": e1b["width"], "hidden": e1b["hidden"], "bos_id": e1b["bos_id"], "window": e1b["window"],
           "tokens_sha256": e1b["tokens_sha256"], "background": e1b["background"],
           "members": [[l, k, mem[(l, k)]] for l, k in keys],
           "counts": {"distinct": len(keys), "occurrences": n_occ, "pairs_with_members": pairs_with, "layers": sorted({l for l, _ in keys})},
           "rule": "distinct (layer, neuron) of set_J_members over E1b's 56 pairs (B_t members of side J's unexcluded cross set), ā from the bank"}
    return rec, src


def main():
    o7, src = o7_items()
    e1b = json.loads(E1B_ITEMS.read_text())["models"]
    t5 = {}
    for mk in T5_MODELS:
        t5[mk], s = t5_members(mk, e1b[mk])
        src.update(s)
    src["e1b_items.json"] = {"path": str(E1B_ITEMS.relative_to(REPO)), "sha256": sha256(E1B_ITEMS)}
    rules = {"o7": "build_items_e1b.build on bank/neurons/w1/o7_t15, unchanged: 56 pairs seed 4 (18/20/18 by layer thirds), 30 singles seed 5, 3 known poles, "
                   "200 background positions seed 0",
             "t5": "distinct high-background members of E1b's side-J unexcluded cross sets with their banked ā; E1b's 200 background positions"}
    obj = {"models": {"o7": o7}, "t5": t5, "rules": rules, "corpus": CORPUS, "sources": src, "script": "studies/instruments/scripts/build_items_e5.py"}
    body = json.dumps(obj, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e5_items.json").write_bytes(body)
    man = {"sha256": sha, "bytes": len(body), "s3": "s3://pg-lineage-769063704696/results/instruments/e5/inputs/e5_items.json", "sources": src,
           "counts": {"o7": o7["counts"], **{mk: t5[mk]["counts"] for mk in T5_MODELS}}, "rules": rules}
    (OUT / f"manifest_e5_{sha[:12]}.json").write_text(json.dumps(man, indent=1))
    print("o7", json.dumps(o7["counts"]))
    for mk in T5_MODELS:
        print(mk, json.dumps(t5[mk]["counts"]))
    print("BUILD_ITEMS_E5_OK", sha)


if __name__ == "__main__":
    main()
