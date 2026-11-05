"""INSTRUMENTS E2 items (studies/instruments/SPEC_instruments.md §4; amendments 10 to 14, 30 to 32). Offline: JSON, npz and the local
corpus copy's hash; no model, no API, no dataset download.

    <harvest venv python> studies/instruments/scripts/build_items_e2.py   # writes studies/instruments/inputs/e2_items.json and manifest_e2_<sha12>.json

Problems: MATH-500 test under SPEC2's seed-0 permutation (np.random.default_rng(0).permutation(500)), the first 300; each one's row, unique_id
and row sha256 are read from SPEC2's problems.json (`unique_ids_all`, `row_sha256_all`, the dataset's 500 rows), and the first 200 are
asserted equal to SPEC2's drawn problems, whose gold answers they carry. The job streams the dataset and asserts its draw equals these.
Columns per block (15, 19): E = SPEC1's loop_set (= the released manifest's selected_neurons, asserted); E_shift = E + 1 mod 3,584
(alwayson.shifted; the positive control's failing input); D = the 64 largest |u_proj| (abar.npz; instruments_e2.top_sets, ties to the lower
index), which the job recomputes and asserts; R = alwayson.c_rand(3584, 64 per block, seed 0), asserted equal to SPEC2's S_rand.
u per block: abar.npz `u` as floats, the float32 round trip asserted bitwise.
Known numbers for the job: SPEC2's A0 rep count recomputed from the banked ids (asserted equal to the banked flags); the looping and
productive position counts of the 200 A0 answers under instruments_e2.onset; the last-position logits of the first pilot prompt from SPEC2's
identity_logits.npz['before'] (the top 20 ids and values, the vector's sha256) and that prompt's token count from SPEC2's metrics.json.
The sha256 of every input; the corpus copy's sha256 asserted equal to SPEC1's metrics.json corpus_sha256.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from studies.reproductions.alwayson.code.pg import alwayson as A  # noqa: E402
from studies.reproductions.alwayson.code.pg import alwayson_edit as E  # noqa: E402
from studies.reproductions.instruments_e2.code.pg import instruments_e2 as IE  # noqa: E402

AL = REPO / "studies/reproductions/alwayson"
OUT = REPO / "studies/instruments/inputs"
CORPUS_LOCAL = pathlib.Path("/Users/abaybektursun/projects/interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz")
S3 = "s3://pg-lineage-769063704696"
S3_INPUTS = f"{S3}/results/instruments/e2/inputs"
CORPUS_S3 = f"{S3}/results/neurons/w1/q4b/1/out/corpus/corpus/docs.jsonl.gz"
MODEL = {"repo": "Qwen/Qwen3.5-0.8B", "revision": "2fc06364715b967f1860aea9cf38778875588b17"}
SHAPE = {"n_blocks": 24, "width": 3584, "hidden": 1024}
NAME = "model.language_model.layers.{}.mlp.down_proj.weight"
PER_BLOCK = 64
KS = {"P16": 16, "P64": 64, "P256": 256}
DATASET = {"name": "HuggingFaceH4/MATH-500", "split": "test", "n_rows": 500, "fields": ["problem", "answer", "unique_id"], "streaming": True}
DRAW = {"permutation_seed": 0, "n_problems": 300, "n_pilot": 50, "n_spec2": 200,
        "rule": "np.random.default_rng(0).permutation(500), the first 300 rows (SPEC2's 200 plus the next 100); the pilot is the first 50; "
                "problem index = position in that order"}
PROMPT = {"suffix": " Please reason step by step, and put your final answer within \\boxed{}.", "role": "user", "add_generation_prompt": True,
          "chat_template_kwargs": {"enable_thinking": True},
          "rule": "user message = problem + suffix; tok.apply_chat_template([message], tokenize=False, add_generation_prompt=True, enable_thinking=True)"}
DECODING = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 8192, "presence_penalty": IE.PENALTY, "batch": 50,
            "seed_base": 1000, "padding_side": "left", "samples_per_problem": 1,
            "seed_rule": "torch.manual_seed(seed_base + the problem index of the batch's first problem) before each batch",
            "penalty_rule": "instruments_e2.PresencePenaltyProcessor: at each step 1.5 off the logit of every id among the generated ids so far, per row"}
RULES = {"strength": 6.0, "random_seed": 0, "identity_tol": 1e-3, "proj_tol": 1e-5, "rep": E.REP, "shuffle_seed": 0,
         "kl": {"n_windows": 200, "tol": 0.05, "max_steps": 12, "factor": 2.0, "c0": 1.0, "failing_target_factor": 1.2,
                "rule": "R_KL = R_norm's columns at c x R_norm's per-block strengths; c by instruments_e2.kl_match over log c"},
         "windows": {"n": 500, "length": 512, "seed": 1, "batch": 4},
         "room": {"rep_lo": 0.5, "rep_hi": 0.95, "cut_max": 0.9}, "pc_pilot": 0.10, "pc_full": 0.15,
         "power": {"n_target": 300, "line": 0.08, "z": 1.96}, "n_boot": 2000, "boot_seed": 0, "interval": [2.5, 97.5], "samples_per_arm": 8,
         "lines": {"R2": 0.8, "R3_holds": 0.05, "R3_refuted": 0.0, "R4_suffices": 0.05, "R4_refuted": 0.10, "R6": 0.0, "boring_recovery": 64}}
ARMS = {"base": "the base model", "E": "the editor's 64 per block at strength 6", "D": "top 64 by |u . W[:, n]| at strength 6",
        "A": "top 64 by |delta_a| at strength 6", "P16": "top 16 by |u . W[:, n] x delta_a| at strength 6", "P64": "top 64 by the product at strength 6",
        "P256": "top 256 by the product at strength 6", "R_norm": "64 random per block (seed 0) at P64's ||dW||_F per block",
        "R_KL": "R_norm's columns at c x R_norm's strengths, KL(base || .) on 200 windows matched to P64's within 5 percent",
        "E_shift": "E's columns + 1 at strength 6 (the positive control's failing input, pilot only)"}
RECOVERY_NULL = {"mean": 8.7, "lo": 4, "hi": 13, "of": 128, "source": "SPEC_instruments.md §4.3 recovery row (SPEC1's index-matched null)"}
TOP_LOGITS = 20


def sha256(path) -> str:
    return A.sha256_file(path)


def rel(p) -> str:
    p = pathlib.Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def build(abar_path, spec1_items_path, edit_manifest_path, edit_npz_path, spec2_problems_path, a0_path, identity_npz_path, spec2_metrics_path,
          corpus_path, *, shape: dict = SHAPE, name_template: str = NAME, per_block: int = PER_BLOCK, ks: dict = KS, model: dict = MODEL,
          draw: dict = DRAW, decoding: dict = DECODING, rules: dict = RULES, corpus_s3: str = CORPUS_S3, corpus_sha256: str | None = None,
          s3_inputs: str = S3_INPUTS, spec2_items_edit_path=None) -> dict:
    z = np.load(abar_path)
    s1 = json.loads(pathlib.Path(spec1_items_path).read_text())
    em = {t["name"]: t for t in json.loads(pathlib.Path(edit_manifest_path).read_text())["tensors"]}
    blocks = list(s1["blocks"])
    W, H = shape["width"], shape["hidden"]
    u, up = z["u"], z["u_proj"]
    assert u.shape == (len(blocks), H) and up.shape == (len(blocks), W) and u.dtype == np.float32, (u.shape, up.shape, u.dtype)
    assert np.all(np.abs(np.linalg.norm(u.astype(np.float64), axis=1) - 1) < 1e-5), "u rows are not unit vectors"

    # columns and u
    R = A.c_rand(W, {b: per_block for b in blocks}, rules["random_seed"])
    D = IE.top_sets(np.abs(up.astype(np.float64)), per_block)
    sets, u_list, manifest = {"E": {}, "E_shift": {}, "D": {}, "R": {}}, {}, {}
    for i, b in enumerate(blocks):
        k = str(b)
        mb = s1["manifest"]["blocks"][k]
        e = sorted(s1["loop_set"][k])
        assert e == sorted(mb["selected_neurons"]) and len(set(e)) == per_block, f"block {b}: loop_set differs from the manifest's selected_neurons"
        sets["E"][k], sets["E_shift"][k] = e, sorted(A.shifted({b: e}, W)[b])
        sets["D"][k], sets["R"][k] = D[i], sorted(R[b])
        u_list[k] = [float(x) for x in u[i]]
        assert np.array_equal(np.asarray(u_list[k], np.float32).view(np.uint32), u[i].view(np.uint32)), "u does not survive the JSON round trip"
        t = em[name_template.format(b)]
        assert mb["name"] == name_template.format(b) and t["base_sha256"] == mb["base_sha256"] and t["edited_sha256"] == mb["edited_sha256"], b
        assert t["shape"] == [H, W] and t["dtype"] == "bfloat16", (t["shape"], t["dtype"])
        manifest[k] = {"name": t["name"], "npz_key": mb["npz_key"], "base_sha256": t["base_sha256"], "edited_sha256": t["edited_sha256"]}
    if spec2_items_edit_path is not None:
        s2i = json.loads(pathlib.Path(spec2_items_edit_path).read_text())
        assert all(sets["R"][str(b)] == s2i["sets"]["S_rand"][str(b)] for b in blocks), "R differs from SPEC2's S_rand"
        assert all(sets["E"][str(b)] == s2i["sets"]["S_ed"][str(b)] for b in blocks), "E differs from SPEC2's S_ed"

    # problems
    sp = json.loads(pathlib.Path(spec2_problems_path).read_text())
    n_rows = len(sp["unique_ids_all"])
    assert n_rows == len(sp["row_sha256_all"]) and sp["rows_sha256"] == hashlib.sha256("".join(sp["row_sha256_all"]).encode()).hexdigest()
    perm = np.random.default_rng(draw["permutation_seed"]).permutation(n_rows)[:draw["n_problems"]]
    problems = [{"problem_index": k, "row": int(r), "unique_id": sp["unique_ids_all"][r], "row_sha256": sp["row_sha256_all"][r]} for k, r in enumerate(perm)]
    s2p = sp["problems"]
    assert len(s2p) == draw["n_spec2"], len(s2p)
    for p, q in zip(problems, s2p):
        assert (p["problem_index"], p["row"], p["unique_id"], p["row_sha256"]) == (q["problem_index"], q["row"], q["unique_id"], q["row_sha256"]), (p, q)
        p["answer"] = q["answer"]

    # A0: the rep count and the position counts
    a0 = [json.loads(x) for x in pathlib.Path(a0_path).read_text().splitlines()]
    assert len(a0) == draw["n_spec2"] and [r["problem_index"] for r in a0] == list(range(draw["n_spec2"])), len(a0)
    assert all(r["unique_id"] == problems[r["problem_index"]]["unique_id"] and len(r["ids"]) == r["n_new"] for r in a0)
    on = [IE.onset(r["ids"], rules["rep"]) for r in a0]
    assert [o[0] is not None for o in on] == [bool(r["rep"]) for r in a0], "the recomputed rep flags differ from SPEC2's banked flags"
    loop = [len(r["ids"]) - o[0] for r, o in zip(a0, on) if o[0] is not None]
    n_tot = sum(len(r["ids"]) for r in a0)
    positions = {"looping": int(sum(loop)), "productive": int(n_tot - sum(loop)), "n_fired": len(loop)}

    # the known logits
    before = np.load(identity_npz_path)["before"]
    top = np.argsort(-before.astype(np.float64), kind="stable")[:TOP_LOGITS]
    s2m = json.loads(pathlib.Path(spec2_metrics_path).read_text())
    known = {"a0_n": len(a0), "a0_rep": int(sum(o[0] is not None for o in on)), "positions": positions,
             "first_prompt_tokens": int(s2m["identity_forward"]["prompt_tokens"]), "logits_top_ids": top.tolist(),
             "logits_top_vals": [float(before[i]) for i in top], "logits_sha256": hashlib.sha256(np.ascontiguousarray(before, np.float32).tobytes()).hexdigest(),
             "recovery_null": RECOVERY_NULL}

    # sources
    cs = sha256(corpus_path)
    assert corpus_sha256 is None or cs == corpus_sha256, ("the corpus copy is not SPEC1's corpus", cs, corpus_sha256)
    sources = {"abar_npz": {"path": rel(abar_path), "sha256": sha256(abar_path), "s3": f"{s3_inputs}/abar.npz"},
               "a0_jsonl": {"path": rel(a0_path), "sha256": sha256(a0_path), "s3": f"{s3_inputs}/A0.jsonl"},
               "edit_npz": {"path": rel(edit_npz_path), "sha256": sha256(edit_npz_path), "s3": f"{s3_inputs}/edit_edit.npz"},
               "corpus": {"path": str(corpus_path), "sha256": cs, "s3": corpus_s3},
               "spec1_items": {"path": rel(spec1_items_path), "sha256": sha256(spec1_items_path)},
               "edit_manifest": {"path": rel(edit_manifest_path), "sha256": sha256(edit_manifest_path)},
               "spec2_problems": {"path": rel(spec2_problems_path), "sha256": sha256(spec2_problems_path)},
               "spec2_identity_logits": {"path": rel(identity_npz_path), "sha256": sha256(identity_npz_path)},
               "spec2_metrics": {"path": rel(spec2_metrics_path), "sha256": sha256(spec2_metrics_path)}}
    if spec2_items_edit_path is not None:
        sources["spec2_items_edit"] = {"path": rel(spec2_items_edit_path), "sha256": sha256(spec2_items_edit_path)}
    return {"spec": "studies/instruments/SPEC_instruments.md §4 (amendments 10-14, 30-32)", "model": model, "shape": shape, "name_template": name_template,
            "blocks": blocks, "known_blocks_failing": [b - 1 for b in blocks], "per_block": per_block, "ks": ks, "arms": ARMS, "sets": sets, "u": u_list,
            "manifest": {"blocks": manifest}, "sources": sources, "dataset": DATASET, "draw": draw, "problems": problems, "rows_sha256": sp["rows_sha256"],
            "prompt": PROMPT, "decoding": decoding, "rules": rules, "known": known,
            "set_rules": {"E": "SPEC1 items.json loop_set (the released manifest's selected_neurons)", "E_shift": "alwayson.shifted(E): every index + 1 mod width",
                          "D": "instruments_e2.top_sets(|u_proj|, per_block)", "R": "alwayson.c_rand(width, per_block per block, seed 0) (SPEC2's S_rand)"}}


def main():
    s1m = json.loads((AL / "results/1/metrics.json").read_text())
    items = build(AL / "results/1/abar.npz", AL / "inputs/items.json", AL / "sources/edit_manifest.json", AL / "sources/edit_edit.npz",
                  AL / "results/edit/1/problems.json", AL / "results/edit/1/generations/A0.jsonl", AL / "results/edit/1/identity_logits.npz",
                  AL / "results/edit/1/metrics.json", CORPUS_LOCAL, corpus_sha256=s1m["corpus_sha256"], spec2_items_edit_path=AL / "inputs/items_edit.json")
    assert items["blocks"] == [15, 19] and items["known"]["a0_rep"] == 134 and items["known"]["first_prompt_tokens"] == 54, items["known"]
    s2m = json.loads((AL / "results/edit/1/metrics.json").read_text())
    assert s2m["prompt"] == {k: items["prompt"][k] for k in s2m["prompt"]}, "the prompt differs from SPEC2's"
    assert {k: s2m["decoding"][k] for k in ("temperature", "top_p", "top_k", "batch", "seed_base", "padding_side")} == \
        {k: items["decoding"][k] for k in ("temperature", "top_p", "top_k", "batch", "seed_base", "padding_side")}, "the decoding differs from SPEC2's"
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "e2_items.json"
    p.write_text(json.dumps(items, indent=1))
    h = sha256(p)
    ov = {f"{a}_and_E": IE.overlap([items["sets"][a][str(b)] for b in items["blocks"]], [items["sets"]["E"][str(b)] for b in items["blocks"]])["total"]
          for a in ("D", "R", "E_shift")}
    man = {"sha12": h[:12], "script": rel(__file__), "files": {"e2_items.json": {"sha256": h, "bytes": p.stat().st_size}},
           "counts": {"problems": len(items["problems"]), "with_gold": sum("answer" in x for x in items["problems"]), **items["known"]["positions"],
                      "a0_rep": items["known"]["a0_rep"], "overlap_with_E": ov},
           "sources_sha256": {k: v["sha256"] for k, v in items["sources"].items()},
           "upload": {"e2_items.json": f"{S3_INPUTS}/e2_items.json", **{k: v["s3"] for k, v in items["sources"].items() if "s3" in v}}}
    (OUT / f"manifest_e2_{h[:12]}.json").write_text(json.dumps(man, indent=1))
    print("BUILD_ITEMS_E2_OK", json.dumps({"items": rel(p), "sha256": h, "counts": man["counts"]}))


if __name__ == "__main__":
    main()
