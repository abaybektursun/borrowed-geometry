"""Clusterer requests for SPEC12 LOWLAYER's 128 new poles (studies/reuse/SPEC12_lowlayer.md §2), prepared by the explain study's own code, unchanged.

    python3 studies/reuse/scripts/prepare_lowlayer_clusters.py

Runs, from the explain worktree (../interp_research-neurons-explain, its HEAD recorded) and with its files untouched (PYTHONDONTWRITEBYTECODE=1):
    python -m infra.pg.neurons_explain positions        --harvest <view> --out <OUT> --poles <OUT>/poles.json
    python -m infra.pg.neurons_explain prepare-clusters --harvest <view> --corpus <corpus> --out <OUT> --batch llc --model anthropic/claude-sonnet-5-5 --seed 4114
into <OUT> = studies/reuse/results/lowlayer/clusters (the code writes <OUT>/explain/: manifest.json, positions.npz, positions_poles.json,
requests/llc-clusterer-s0.jsonl and -s1.jsonl, plans/llc-clusterer.jsonl). Model, prompt (clusterer.md v2, sha256 5d8b55ca...) and the two samples
per pole are W4's (bank/w4/o7_s_v2/explain); the seed follows W4's rule of one new 41xx seed per prepare call (4101..4113 used; 4114 is the next).
The one change, and why: prepare-clusters checks the harvest's own poles/positions.npz (check_positions), which in the grid's T_15 directory lists
only its 640 poles, so the new poles are refused. <view> is a temporary directory holding symlinks to the grid T_15 directory's manifest.json,
topk/ and stats/ and no poles/; check_positions then takes its other branch and compares positions.npz with topk/ for every pole. Every value the
requests are built from (topk tok, a, g, u; stats max_abs; the manifest's n_layers and corpus record) is read from the grid's own files.
Afterwards: responses/ is created empty (with .gitkeep), and <OUT>/lowlayer_clusters_manifest.json records the view's targets with sha256, the code
files' sha256, the explain HEAD, the commands, and checks that positions.npz equals lowlayer_poles.json's positions and every request names its pole.
Known number of the route: the same two commands through the same view on two W4 poles (L00N181+, L03N1487+; a temporary out, seed 1) must give
requests whose system, user, schema and model equal W4's requests for that pole and sample (bank/w4/o7_s_v2/explain), and the same echo ranks.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

import sniper_items as SI

REPO = pathlib.Path(__file__).resolve().parents[3]
OUT = REPO / "studies/reuse/results/lowlayer/clusters"
POLES_FILE = REPO / "studies/reuse/inputs/lowlayer_poles.json"
CORPUS_DIR = SI.HV / "bank/neurons/w1/q4b/1/out/corpus/corpus"
PY = SI.HV / ".venv/bin/python"
BATCH, SEED, MODEL = "llc", 4114, "anthropic/claude-sonnet-5-5"
W4_CHECK_POLES = ["L00N181+", "L03N1487+"]
PROMPT_V2 = "5d8b55cacc3d1a4ffdb1d17e43f2b2d260a5149b99aa2e9a12d088f036e0c1ff"
CODE = ("infra/pg/neurons_explain.py", "infra/pg/neurons_llm.py", "infra/pg/neurons_verdict.py", "infra/pg/neurons_prompts/clusterer.md",
        "infra/pg/neurons_prompts/MANUAL_BACKEND.md")


def run(args, view):
    cmd = [str(PY), "-m", "infra.pg.neurons_explain", *args]
    subprocess.run(cmd, cwd=SI.EX, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, check=True)
    return " ".join(cmd).replace(str(view), "<view>")


def read_jsonl(path):
    return [json.loads(l) for l in pathlib.Path(path).read_text().split("\n") if l.strip()]


def w4_known_number(view) -> dict:
    """The view route on two W4 poles (seed 1, a temporary out): every request's system, user and schema must equal W4's for that pole and sample."""
    w4 = SI.S_DIR
    wplan = {(r["pole"], r["sample"]): r for r in read_jsonl(w4 / "plans/w4c-clusterer.jsonl")}
    wreq = {r["id"]: r for s in (0, 1) for r in read_jsonl(w4 / f"requests/w4c-clusterer-s{s}.jsonl")}
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "poles.json").write_text(json.dumps(W4_CHECK_POLES))
        run(["positions", "--harvest", view, "--out", tmp, "--poles", f"{tmp}/poles.json"], view)
        run(["prepare-clusters", "--harvest", view, "--corpus", str(CORPUS_DIR), "--out", tmp, "--batch", "chk", "--model", MODEL, "--seed", "1"], view)
        plans = read_jsonl(f"{tmp}/explain/plans/chk-clusterer.jsonl")
        req = {r["id"]: r for s in (0, 1) for r in read_jsonl(f"{tmp}/explain/requests/chk-clusterer-s{s}.jsonl")}
    same = {f"{p['pole']} s{p['sample']}": all(req[p["id"]][k] == wreq[wplan[p["pole"], p["sample"]]["id"]][k] for k in ("system", "user", "schema", "model"))
            and p["double_negative_ranks"] == wplan[p["pole"], p["sample"]]["double_negative_ranks"] for p in plans}
    assert len(same) == 4 and all(same.values()), same
    return {"poles": W4_CHECK_POLES, "against": str(SI.S_DIR.relative_to(SI.HOME)), "equal_system_user_schema_model": same}


def main():
    assert not (OUT / "explain").exists(), f"{OUT / 'explain'} exists; the requests are prepared once"
    t15 = SI.GRID[15]
    assert t15.name == "t15_step1413814", t15
    items = json.loads(POLES_FILE.read_text())
    poles = [p["pole"] for p in items["poles"]]
    assert len(poles) == 128 == len(set(poles))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "poles.json").write_text(json.dumps(poles, indent=1))
    head = subprocess.run(["git", "-C", str(SI.EX), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(SI.EX), "status", "--porcelain", "--", *CODE], capture_output=True, text=True, check=True).stdout.strip()
    assert not dirty, f"the explain worktree's code differs from its HEAD: {dirty}"
    with tempfile.TemporaryDirectory() as view:
        for name in ("manifest.json", "topk", "stats"):
            os.symlink(t15 / name, pathlib.Path(view) / name)
        cmds = [run(["positions", "--harvest", view, "--out", str(OUT), "--poles", str(OUT / "poles.json")], view),
                run(["prepare-clusters", "--harvest", view, "--corpus", str(CORPUS_DIR), "--out", str(OUT), "--batch", BATCH, "--model", MODEL,
                     "--seed", str(SEED)], view)]
        known = w4_known_number(view)
    ex = OUT / "explain"
    (ex / "responses").mkdir()
    (ex / "responses" / ".gitkeep").write_text("")
    man = json.loads((ex / "manifest.json").read_text())
    assert man["prompts"]["clusterer"] == PROMPT_V2 and man["clusterer_prompt_version"] == "v2", man["prompts"]["clusterer"]
    assert man["seeds"] == {f"clusterer:{BATCH}": SEED}, man["seeds"]
    pos = np.load(ex / "positions.npz")["tok"]
    assert json.loads((ex / "positions_poles.json").read_text()) == poles
    assert np.array_equal(pos, np.array([p["tok"] for p in items["poles"]])), "positions.npz differs from lowlayer_poles.json"
    plans = read_jsonl(ex / "plans" / f"{BATCH}-clusterer.jsonl")
    assert len(plans) == 256 and sorted((p["pole"], p["sample"]) for p in plans) == sorted((q, s) for q in poles for s in (0, 1))
    assert all(p["n_valid"] == 50 for p in plans)
    plan = {p["id"]: p for p in plans}
    counts = {}
    for s in (0, 1):
        reqs = read_jsonl(ex / "requests" / f"{BATCH}-clusterer-s{s}.jsonl")
        assert len(reqs) == 128 and all(r["model"] == MODEL and r["role"] == "clusterer" and plan[r["id"]]["sample"] == s for r in reqs)
        assert all(r["user"].startswith(f"Pole {plan[r['id']]['pole']}:") for r in reqs), "a request does not name its pole"
        counts[f"s{s}"] = {"requests": len(reqs), "user_chars_median": int(np.median([len(r["user"]) for r in reqs])),
                           "user_chars_max": max(len(r["user"]) for r in reqs)}
    counts["double_negative_ranks"] = {"poles_with_any": len({p["pole"] for p in plans if p["double_negative_ranks"]}),
                                       "median_per_pole": float(np.median([len(p["double_negative_ranks"]) for p in plans]))}
    rel = lambda p: str(pathlib.Path(p).relative_to(SI.HOME))
    record = {"script": "studies/reuse/scripts/prepare_lowlayer_clusters.py", "explain_worktree": rel(SI.EX), "explain_head": head,
              "code_sha256": {c: SI.sha256(SI.EX / c) for c in CODE}, "python": rel(PY), "commands": cmds, "batch": BATCH, "seed": SEED, "model": MODEL,
              "seed_rule": "one new seed per prepare call in the 41xx series (W4 used 4101, 4103, 4105, 4106, 4107, 4111 for the clusterer and 4108-4110, "
                           "4112, 4113 for the judge); 4114 is the next unused",
              "view": {"why": "check_positions refuses poles absent from the harvest's own poles/positions.npz (the grid T_15 directory lists its 640 "
                              "poles); the view holds no poles/, so positions.npz is compared with topk/ instead",
                       "targets": {n: rel(t15 / n) for n in ("manifest.json", "topk", "stats")},
                       "sha256": {**{"manifest.json": SI.sha256(t15 / "manifest.json")},
                                  **{f"{k}/layer_{L:02d}.npz": SI.sha256(t15 / k / f"layer_{L:02d}.npz") for k in ("topk", "stats") for L in range(4)}}},
              "corpus": rel(CORPUS_DIR), "corpus_manifest_sha256": SI.sha256(CORPUS_DIR / "manifest.json"),
              "poles_file": {"path": str(POLES_FILE.relative_to(REPO)), "sha256": SI.sha256(POLES_FILE)}, "counts": counts,
              "known_number": known}
    (OUT / "lowlayer_clusters_manifest.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(counts))
    print("LOWLAYER_CLUSTERS_PREPARED", BATCH, SEED)


if __name__ == "__main__":
    sys.exit(main())
