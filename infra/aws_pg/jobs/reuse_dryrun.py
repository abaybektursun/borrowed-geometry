"""Weight-free dry run of REUSE (studies/reuse/SPEC.md §9). Nothing is downloaded.

    python -m infra.aws_pg.jobs.reuse_dryrun --out <dir>

1. Pure logic on random tensors (`reuse_ablate.selfcheck`): fall, random_matched, top_m, linfit, the freeze rule, the cancel rule.
2. The sniper job end to end (`reuse_ablate.Job.run`) on a tiny random OLMo 3: S1 at "T_15" with every arm, planted pair and ceiling split, then
   S2 at "T_10" on a second random model that reads S1's foreign choice. Items in the real format, built from the models' own activations.
3. A constructed model in fp32 where one upstream neuron (l, k) is the only input of the pole: the residual coordinate the pole reads is written by
   (l, k) alone, through layer l's post-feedforward norm. Its fall under mean and zero replacement is predicted in closed form from the unablated
   forward (the MLP output with k's term replaced, then the norm), independently of the hooks.
4. The primary stage (SPEC §13.1 item 4): items in the primary format, 8 jobs with labels and ceiling splits, born at "T_8" and "T_11"; three loads,
   each on its own random model: "T_15" (every job, Q chosen there), then the two birth checkpoints (only the jobs born there, plus their ceiling
   splits, Q read from the T_15 step via --from-step). Two jobs share a pole and a ceiling c at one birth (one split read), and that split recurs
   at the other birth. Then s3_freeze.py on the dry S3 bank, and verdict.py on the three loads: green, then failing under each of its three
   failing inputs (own and random swapped, planted labels shuffled, cross and foreign swapped).
5. The amend2 stage (studies/reuse/SPEC2.md §3) on the same three random models. Items: part 4's, except that every job naming a split carries
   the first such job's sides, as in the real items (part 4 gives the split read at both births other sides at each), with four planted pairs
   whose side J is driven by neuron a and side O by neuron b on all three models. On them: the primary stage at the three loads and verdict.py (the primary bank verdict2 reads), an S3-format bank
   at "T_15" (s3_t15 on a setting file whose first split is a primary split, so the agreement check has a split to read twice) and
   s3_freeze.py on it; then amend2_t15 at "T_15" (R_J for every job, every distinct split on side 2) and amend2_birth at "T_8"
   and "T_11" (R_J for the jobs born there, the planted pairs with shuffled labels). Each load: identity exactly 0, every unit and arm banked,
   D(J) and D(O*) and a_P before equal the part 4 bank's, and R_J and its energies equal an independent recomputation from a fresh capture.
   Then verdict2.py: on the primary bank as the amend2 bank it must stop (exit 4, nothing written); on the amend2 bank green; under
   --shuffle-planted room-b fails and under --swap own rj the positive control fails (exit 1 each).

Writes metrics.json and samples/arms.jsonl into --out. Prints REUSE_DRYRUN_OK only if: identity fall is exactly 0 on every context at every load;
ablating the sole driver gives the predicted fall; random_matched returns the right count and excludes the forbidden sets; the primary loads read
the right jobs and splits, bank every arm, and pass the known-number gate while its failing input fails; verdict.py passes on the dry bank and
fails on each failing input.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from infra.aws_pg.jobs import reuse_ablate as JR
from infra.aws_pg.jobs.neuron_off_dryrun import WINDOW, fake_corpus, reference_a, tiny_model, tiny_tokenizer
from infra.pg import neurons_harvest as NH
from infra.pg import reuse_ablate as RA
from infra.pg import unite_route as UR
from infra.pg import unite_stats as US
from infra.pg.neuron_rw_core import norm_eps

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "studies" / "reuse" / "scripts"

N_LAYERS = 6
N_WINDOWS = 60
S1_ARMS = 1 + 2 * 3 * 3 + 2 + 1
S2_ARMS = 1 + 2 * 3 + 2


# ------------------------------------------------------------------------------------------ items in the sniper format
def top_tok(ref, L, n, sign, k=50):
    a = np.asarray(ref[L])[:, :, n].astype(np.float64) * sign
    a[:, 0] = -np.inf                                   # window position 0 is not a context, as in the harvest
    return np.argsort(-a.ravel())[:k].astype(np.int64)  # window * WINDOW + position = the corpus index


def build_items(ref, ref2, tokens):
    jobs = []
    spec = [(3, 5, "+"), (4, 11, "+"), (4, 20, "-"), (5, 2, "+"), (5, 7, "+")]
    for i, (L, n, s) in enumerate(spec):
        sg = 1.0 if s == "+" else -1.0
        t = top_tok(ref, L, n, sg)
        others = [x for x in range(0, 40, 3) if x != n][:3]
        foreign = [{"pole": f"L{L:02d}N{x}{s}", "c": 0, "ranks": list(range(16)), "tok": top_tok(ref, L, x, sg)[:16].tolist()} for x in others]
        jobs.append({"job": f"L{L:02d}N{n}{s}:c1", "pole": f"L{L:02d}N{n}{s}", "layer": L, "neuron": n, "sign": s, "tercile": i % 3, "c": 1, "birth": 10,
                     "J_tok": t[:8].tolist(), "O_tok": t[8:24].tolist(),
                     "ceiling": {"c": 0, "sides_tok": [t[24:31].tolist(), t[31:38].tolist()], "in_s1": i in (0, 2, 4)}, "foreign_candidates": foreign})
    planted = []
    r4 = np.asarray(ref[4])[:, 1:, :].reshape(-1, np.asarray(ref[4]).shape[-1]).astype(np.float64)
    tok_rest = (np.arange(N_WINDOWS)[:, None] * WINDOW + np.arange(1, WINDOW)[None]).reshape(-1)
    for x, y in [(a, b) for a in range(0, 60, 7) for b in range(1, 60, 5) if a != b]:
        ta, tb = r4[:, x], r4[:, y]
        o = np.argsort(-(ta + tb))[:50]
        J, O = o[ta[o] > tb[o]], o[~(ta[o] > tb[o])]
        if len(J) >= 4 and len(O) >= 4:
            planted.append({"unit": "PL04_00", "layer": 4, "a": x, "b": y, "lam": 1.0, "J_tok": tok_rest[J][:12].tolist(), "O_tok": tok_rest[O].tolist()})
            break
    assert planted, "no planted pair with both sides on the tiny model"
    kp = ["L03N5+", "L04N11+", "L05N2+"]
    ktok = [top_tok(ref, NH.parse_pole(p)[0], NH.parse_pole(p)[1], 1.0) for p in kp]
    val = lambda r, p, t: np.asarray(r[NH.parse_pole(p)[0]])[t // WINDOW, t % WINDOW, NH.parse_pole(p)[1]].tolist()
    known = {"poles": kp, "tok": [t.tolist() for t in ktok], "wrong_rule": "the other checkpoint's model",
             "a_bank": {"T_15": [val(ref, p, t) for p, t in zip(kp, ktok)], "T_10": [val(ref2, p, t) for p, t in zip(kp, ktok)]},
             "a_wrong": {"T_15": [val(ref2, p, t) for p, t in zip(kp, ktok)], "T_10": [val(ref, p, t) for p, t in zip(kp, ktok)]}}
    return {"jobs": jobs, "planted": planted, "known": known}


def args_for(out, *extra, stage: str = "sniper", sha: str = "dry"):
    a = JR.parser().parse_args(["--out", str(out), "--stage", stage, "--items", "x", "--harvest-window", str(WINDOW), "--scan-tokens", str(N_WINDOWS * WINDOW),
                                "--batch", "8", "--full-batch", "4", "--grad-batch", "4", *extra])
    a.items_sha256 = sha
    return a


def check_step(d: pathlib.Path, items: dict, n_arms: int, spec: dict) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    assert m["status"] == "done", m.get("status")
    assert m["known_number"]["pass"] and m["known_number"]["failing_input_failed"], m["known_number"]
    idn = m["identity"]
    assert idn["max_abs_fall"] == 0.0 and idn["max_abs_change"] == 0.0 and idn["n_over_tol"] == 0, f"identity is not exactly 0: {idn}"
    assert idn["failing_input_failed"] and idn["failing_input_n_over_tol"] > 0, f"identity's failing input did not fail: {idn}"
    n_lines = 0
    for j in items["jobs"]:
        r = m["jobs"][j["job"]]
        assert len(r["falls"]) == n_arms, (j["job"], len(r["falls"]), sorted(r["falls"]))
        z = np.load(d / r["falls_path"])
        assert z["a_after"].shape == (n_arms, len(j["J_tok"])) and (z["a_before"] == z["a_after"][0]).all(), "identity row differs from before"
        names = list(z["arm"])
        for rk in spec["rankings"]:
            for mm in spec["ms"]:
                sets = {}
                for x in ("own", "cross", "random"):
                    i = names.index(f"{x}_{rk}_m{mm}")
                    sets[x] = {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}
                    assert len(sets[x]) == mm, (x, rk, mm, len(sets[x]))
                assert not sets["random"] & (sets["own"] | sets["cross"]), "random arm holds a forbidden neuron"
        n_lines += n_arms - 1
    for p in items["planted"] if spec["planted"] else []:
        n_lines += (4 - 1) + (3 - 1)
    for j in items["jobs"] if spec["ceiling"] else []:
        if j["ceiling"]["in_s1"]:
            n_lines += 2 * (3 - 1)
    lines = (d / "samples" / "arms.jsonl").read_text().splitlines()
    assert len(lines) == n_lines, (len(lines), n_lines)
    s = json.loads(lines[1])
    assert s["contexts"][0]["prompt"] and s["contexts"][0]["marked_token"] and len(s["contexts"][0]["top_ablated"]) == JR.TOP_SAMPLE, s["contexts"][0]
    assert m["linearity"]["n_rows"] > 0 and np.isfinite(m["linearity"]["d_a_vs_sum_A_c"]["slope"])
    return m


def part_job(out: pathlib.Path) -> dict:
    tok = tiny_tokenizer(bos=True)
    tokens = fake_corpus(tok, N_WINDOWS + 2)
    model = tiny_model("olmo3", seed=0, n_layers=N_LAYERS).requires_grad_(False)
    other = tiny_model("olmo3", seed=1, n_layers=N_LAYERS).requires_grad_(False)
    ref = reference_a(model, tok, tokens, list(range(N_WINDOWS)))
    ref2 = reference_a(other, tok, tokens, list(range(N_WINDOWS)))
    items = build_items(ref, ref2, tokens)
    offsets = np.arange(0, tokens.size + 37, 37)
    offsets[-1] = tokens.size
    corpus = {"tokens": tokens, "doc_offsets": offsets}
    d1, d2 = out / "s1", out / "s2"
    JR.Job(d1, args_for(d1, "--arms", "s1", "--t", "T_15"), items, model, tok, corpus, "cpu").run()
    m1 = check_step(d1, items, S1_ARMS, JR.ARMSETS["s1"])
    JR.Job(d2, args_for(d2, "--arms", "s2", "--t", "T_10", "--from-step", str(d1)), items, other, tok, corpus, "cpu").run()
    m2 = check_step(d2, items, S2_ARMS, JR.ARMSETS["s2"])
    assert json.loads((d1 / "foreign.json").read_text()) == json.loads((d2 / "foreign.json").read_text()), "S2 did not read S1's foreign choice"
    for u, v in m1["planted"].items():
        assert {"labels", "shuffled"} <= set(v) and len(v["labels"]["falls"]) == 4 and len(v["shuffled"]["falls"]) == 3, v.keys()
    assert len(m1["ceiling"]) == 3 and all("I_ceil" in v for v in m1["ceiling"].values())
    assert set(m1["summary"]) >= {"by_ranking_m", "freeze_rule", "zero_vs_mean_own_direct_m50", "planted_I", "planted_I_shuffled", "ceiling_I"}, set(m1["summary"])
    # a failing input through the job's own gate ends the job: the known number against the wrong bank
    wrong = json.loads(json.dumps(items))
    wrong["known"]["a_bank"]["T_15"] = wrong["known"]["a_wrong"]["T_15"]
    raised = False
    try:
        JR.Job(out / "wrong", args_for(out / "wrong", "--arms", "s1", "--t", "T_15"), wrong, model, tok, corpus, "cpu").run()
    except AssertionError:
        raised = True
    assert raised and json.loads((out / "wrong" / "metrics.json").read_text())["known_number"]["pass"] is False, "the wrong bank did not stop the job"
    s3 = part_s3(out, items, model, other, tok, corpus, d1)
    primary = part_primary(out, tok, tokens, corpus)
    shutil.copy(d1 / "samples" / "arms.jsonl", out / "samples" / "arms.jsonl")
    print("S1 identity", m1["identity"], "\nS1 summary", json.dumps(m1["summary"]["by_ranking_m"])[:600], "\nS1 freeze rule", m1["summary"]["freeze_rule"]["why"],
          "\nS1 linearity d_a vs sum_A_c", m1["linearity"]["d_a_vs_sum_A_c"], "\nS2 identity", m2["identity"]["max_abs_fall"])
    return {"s1_identity": m1["identity"], "s2_identity": m2["identity"], "s1_known": m1["known_number"]["ratio"], "s2_known": m2["known_number"]["ratio"],
            "s1_tokens_forwarded": m1["tokens_forwarded"], "s1_forwards": m1["forwards"], "s1_freeze_rule": m1["summary"]["freeze_rule"],
            "s1_linearity": m1["linearity"], "wrong_bank_stopped_the_job": raised, "s3": s3, "primary": primary}


# ------------------------------------------------------------------------------------------ S3: setting-set ceilings, planted pairs at two m, count-matched draws
S3_COUNTS = [[4, 6], [12, 12], [6, 12], [3, 9], [12, 5]]


def part_s3(out: pathlib.Path, items: dict, model, other, tok, corpus, d1: pathlib.Path) -> dict:
    """s3_t15 on the setting format (ceilings, planted, job_counts) and s3_t10 on the sniper format, reading S1's foreign choice. Both under out/s3/, the
    layout s3_freeze.py and verdict.py read; the setting items go to out/s3/setting_items.json (the first split marked as shared with a primary job)."""
    setting = {"ceilings": [{"split": f"{j['pole']}__c{j['ceiling']['c']}", "pole": j["pole"], "layer": j["layer"], "c": j["ceiling"]["c"],
                             "sides_tok": j["ceiling"]["sides_tok"], "shared_with_primary": i == 0} for i, j in enumerate(items["jobs"])],
               "planted": items["planted"], "known": items["known"], "job_counts": S3_COUNTS}
    NH.dump(out / "s3" / "setting_items.json", setting)
    d3 = out / "s3" / "t15"
    JR.Job(d3, args_for(d3, "--arms", "s3_t15", "--t", "T_15"), setting, model, tok, corpus, "cpu").run()
    m3 = json.loads((d3 / "metrics.json").read_text())
    assert m3["status"] == "done" and m3["known_number"]["pass"] and m3["known_number"]["failing_input_failed"], m3["known_number"]
    idn = m3["identity"]
    assert idn["max_abs_fall"] == 0.0 and idn["n_over_tol"] == 0 and idn["failing_input_failed"] and idn["failing_input"] == "own_direct_m50", idn
    spec = JR.ARMSETS["s3_t15"]
    K, cap = spec["draws"], spec["cap"]
    for p in setting["planted"]:
        r = m3["planted"][p["unit"]]
        assert len(r["labels"]["falls"]) == 1 + 3 * 2 and len(r["shuffled"]["falls"]) == 1 + 2 * 2, (len(r["labels"]["falls"]), len(r["shuffled"]["falls"]))
        assert set(r["labels"]["I_m"]) == {"m20", "m50"} and r["labels"]["n_O"] == min(len(p["O_tok"]), cap)
        cm = r["count_matched"]
        assert cm["n_draws"] == K and set(cm["I_median"]) == {"m20", "m50"} and len(cm["I_draws"]["m20"]) == K
        z = np.load(d3 / cm["falls_path"])
        lab = np.load(d3 / r["labels"]["falls_path"])
        nJ, nO = len(lab["tok"]), r["labels"]["n_O"]
        assert (z["a_before"] == lab["a_before"]).all() and z["j"].shape == (K, nJ) and z["o"].shape == (K, nO)
        assert (z["j"].sum(1) == np.minimum(z["count"][:, 0], nJ)).all() and (z["o"].sum(1) == np.minimum(z["count"][:, 1], nO)).all(), "a draw has the wrong count"
        names = list(lab["arm"])
        n_full = 0
        for mm in (20, 50):
            for d in range(K):
                if z["j"][d].all():   # the full J side: the draw's own set and readout are the planted unit's
                    assert (z[f"own_after_m{mm}"][d] == lab["a_after"][names.index(f"own_direct_m{mm}")]).all(), "a full-side draw differs from the planted unit's own arm"
                    n_full += 1
                if z["o"][d].all():
                    assert (z[f"cross_after_m{mm}"][d] == lab["a_after"][names.index(f"cross_direct_m{mm}")]).all(), "a full-side draw differs from the planted unit's cross arm"
                    n_full += 1
        assert n_full > 0, "no draw used a full side, so the reuse check did not run"
    for c in setting["ceilings"]:
        r = m3["ceiling"][c["split"]]
        assert set(r) >= {"I_ceil", "I_ceil_m", "side2"} and "side1" not in r and len(r["side2"]["falls"]) == 1 + 3 * 2, sorted(r)
    lines = (d3 / "samples" / "arms.jsonl").read_text().splitlines()
    assert len(lines) == len(setting["planted"]) * ((7 - 1) + (5 - 1)) + len(setting["ceilings"]) * (7 - 1), len(lines)
    assert set(m3["summary"]) >= {"planted_I_m", "planted_I_shuffled_m", "planted_I_count_matched", "ceiling_I_m"}, sorted(m3["summary"])

    d4 = out / "s3" / "t10"
    JR.Job(d4, args_for(d4, "--arms", "s3_t10", "--t", "T_10", "--from-step", str(d1)), items, other, tok, corpus, "cpu").run()
    m4 = check_step(d4, items, 5, JR.ARMSETS["s3_t10"])
    assert m4["identity"]["failing_input"] == "own_direct_m20"
    for j in items["jobs"]:
        r = m4["jobs"][j["job"]]
        assert r["n_O"] == min(len(j["O_tok"]), 12) and r["foreign"]["n"] <= 12 and "foreign_direct_m20" in r["falls"], (r["n_O"], r["foreign"])
    assert json.loads((d1 / "foreign.json").read_text()) == json.loads((d4 / "foreign.json").read_text()), "s3_t10 did not read S1's foreign choice"
    assert "direct_m20" in m4["summary"]["by_ranking_m"] and "foreign" in m4["summary"]["by_ranking_m"]["direct_m20"]
    print("S3 t15 identity", m3["identity"]["max_abs_fall"], "planted I count-matched", m3["summary"]["planted_I_count_matched"], "ceiling I", m3["summary"]["ceiling_I_m"],
          "\nS3 t10 identity", m4["identity"]["max_abs_fall"], "summary", m4["summary"]["by_ranking_m"])
    return {"t15_identity": m3["identity"], "t15_forwards": m3["forwards"], "t10_identity": m4["identity"], "t10_forwards": m4["forwards"]}


# ------------------------------------------------------------------------------------------ the primary stage and the verdict
# (layer, neuron, sign, job c, birth, label); every ceiling split has c 0. On these 128-wide random models the random arm (50 of 384-640 upstream
# neurons replaced) often moves a_P by about as much as own, so the cancel rule fires on some poles; this list holds poles it keeps, so the verdict's
# cancel-share gate can pass on the dry bank and its failing input can be seen to fail.
PRIMARY = [
    (5, 2, "-", 1, 8, "related"),
    (5, 2, "-", 2, 8, "unrelated"),    # same pole and ceiling c as the job above, same birth: one split read for both
    (5, 2, "-", 3, 11, "related"),     # the same split at the other birth: read again at that load
    (4, 11, "+", 1, 11, "unrelated"),
    (4, 2, "+", 1, 8, "related"),
    (4, 2, "-", 1, 11, "unrelated"),   # the other pole of neuron L04N2: resampled with it in the verdict's bootstrap
    (5, 7, "+", 1, 8, "unrelated"),
    (3, 5, "+", 1, 11, "related")]
PRIMARY_LOADS = ("T_15", "T_8", "T_11")
ARMS5 = {"identity", "own_direct_m50", "cross_direct_m50", "random_direct_m50", "foreign_direct_m50"}


def build_primary(refs: dict) -> dict:
    """Primary-format items. A job's J, O* and ceiling sides are its pole's top contexts on the model of its birth load, so the birth read is a real
    job's; Q's contexts and the known contexts are the T_15 model's."""
    jobs = []
    for i, (L, n, s, c, birth, label) in enumerate(PRIMARY):
        sg = 1.0 if s == "+" else -1.0
        t = top_tok(refs[f"T_{birth}"], L, n, sg)
        k = sum(x[:3] == (L, n, s) and x[4] == birth for x in PRIMARY[:i])
        others = [x for x in range(0, 40, 3) if x != n][:3]
        foreign = [{"pole": f"L{L:02d}N{x}{s}", "c": 0, "ranks": list(range(12)), "tok": top_tok(refs["T_15"], L, x, sg)[:12].tolist()} for x in others]
        jobs.append({"job": f"L{L:02d}N{n}{s}:c{c}", "pole": f"L{L:02d}N{n}{s}", "layer": L, "neuron": n, "sign": s, "tercile": US.tercile(L), "c": c, "birth": birth,
                     "label": label, "J_tok": t[8 * k:8 * k + 8].tolist(), "O_tok": t[16:28].tolist(),
                     "ceiling": {"c": 0, "sides_tok": [t[28:35].tolist(), t[35:42].tolist()]}, "foreign_candidates": foreign})
    kp = ["L03N5+", "L04N11+", "L05N2+"]
    ktok = [top_tok(refs["T_15"], NH.parse_pole(p)[0], NH.parse_pole(p)[1], 1.0) for p in kp]
    val = lambda r, p, t: np.asarray(r[NH.parse_pole(p)[0]])[t // WINDOW, t % WINDOW, NH.parse_pole(p)[1]].tolist()
    wrong_of = {"T_15": "T_8", "T_8": "T_11", "T_11": "T_15"}
    known = {"poles": kp, "tok": [t.tolist() for t in ktok], "wrong_rule": "another load's model",
             "a_bank": {T: [val(refs[T], p, t) for p, t in zip(kp, ktok)] for T in PRIMARY_LOADS},
             "a_wrong": {T: [val(refs[wrong_of[T]], p, t) for p, t in zip(kp, ktok)] for T in PRIMARY_LOADS}}
    return {"jobs": jobs, "known": known, "job_counts": [[len(j["J_tok"]), len(j["O_tok"])] for j in jobs]}


def check_primary(d: pathlib.Path, items: dict, T: str) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    assert m["status"] == "done" and (m["stage"], m["arms"], m["t"]) == ("primary", "primary", T), (m.get("status"), m["stage"], m["t"])
    assert m["known_number"]["pass"] and m["known_number"]["failing_input_failed"], m["known_number"]
    idn = m["identity"]
    assert idn["max_abs_fall"] == 0.0 and idn["max_abs_change"] == 0.0 and idn["n_over_tol"] == 0, f"{T}: identity is not exactly 0: {idn}"
    assert idn["failing_input"] == "own_direct_m50" and idn["failing_input_failed"] and idn["failing_input_n_over_tol"] > 0, idn
    by_job = {j["job"]: j for j in items["jobs"]}
    want = {x for x, j in by_job.items() if T == "T_15" or j["birth"] == int(T[2:])}
    assert set(m["jobs"]) == want and m["n_jobs_done"] == m["n_jobs_to_read"] == len(want), (T, sorted(m["jobs"]), sorted(want))
    splits = set()
    for x in want:
        r, j = m["jobs"][x], by_job[x]
        assert set(r["falls"]) == ARMS5 and r["label"] == j["label"], (x, sorted(r["falls"]), r.get("label"))
        z = np.load(d / r["falls_path"])
        assert z["a_after"].shape == (5, len(j["J_tok"])) and (z["a_before"] == z["a_after"][list(z["arm"]).index("identity")]).all(), x
        if T == "T_15":
            assert "ceiling_split" not in r, x
        else:
            key = f"{j['pole']}__c{j['ceiling']['c']}"
            assert r["ceiling_split"] == key and key in m["ceiling"], (x, r.get("ceiling_split"))
            splits.add(key)
    assert set(m["ceiling"]) == splits, (T, sorted(m["ceiling"]), sorted(splits))
    for key in splits:
        cr = m["ceiling"][key]
        assert "side1" not in cr and set(cr["side2"]["falls"]) == {"identity", "own_direct_m50", "cross_direct_m50"} and np.isfinite(cr["I_ceil"]), (key, sorted(cr))
        z = np.load(d / cr["side2"]["falls_path"])
        assert (z["a_before"] == z["a_after"][list(z["arm"]).index("identity")]).all(), key
    lines = [json.loads(x) for x in (d / "samples" / "arms.jsonl").read_text().splitlines()]
    got = collections.Counter((x["unit"], x["arm"]) for x in lines)
    expect = {(f"{by_job[x]['pole']}__c{by_job[x]['c']}", a) for x in want for a in sorted(ARMS5 - {"identity"})} \
        | {(f"{k}_ceiling_side2", a) for k in splits for a in ("own_direct_m50", "cross_direct_m50")}
    assert set(got) == expect and set(got.values()) == {1}, (T, sorted(set(got) ^ expect))
    for x in lines:
        c0 = x["contexts"][0]
        assert c0["prompt"] and c0["marked_token"] and len(c0["top_ablated"]) == JR.TOP_SAMPLE and "a_before" in c0 and "a_after" in c0, x["unit"]
    summ = m["summary"]
    assert "freeze_rule" not in summ and set(summ["by_ranking_m"]["direct_m50"]) >= {"own", "cross", "random", "foreign", "I_median", "s_median",
                                                                                     "cross_minus_foreign", "n_cancelled"}, sorted(summ)
    return {"t": T, "n_jobs": len(want), "n_splits": len(splits), "n_sample_lines": len(lines), "known": m["known_number"]["ratio"],
            "known_failing_input": m["known_number"]["wrong_ratio"], "identity_max_abs_fall": idn["max_abs_fall"], "identity_n": idn["n_contexts"],
            "medians": summ["by_ranking_m"]["direct_m50"]}


def part_primary(out: pathlib.Path, tok, tokens, corpus) -> dict:
    models = {T: tiny_model("olmo3", seed=s, n_layers=N_LAYERS).requires_grad_(False) for T, s in zip(PRIMARY_LOADS, (0, 1, 2))}
    refs = {T: reference_a(mdl, tok, tokens, list(range(N_WINDOWS))) for T, mdl in models.items()}
    items = build_primary(refs)
    dp = out / "primary"
    ip, mp = dp / "primary_items.json", dp / "manifest.json"
    NH.dump(ip, items)
    lab = collections.Counter(j["label"] for j in items["jobs"])
    NH.dump(mp, {"counts": {"primary": len(items["jobs"]), "primary_related": lab["related"], "primary_unrelated": lab["unrelated"]}})
    sha = hashlib.sha256(ip.read_bytes()).hexdigest()
    step = {"T_15": "t15", "T_8": "t08", "T_11": "t11"}
    res = {}
    for T in PRIMARY_LOADS:
        d = dp / step[T]
        extra = [] if T == "T_15" else ["--from-step", str(dp / "t15")]
        JR.Job(d, args_for(d, "--arms", "primary", "--t", T, *extra, stage="primary", sha=sha), items, models[T], tok, corpus, "cpu").run()
        res[T] = check_primary(d, items, T)
    f15 = json.loads((dp / "t15" / "foreign.json").read_text())
    assert set(f15) == {j["job"] for j in items["jobs"]}
    for T in PRIMARY_LOADS[1:]:
        assert json.loads((dp / step[T] / "foreign.json").read_text()) == f15, f"{T} did not read the T_15 foreign choice"
    assert res["T_8"]["n_splits"] == 3 and res["T_8"]["n_jobs"] == 4 and res["T_11"]["n_splits"] == 4, (res["T_8"], res["T_11"])
    # the known-number gate stops a birth load on its failing input
    wrong = json.loads(json.dumps(items))
    wrong["known"]["a_bank"]["T_8"] = wrong["known"]["a_wrong"]["T_8"]
    raised = False
    try:
        JR.Job(dp / "wrong_t08", args_for(dp / "wrong_t08", "--arms", "primary", "--t", "T_8", "--from-step", str(dp / "t15"), stage="primary", sha=sha),
               wrong, models["T_8"], tok, corpus, "cpu").run()
    except AssertionError:
        raised = True
    assert raised and json.loads((dp / "wrong_t08" / "metrics.json").read_text())["known_number"]["pass"] is False, "the wrong bank did not stop the birth load"
    shutil.rmtree(dp / "wrong_t08")

    # the S3 freeze numbers on the dry S3 bank, then the verdict on the three loads
    sp = out / "s3" / "setting_items.json"
    r = subprocess.run([sys.executable, str(SCRIPTS / "s3_freeze.py"), "--run", str(out / "s3"), "--s1", str(out / "s1" / "metrics.json"), "--primary", str(ip),
                        "--setting", str(sp), "--out", str(out / "s3")], capture_output=True, text=True)
    assert r.returncode == 0 and "S3_FREEZE_OK" in r.stdout, r.stdout + r.stderr
    p50 = json.loads((out / "s3" / "S3.json").read_text())["by_m"]["m50"]["planted"]
    vout = out / "verdict"
    base = [sys.executable, str(SCRIPTS / "verdict.py"), "--primary-run", str(dp), "--s3-run", str(out / "s3"), "--s3-json", str(out / "s3" / "S3.json"),
            "--items", str(ip), "--setting", str(sp), "--manifest", str(mp), "--out", str(vout),
            f"--frozen-planted={p50['weighted_median']!r},{p50['weighted_median_lo']!r},{p50['weighted_median_hi']!r}"]
    r = subprocess.run(base, capture_output=True, text=True)
    print(r.stdout, end="")
    assert r.returncode == 0 and "VERDICT_OK" in r.stdout, r.stdout + r.stderr
    v = json.loads((vout / "verdict.json").read_text())
    assert all(g["ok"] for g in v["gates"].values()) and v["count"]["run"] == len(items["jobs"]) == v["count"]["live_at_birth"] + v["count"]["cancelled_at_birth"], v["count"]
    assert v["rules"]["R2"]["verdict"].startswith("specific"), ("R2 is not specific on the dry bank, so its failing input could not show a change", v["rules"]["R2"])
    assert (vout / "GRID.md").read_text().startswith("Jobs over 8: run 8"), "GRID.md does not open with the count line"
    fail = {}
    for flag, mode in ((["--swap", "own", "random"], "swap_own_random"), (["--shuffle-planted"], "shuffle_planted"), (["--swap", "cross", "foreign"], "swap_cross_foreign")):
        r = subprocess.run(base + flag, capture_output=True, text=True)
        line = [x for x in r.stdout.splitlines() if x.startswith("FAILING_INPUT")]
        assert r.returncode == 1 and line, (mode, r.returncode, r.stdout + r.stderr)
        f = json.loads((vout / f"failing_input_{mode}" / "verdict.json").read_text())
        hit = {"swap_own_random": not f["gates"]["positive_control"]["ok"] and not f["gates"]["cancel_share"]["ok"],
               "shuffle_planted": not f["gates"]["room"]["ok"], "swap_cross_foreign": f["rules"]["R2"]["verdict"].startswith("not specific")}[mode]
        assert hit, (mode, "the failing input did not make the verdict fail")
        fail[mode] = line[0]
        print(line[0])
    return {"loads": res, "verdict_count": v["count"], "verdict_rules": {k: x["verdict"] for k, x in v["rules"].items()},
            "verdict_gates_ok": {k: g["ok"] for k, g in v["gates"].items()}, "failing_inputs": fail, "wrong_bank_stopped_the_birth_load": raised}


# ------------------------------------------------------------------------------------------ the amend2 stage and verdict2
A2_LOADS = ("T_15", "T_8", "T_11")
A2_STEP = {"T_15": "t15", "T_8": "t08", "T_11": "t11"}
# (layer, a, b) of the dry planted pairs. On these 128-wide random models two neurons of one layer often share half their top-50 drivers
# (s near 0.5), so a pair's I can sit near 1 at a load. A probe of 145 candidate pairs at "T_8" and "T_11" (amend2_birth,
# /private/tmp/claude-501/reuse_dry/amend2/probe/out/T_{8,11}/metrics.json) gave these four I under 0 at both loads and shuffled-label I of
# 0.73 to 1.22, so room-b can pass on the dry bank and its failing input can be seen to fail. The choice says nothing about the real model.
A2_PAIRS = [(3, 21, 6), (3, 21, 16), (4, 28, 1), (5, 49, 46)]


def amend2_planted(refs: dict) -> list:
    """The A2_PAIRS planted pairs a_A + a_B (layers 3-5, tercile 0, the dry jobs' tercile). The pairs are read at every load, as S3's are, so on
    these unrelated random models the sides are chosen on all three: side J the 12 contexts where A's term exceeds |B's| by the most on every
    model, side O the same with A and B swapped, so J is driven by neuron a and O by neuron b at each load (the planted construction)."""
    out = []
    tok_rest = (np.arange(N_WINDOWS)[:, None] * WINDOW + np.arange(1, WINDOW)[None]).reshape(-1)
    for i, (L, x, y) in enumerate(A2_PAIRS):
        rs = [np.asarray(refs[T][L])[:, 1:, :].reshape(-1, np.asarray(refs[T][L]).shape[-1]).astype(np.float64) for T in A2_LOADS]
        sJ = np.min([r[:, x] - np.abs(r[:, y]) for r in rs], 0)
        sO = np.min([r[:, y] - np.abs(r[:, x]) for r in rs], 0)
        J, O = np.argsort(-sJ)[:12], np.argsort(-sO)[:12]
        assert (sJ[J] > 0).all() and (sO[O] > 0).all(), (L, x, y, "a side is not driven by its own neuron on every model")
        out.append({"unit": f"PL{L:02d}_{i:02d}", "layer": L, "a": x, "b": y, "lam": 1.0, "J_tok": tok_rest[J].tolist(), "O_tok": tok_rest[O].tolist()})
    return out


def check_amend2(d: pathlib.Path, items: dict, T: str, model, tok, tokens, primary_dir: pathlib.Path) -> dict:
    m = json.loads((d / "metrics.json").read_text())
    assert m["status"] == "done" and (m["stage"], m["t"]) == ("amend2", T) and m["arms"] == ("amend2_t15" if T == "T_15" else "amend2_birth"), (m.get("status"), m["arms"])
    assert m["known_number"]["pass"] and m["known_number"]["failing_input_failed"], m["known_number"]
    idn = m["identity"]
    assert idn["max_abs_fall"] == 0.0 and idn["max_abs_change"] == 0.0 and idn["n_over_tol"] == 0 and idn["failing_input_failed"], f"{T}: identity: {idn}"
    pm = json.loads((primary_dir / A2_STEP[T] / "metrics.json").read_text())
    want = {j["job"] for j in items["jobs"] if T == "T_15" or j["birth"] == int(T[2:])}
    assert set(m["jobs"]) == want, (T, sorted(m["jobs"]), sorted(want))
    kw = dict(tokens=tokens, length=RA.LENGTH, bos=tok.bos_token_id, batch=8, hw=WINDOW, device="cpu")
    by_job = {j["job"]: j for j in items["jobs"]}
    n_recomputed = 0
    for x in sorted(want):
        r, j = m["jobs"][x], by_job[x]
        z = np.load(d / r["falls_path"])
        zp = np.load(primary_dir / A2_STEP[T] / pm["jobs"][x]["falls_path"])
        names = list(zp["arm"])
        own = {(int(l), int(k)) for l, k in zip(zp["set_layer"][names.index("own_direct_m50")], zp["set_neuron"][names.index("own_direct_m50")]) if l >= 0}
        cross = [(int(l), int(k)) for l, k in zip(zp["set_layer"][names.index("cross_direct_m50")], zp["set_neuron"][names.index("cross_direct_m50")]) if l >= 0]
        DJ, DO = list(zip(z["own_layer"].tolist(), z["own_neuron"].tolist())), list(zip(z["cross_layer"].tolist(), z["cross_neuron"].tolist()))
        assert list(z["arm"]) == ["rj_direct_m50"] and set(DJ) == own and DO == cross, (T, x, "D(J) or D(O*) differs from the part 4 bank's")
        assert (z["a_before"] == zp["a_before"]).all(), (T, x, "a_P before differs from the part 4 bank's")
        R = [(int(l), int(k)) for l, k in zip(z["set_layer"][0], z["set_neuron"][0]) if l >= 0]
        # independent recomputation: a fresh capture of J, mean |a| per neuron, the matching rule
        L = j["layer"]
        cap = UR.capture(model, np.asarray(j["J_tok"][:12]), L, {L}, **kw)
        act = torch.stack([cap["a"][l].abs().mean(0) for l in range(L)]).numpy().astype(np.float64)
        assert RA.random_matched(DO, DJ, act) == R, (T, x, "R_J differs from the matching rule on a fresh capture")
        assert np.allclose(z["rj_energy"], act[tuple(np.array(R).T)], rtol=1e-5) and np.allclose(z["match_energy"], act[tuple(np.array(DO).T)], rtol=1e-5), (T, x)
        assert not set(R) & (set(DJ) | set(DO)) and len(set(R)) == 50, (T, x)
        n_recomputed += 1
    splits = {f"{j['pole']}__c{j['ceiling']['c']}" for j in items["jobs"]}
    if T == "T_15":
        assert set(m["ceiling"]) == splits and not m["planted"], (sorted(m["ceiling"]), sorted(splits))
        for k in splits:
            assert set(m["ceiling"][k]["side2"]["falls"]) == {"identity", "own_direct_m50", "cross_direct_m50"} and "side1" not in m["ceiling"][k], k
    else:
        assert not m["ceiling"] and set(m["planted"]) == {p["unit"] for p in items["planted"]}, (sorted(m["ceiling"]), sorted(m["planted"]))
        for u, v in m["planted"].items():
            assert set(v["labels"]["falls"]) == {"identity", "own_direct_m50", "cross_direct_m50", "random_direct_m50"}, u
            assert set(v["shuffled"]["falls"]) == {"identity", "own_direct_m50", "cross_direct_m50"}, u
    lines = [json.loads(x) for x in (d / "samples" / "arms.jsonl").read_text().splitlines()]
    got = collections.Counter((x["unit"], x["arm"]) for x in lines)
    expect = {(f"{by_job[x]['pole']}__c{by_job[x]['c']}", "rj_direct_m50") for x in want}
    if T == "T_15":
        expect |= {(f"{k}_ceiling_side2", a) for k in splits for a in ("own_direct_m50", "cross_direct_m50")}
    else:
        expect |= {(f"{p['unit']}__planted", a) for p in items["planted"] for a in ("own_direct_m50", "cross_direct_m50", "random_direct_m50")}
        expect |= {(f"{p['unit']}__planted_shuffled", a) for p in items["planted"] for a in ("own_direct_m50", "cross_direct_m50")}
    assert set(got) == expect and set(got.values()) == {1}, (T, sorted(set(got) ^ expect))
    assert "rj_direct_m50" in m["summary"] and "freeze_rule" not in m["summary"], sorted(m["summary"])
    return {"t": T, "n_jobs": len(want), "n_recomputed": n_recomputed, "n_splits": len(m["ceiling"]), "n_planted": len(m["planted"]), "forwards": m["forwards"],
            "identity_n": idn["n_contexts"], "rj_median_fall": m["summary"]["rj_direct_m50"]["median_fall"]}


def part_amend2(out: pathlib.Path) -> dict:
    tok = tiny_tokenizer(bos=True)
    tokens = fake_corpus(tok, N_WINDOWS + 2)
    offsets = np.arange(0, tokens.size + 37, 37)
    offsets[-1] = tokens.size
    corpus = {"tokens": tokens, "doc_offsets": offsets}
    models = {T: tiny_model("olmo3", seed=s, n_layers=N_LAYERS).requires_grad_(False) for T, s in zip(A2_LOADS, (0, 1, 2))}
    refs = {T: reference_a(mdl, tok, tokens, list(range(N_WINDOWS))) for T, mdl in models.items()}
    da = out / "amend2"
    dp = da / "primary"
    items = build_primary(refs)
    by_key = {}
    for j in items["jobs"]:
        j["ceiling"] = by_key.setdefault(f"{j['pole']}__c{j['ceiling']['c']}", j)["ceiling"]
    assert len(by_key) < len(items["jobs"]), "no split is named by two jobs"
    ip, mp = dp / "primary_items.json", dp / "manifest.json"
    NH.dump(ip, items)
    lab = collections.Counter(j["label"] for j in items["jobs"])
    NH.dump(mp, {"counts": {"primary": len(items["jobs"]), "primary_related": lab["related"], "primary_unrelated": lab["unrelated"]}})
    sha = hashlib.sha256(ip.read_bytes()).hexdigest()
    for T in A2_LOADS:
        d = dp / A2_STEP[T]
        extra = [] if T == "T_15" else ["--from-step", str(dp / "t15")]
        JR.Job(d, args_for(d, "--arms", "primary", "--t", T, *extra, stage="primary", sha=sha), items, models[T], tok, corpus, "cpu").run()
        check_primary(d, items, T)
    planted = amend2_planted(refs)
    k0, k1 = sorted(by_key)[:2]
    setting = {"ceilings": [{"split": k, "pole": by_key[k]["pole"], "layer": by_key[k]["layer"], "c": by_key[k]["ceiling"]["c"], "sides_tok": by_key[k]["ceiling"]["sides_tok"],
                             "shared_with_primary": k == k0} for k in (k0, k1)],
               "planted": planted, "known": items["known"], "job_counts": items["job_counts"]}
    sp = da / "setting_items.json"
    NH.dump(sp, setting)
    ssha = hashlib.sha256(sp.read_bytes()).hexdigest()
    # the S3-format bank at "T_15" and its S3.json (the T_10 step is part 3's, copied: s3_freeze.py reads one)
    d3 = da / "s3" / "t15"
    JR.Job(d3, args_for(d3, "--arms", "s3_t15", "--t", "T_15"), setting, models["T_15"], tok, corpus, "cpu").run()
    shutil.copytree(out / "s3" / "t10", da / "s3" / "t10")
    r = subprocess.run([sys.executable, str(SCRIPTS / "s3_freeze.py"), "--run", str(da / "s3"), "--s1", str(out / "s1" / "metrics.json"), "--primary", str(ip),
                        "--setting", str(sp), "--out", str(da / "s3")], capture_output=True, text=True)
    assert r.returncode == 0 and "S3_FREEZE_OK" in r.stdout, r.stdout + r.stderr
    # verdict.py on this primary bank: its verdict.json (count, R1, R3) is what verdict2 checks its own reading against
    p50 = json.loads((da / "s3" / "S3.json").read_text())["by_m"]["m50"]["planted"]
    r = subprocess.run([sys.executable, str(SCRIPTS / "verdict.py"), "--primary-run", str(dp), "--s3-run", str(da / "s3"), "--s3-json", str(da / "s3" / "S3.json"),
                        "--items", str(ip), "--setting", str(sp), "--manifest", str(mp), "--out", str(da / "verdict"),
                        f"--frozen-planted={p50['weighted_median']!r},{p50['weighted_median_lo']!r},{p50['weighted_median_hi']!r}"], capture_output=True, text=True)
    assert r.returncode in (0, 1) and "Traceback" not in r.stderr and (da / "verdict" / "verdict.json").exists(), r.stdout + r.stderr
    print("verdict.py on the amend2 dry primary bank:", [x for x in r.stdout.splitlines() if x.startswith(("Jobs over", "VERDICT"))])
    # the amend2 stage, T_15 first
    a2items = {**items, "planted": planted}
    res = {}
    for T in A2_LOADS:
        d = da / "run" / A2_STEP[T]
        a = args_for(d, "--arms", "amend2_t15" if T == "T_15" else "amend2_birth", "--t", T, "--setting", str(sp), stage="amend2", sha=sha)
        a.setting_sha256 = ssha
        JR.Job(d, a, a2items, models[T], tok, corpus, "cpu").run()
        res[T] = check_amend2(d, a2items, T, models[T], tok, tokens, dp)
    assert res["T_15"]["n_jobs"] == len(items["jobs"]) and res["T_8"]["n_jobs"] + res["T_11"]["n_jobs"] == len(items["jobs"]), res
    # verdict2: stops on a bank without the new arms; green on the amend2 bank; fails under each failing input
    vout = da / "verdict2"
    base = [sys.executable, str(SCRIPTS / "verdict2.py"), "--primary-run", str(dp), "--primary-verdict", str(da / "verdict" / "verdict.json"), "--s3-run", str(da / "s3"),
            "--s3-json", str(da / "s3" / "S3.json"), "--items", str(ip), "--setting", str(sp), "--out", str(vout)]
    r = subprocess.run(base + ["--amend2-run", str(dp)], capture_output=True, text=True)
    assert r.returncode == 4 and "AMEND2_BANK_INCOMPLETE" in r.stderr and not vout.exists(), (r.returncode, r.stdout, r.stderr[-2000:])
    stopped = r.stderr.splitlines()[0]
    print("verdict2 on the primary bank as the amend2 bank:", stopped)
    r = subprocess.run(base + ["--amend2-run", str(da / "run")], capture_output=True, text=True)
    print(r.stdout, end="")
    assert r.returncode == 0 and "VERDICT2_OK" in r.stdout, r.stdout + r.stderr
    v = json.loads((vout / "verdict2.json").read_text())
    assert all(g["ok"] for g in v["gates"].values()), {k: g["ok"] for k, g in v["gates"].items()}
    fail = {}
    for flag, mode in ((["--shuffle-planted"], "shuffle_planted"), (["--swap", "own", "rj"], "swap_own_rj")):
        r = subprocess.run(base + ["--amend2-run", str(da / "run")] + flag, capture_output=True, text=True)
        line = [x for x in r.stdout.splitlines() if x.startswith("FAILING_INPUT")]
        assert r.returncode == 1 and line, (mode, r.returncode, r.stdout + r.stderr)
        f = json.loads((vout / f"failing_input_{mode}" / "verdict2.json").read_text())
        hit = {"shuffle_planted": not f["gates"]["room_b"]["ok"], "swap_own_rj": not f["gates"]["positive_control_rj"]["ok"]}[mode]
        assert hit, (mode, "the failing input did not make the verdict fail")
        fail[mode] = line[0]
        print(line[0])
    return {"loads": res, "stopped_without_new_arms": stopped, "gates_ok": {k: g["ok"] for k, g in v["gates"].items()},
            "rules": {k: x["verdict"] for k, x in v["rules"].items()}, "failing_inputs": fail}


# ------------------------------------------------------------------------------------------ the constructed sole driver
def part_sole_driver(out: pathlib.Path) -> dict:
    tok = tiny_tokenizer(bos=True)
    tokens = fake_corpus(tok, N_WINDOWS + 2)
    model = tiny_model("olmo3", seed=5, dtype=torch.float32, n_layers=N_LAYERS).requires_grad_(False)
    tower = NH.text_tower(model)
    layers = list(tower.layers)
    W = layers[0].mlp.down_proj.weight.shape[1]
    c, l, k, L, n = 0, 1, 7, 3, 5
    with torch.no_grad():
        tower.embed_tokens.weight[:, c] = 0
        for i, lyr in enumerate(layers):
            lyr.self_attn.o_proj.weight[c, :] = 0
            lyr.mlp.down_proj.weight[c, :] = 0
        layers[l].mlp.down_proj.weight[c, k] = 2.0
        for proj in (layers[L].mlp.gate_proj, layers[L].mlp.up_proj):
            proj.weight[n, :] = 0
            proj.weight[n, c] = 1.0
    ref = reference_a(model, tok, tokens, list(range(N_WINDOWS)))
    toks = top_tok(ref, L, n, 1.0, 12)
    unit = UR.pole_unit(f"L{L:02d}N{n}+")
    kw = dict(tokens=tokens, length=RA.LENGTH, bos=tok.bos_token_id, batch=8, hw=WINDOW, device="cpu")
    rows = UR.Rows(model)
    cap = UR.capture(model, toks, L, {L}, **kw)
    D, A = RA.drivers_direct(rows, cap, unit, W, ms=(1, 5))
    assert D[1] == [(l, k)], f"the sole driver is not ranked first: {D[1]}"
    flat = l * W + k
    others = torch.cat([A[:, :flat], A[:, flat + 1:]], 1)
    assert bool((others == 0).all()) and bool((A[:, flat] > 0).all()), "a neuron other than the sole driver has a direct attribution"
    Dg, Ag = RA.drivers_gradxact(model, toks, unit, W, ms=(1,), **kw)
    sets = UR.background_positions(15, N_WINDOWS * WINDOW, WINDOW)
    abar = RA.background_mean_a(model, sets["e1"], L, **kw)
    before = RA.readout(model, toks, unit, None, **kw)

    # the closed form, from an unablated forward: layer l's MLP output v and k's input a_k at the marked token
    rec = {}
    x, pos = UR.pack(tokens, toks, RA.LENGTH, tok.bos_token_id, WINDOW, "cpu")
    rr = torch.arange(len(toks))
    hs = [layers[l].mlp.register_forward_hook(lambda m, a, o: rec.__setitem__("v", o[rr, pos].clone())),
          layers[l].mlp.down_proj.register_forward_pre_hook(lambda m, a: rec.__setitem__("ak", a[0][rr, pos, k].clone()))]
    with torch.no_grad():
        NH.forward(model, x, False)
    for h in hs:
        h.remove()
    norm = layers[l].post_feedforward_layernorm
    eps, gam, col = norm_eps(norm), norm.weight.float(), layers[l].mlp.down_proj.weight[:, k].float()

    def a_of(v):
        h = gam[c] * v[:, c] / torch.sqrt(v.pow(2).mean(1) + eps)
        return (F.silu(h) * h).numpy()
    a0 = a_of(rec["v"])
    assert np.allclose(a0, before["a"], rtol=1e-5, atol=1e-6), ("the construction does not hold: the pole reads more than (l, k)", a0, before["a"])
    res = {"driver": [l, k], "layer": L, "neuron": n, "n_contexts": len(toks), "grad_top1": Dg[1]}
    # on a random model ā_k is near 0, so mean and zero replacement both send a_P to about 0; "half" puts r_k at half of a_k's mean on these
    # contexts, where the norm's rescaling matters, and a prediction that ignores it (h[c] scaled by r_k / a_k) must miss
    half = abar.clone()
    half[l, k] = 0.5 * rec["ak"].mean()
    for case, replace, ab in (("mean", "mean", abar), ("zero", "zero", abar), ("half", "mean", half)):
        r = float(ab[l, k]) if replace == "mean" else 0.0
        after = RA.readout(model, toks, unit, RA.ablation_dict([(l, k)], replace, ab, L, "cpu"), **kw)
        observed = RA.fall(before["a"], after["a"])
        predicted = RA.fall(before["a"], a_of(rec["v"] + (r - rec["ak"])[:, None] * col[None]))
        err = float(np.abs(observed - predicted).max())
        assert err <= 1e-4, (case, observed, predicted)
        h0 = gam[c] * rec["v"][:, c] / torch.sqrt(rec["v"].pow(2).mean(1) + eps)
        hn = h0 * r / rec["ak"]
        naive = RA.fall(before["a"], (F.silu(hn) * hn).numpy())
        naive_err = float(np.abs(observed - naive).max())
        if case == "half":
            assert naive_err > 10 * 1e-4 and 0.05 < float(np.median(observed)) < 0.95, ("the half case does not separate the closed form from the naive one", naive_err, observed)
        # a set at the layer between l and L does not move the pole at all: its MLP writes nothing into coordinate c. (Layers below l feed k's input,
        # and k's own layer shares the norm, so neither is a clean non-driver.)
        rest = [(2, j) for j in range(40)]
        untouched = RA.readout(model, toks, unit, RA.ablation_dict(rest, replace, abar, L, "cpu"), **kw)
        moved = float(np.abs(RA.fall(before["a"], untouched["a"])).max())
        assert moved == 0.0, f"a set without the driver moved the pole: {moved}"
        res[case] = {"r": r, "observed": observed.tolist(), "predicted": predicted.tolist(), "max_abs_error": err, "naive_max_abs_error": naive_err,
                     "non_driver_set_max_abs_fall": moved}
        print(f"sole driver, {case} r={r:.4g}: fall observed {np.round(observed, 4).tolist()[:4]} predicted {np.round(predicted, 4).tolist()[:4]} "
              f"max error {err:.2e} (naive, norm ignored: {naive_err:.2e}); 40 layer-2 neurons ablated: max |fall| {moved:.2e}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "samples").mkdir(parents=True)
    m = {"selfcheck": RA.selfcheck()}
    print("PASS pure logic:", m["selfcheck"])
    m["sole_driver"] = part_sole_driver(out)
    print("PASS sole driver: the closed-form fall under mean and zero replacement")
    m["job"] = part_job(out)
    print("PASS job: S1 and S2 end to end, identity exactly 0, failing inputs fail")
    print("PASS primary: T_15 and two birth loads, identity exactly 0, every arm and split banked, verdict green and failing on each failing input")
    m["amend2"] = part_amend2(out)
    print("PASS amend2: T_15 and two birth loads, identity exactly 0, R_J recomputed, verdict2 stops without the new arms, green, and failing on each failing input")
    NH.dump(out / "metrics.json", m)
    print("REUSE_DRYRUN_OK")


if __name__ == "__main__":
    main()
