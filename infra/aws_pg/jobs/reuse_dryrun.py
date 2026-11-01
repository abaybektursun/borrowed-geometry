"""Weight-free dry run of REUSE (studies/reuse/SPEC.md §9). Nothing is downloaded.

    python -m infra.aws_pg.jobs.reuse_dryrun --out <dir>

1. Pure logic on random tensors (`reuse_ablate.selfcheck`): fall, random_matched, top_m, linfit, the freeze rule, the cancel rule.
2. The sniper job end to end (`reuse_ablate.Job.run`) on a tiny random OLMo 3: S1 at "T_15" with every arm, planted pair and ceiling split, then
   S2 at "T_10" on a second random model that reads S1's foreign choice. Items in the real format, built from the models' own activations.
3. A constructed model in fp32 where one upstream neuron (l, k) is the only input of the pole: the residual coordinate the pole reads is written by
   (l, k) alone, through layer l's post-feedforward norm. Its fall under mean and zero replacement is predicted in closed form from the unablated
   forward (the MLP output with k's term replaced, then the norm), independently of the hooks.

Writes metrics.json and samples/arms.jsonl into --out. Prints REUSE_DRYRUN_OK only if: identity fall is exactly 0 on every context; ablating the
sole driver gives the predicted fall; random_matched returns the right count and excludes the forbidden sets.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

import numpy as np
import torch
import torch.nn.functional as F

from infra.aws_pg.jobs import reuse_ablate as JR
from infra.aws_pg.jobs.neuron_off_dryrun import WINDOW, fake_corpus, reference_a, tiny_model, tiny_tokenizer
from infra.pg import neurons_harvest as NH
from infra.pg import reuse_ablate as RA
from infra.pg import unite_route as UR
from infra.pg.neuron_rw_core import norm_eps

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


def args_for(out, *extra):
    a = JR.parser().parse_args(["--out", str(out), "--stage", "sniper", "--items", "x", "--harvest-window", str(WINDOW), "--scan-tokens", str(N_WINDOWS * WINDOW),
                                "--batch", "8", "--full-batch", "4", "--grad-batch", "4", *extra])
    a.items_sha256 = "dry"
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
    shutil.copy(d1 / "samples" / "arms.jsonl", out / "samples" / "arms.jsonl")
    print("S1 identity", m1["identity"], "\nS1 summary", json.dumps(m1["summary"]["by_ranking_m"])[:600], "\nS1 freeze rule", m1["summary"]["freeze_rule"]["why"],
          "\nS1 linearity d_a vs sum_A_c", m1["linearity"]["d_a_vs_sum_A_c"], "\nS2 identity", m2["identity"]["max_abs_fall"])
    return {"s1_identity": m1["identity"], "s2_identity": m2["identity"], "s1_known": m1["known_number"]["ratio"], "s2_known": m2["known_number"]["ratio"],
            "s1_tokens_forwarded": m1["tokens_forwarded"], "s1_forwards": m1["forwards"], "s1_freeze_rule": m1["summary"]["freeze_rule"],
            "s1_linearity": m1["linearity"], "wrong_bank_stopped_the_job": raised, "s3": s3}


# ------------------------------------------------------------------------------------------ S3: setting-set ceilings, planted pairs at two m, count-matched draws
S3_COUNTS = [[4, 6], [12, 12], [6, 12], [3, 9], [12, 5]]


def part_s3(out: pathlib.Path, items: dict, model, other, tok, corpus, d1: pathlib.Path) -> dict:
    """s3_t15 on the setting format (ceilings, planted, job_counts) and s3_t10 on the sniper format, reading S1's foreign choice."""
    setting = {"ceilings": [{"split": f"{j['pole']}__c{j['ceiling']['c']}", "pole": j["pole"], "layer": j["layer"], "c": j["ceiling"]["c"],
                             "sides_tok": j["ceiling"]["sides_tok"]} for j in items["jobs"]],
               "planted": items["planted"], "known": items["known"], "job_counts": S3_COUNTS}
    d3 = out / "s3_t15"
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

    d4 = out / "s3_t10"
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
    NH.dump(out / "metrics.json", m)
    print("REUSE_DRYRUN_OK")


if __name__ == "__main__":
    main()
