#!/usr/bin/env python3
"""Build visual/index.html for Borrowed Geometry from the result JSONs on disk.

Sources (all under studies/borrowed_geometry/):
  results/exp1_llama31_8b/summary.json
  results/exp2_full/summary.json, probes/, mech/, baselines/, arms/*.json (configs)
  results/exp3_full/summary.json, probes/, mech/, baselines/, evals/, arms/*.json
  results/exp3_full/job.log: Llama and Mistral residual std_mean at the slice entry (printed by run_exp3.py,
    saved in no JSON). Qwen's std_mean comes from RESULTS.md (exp2 log line), since exp3 ran Qwen without stats.
Every continuous baseline uses mse_second_half, the metric of final_eval and per_length_mse_second_half.
"""

import json
import re
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
E1 = STUDY / "results" / "exp1_llama31_8b"
E2 = STUDY / "results" / "exp2_full"
E3 = STUDY / "results" / "exp3_full"
OUT = Path(__file__).resolve().parent / "index.html"


def load(p):
    return json.loads(Path(p).read_text())


S1, S2, S3 = load(E1 / "summary.json"), load(E2 / "summary.json"), load(E3 / "summary.json")
A1, A2, A3 = S1["arms"], S2["arms"], S3["arms"]
MECH = {n: load(E2 / "mech" / f"{n}.json") for n in [
    "llama_1a_mid_stats", "llama_1a_mid", "c1a_llama_mid_stats_ablation", "c2_llama_mid_stats_ablation",
    "qwen_1a_mid", "qwen_1a_mid_stats"]}
MECH |= {n: load(E3 / "mech" / f"{n}.json") for n in [
    "real_cal_llama_mid_stats_mech", "c1a_qwen_mid_mech", "c2_qwen_mid_mech", "zs_cal_qwen_mid_mech",
    "mistral_1a_mech", "c1a_mistral_mid_mech", "c2_mistral_mid_mech", "zs_cal_mistral_mid_mech"]}
PROBE = {m: load(E2 / "probes" / f"{m}_english_probe.json") for m in ["llama", "qwen"]}
PROBE["mistral"] = load(E3 / "probes" / "mistral_english_probe.json")
BASE = {n: load(E2 / "baselines" / f"{n}.json")["by_length"] for n in ["c1a_linear", "c1c_nonlinear", "c2_lds"]}
BASE["cal_housing"] = load(E3 / "baselines" / "real_cal_housing.json")["by_length"]
ZS_MISTRAL = load(E3 / "evals" / "zs_mistral_c1a_real_tabular.json")["models"]["c1a_mistral_mid"]["datasets"]["cal_housing"]

FAM = {m: S2["meta"][m] for m in ["llama", "qwen"]} | {"mistral": S3["meta"]["mistral"]}
STD = {}
results_md = (STUDY / "RESULTS.md").read_text()
log_path = E3 / "job.log"
if log_path.exists():
    log = log_path.read_text()
    for m in ["llama", "mistral"]:
        hits = set(re.findall(rf"\[Exp3 Startup:{m}\] calibrated mid stats at L{S3['meta'][m]['mid_slice'][0]}: .*?std_mean=([0-9.]+)", log))
        assert len(hits) == 1, (m, hits)
        STD[m] = float(hits.pop())
else:
    STD["llama"] = float(re.findall(r"`NousResearch/Meta-Llama-3\.1-8B` \(.*?std_mean\s*=\s*([0-9.]+)", results_md)[0])
    STD["mistral"] = float(re.findall(r"`mistralai/Mistral-7B-v0\.1` \(.*?std_mean\s*=\s*([0-9.]+)", results_md)[0])
STD["qwen"] = float(re.findall(r"`Qwen/Qwen2\.5-7B` \(.*?std_mean\s*=\s*([0-9.]+)", results_md)[0])


def config(arm, d=E2):
    return load(d / "arms" / f"{arm}.json")["config"]


def last(d):
    k = max(d, key=lambda s: int(s))
    return int(k), d[k]


def zero_mse(base, L):
    return BASE[base][str(L)]["trivial_zero_mse"]["mse_second_half"]


# ---------- Plate I: operator ----------
TASKS = {
    "recall": dict(arm=A2["llama_1a_mid_stats_s42"], cfg=config("llama_1a_mid_stats_s42"), mech="llama_1a_mid_stats",
                   metric="bit error", seeds=["llama_1a_mid_stats_s42", "llama_1a_mid_stats_s43", "llama_1a_mid_stats_s44"]),
    "regression": dict(arm=A2["c1a_llama_mid_stats"], cfg=config("c1a_llama_mid_stats"), mech="c1a_llama_mid_stats_ablation",
                       metric="MSE", seeds=[]),
    "dynamics": dict(arm=A2["c2_llama_mid_stats"], cfg=config("c2_llama_mid_stats"), mech="c2_llama_mid_stats_ablation",
                     metric="MSE", seeds=[]),
    "housing": dict(arm=A3["real_cal_llama_mid_stats"], cfg=config("real_cal_llama_mid_stats", E3),
                    mech="real_cal_llama_mid_stats_mech", metric="MSE", seeds=[]),
}


def critical_heads(mech):
    """Heads whose single (k=1, mean) knockout exceeds the matched random draws by more than 5 sd."""
    ab = mech["ablation"]["ablations"]["mean"]["1"]
    L, _ = last(ab["layer_entropy_matched_rand"]["mean"])
    rm, rs = ab["layer_entropy_matched_rand"]["mean"][str(L)], ab["layer_entropy_matched_rand"]["std"][str(L)]
    out = {}
    for g in ["top_prev_token", "top_induction", "top_dup_token"]:
        v = ab[g]["per_length"][str(L)]
        if v > rm + 5 * rs:
            out[tuple(ab[g]["heads"][0])] = v
    return [[l, h, v] for (l, h), v in out.items()]


def task_heads(m):
    """Top 5 heads by task-measured attention: value retrieval (recall) or y-slot attention (continuous)."""
    if "task_alignment" in m:
        return m["task_alignment"]["top_10_val_retrieval"][:5]
    return m.get("continuous_attention", {}).get("top10_induction_heads", [])[:5]


operator = {}
for t, c in TASKS.items():
    L, v = last(c["arm"]["final_eval"])
    m = MECH[c["mech"]]
    operator[t] = dict(
        metric=c["metric"], L=L, value=v, train_max=c["cfg"]["train_max_len"],
        trainable=c["arm"]["trainable_params"], frozen=c["arm"]["frozen_params"],
        seeds=[last(A2[s]["final_eval"])[1] for s in c["seeds"]],
        critical=critical_heads(m), align=[[h["layer"], h["head"]] for h in task_heads(m)])

# ---------- Plate II: knockout ----------
KNOCK = {
    "llama": {"recall": ("llama_1a_mid_stats", None), "regression": ("c1a_llama_mid_stats_ablation", "c1a_linear"),
              "dynamics": ("c2_llama_mid_stats_ablation", "c2_lds"), "housing": ("real_cal_llama_mid_stats_mech", "cal_housing")},
    "qwen": {"recall": ("qwen_1a_mid", None), "regression": ("c1a_qwen_mid_mech", "c1a_linear"),
             "dynamics": ("c2_qwen_mid_mech", "c2_lds"), "housing": ("zs_cal_qwen_mid_mech", "cal_housing")},
    "mistral": {"recall": ("mistral_1a_mech", None), "regression": ("c1a_mistral_mid_mech", "c1a_linear"),
                "dynamics": ("c2_mistral_mid_mech", "c2_lds"), "housing": ("zs_cal_mistral_mid_mech", "cal_housing")},
}
knock = {}
for model, tasks in KNOCK.items():
    knock[model] = {}
    for t, (name, base) in tasks.items():
        m = MECH[name]
        ab = m["ablation"]
        L, b = last(ab["baseline"])
        rows = {}
        for mode in ["mean", "zero"]:
            rows[mode] = {}
            for k, groups in ab["ablations"][mode].items():
                r = groups["layer_entropy_matched_rand"]
                rows[mode][k] = dict(
                    prev=[groups["top_prev_token"]["per_length"][str(L)], groups["top_prev_token"]["heads"]],
                    ind=[groups["top_induction"]["per_length"][str(L)], groups["top_induction"]["heads"]],
                    rand=[r["mean"][str(L)], r["std"][str(L)], [d[str(L)] for d in r["draws"]]])
        knock[model][t] = dict(backbone=Path(m["ckpt"]).stem if "ckpt" in m else m["winner_arm"], L=L, base=b,
                               chance=0.5 if base is None else zero_mse(base, L),
                               chance_name="chance" if base is None else "zero predictor", modes=rows)


def slice_layers(m):
    a, b = (FAM[m]["slices"]["mid"] if "slices" in FAM[m] else FAM[m]["mid_slice"])
    return list(range(a, b + 1))


probes = {}
for m, p in PROBE.items():
    lay = slice_layers(m)
    assert set(lay) <= set(p["layer_indices"]), m
    probes[m] = dict(layers=lay, n=p["n_heads"],
                     heads=[[h["layer"], h["head"], h["induction"], h["prev_token"], h["dup_token"], h["entropy"]]
                            for h in p["heads"] if h["layer"] in lay])

# Mistral's strongest English heads over all 32 layers, and whether they sit outside the trained slice.
mp = PROBE["mistral"]["heads"]
top_prev, top_ind = max(mp, key=lambda h: h["prev_token"]), max(mp, key=lambda h: h["induction"])
lay = slice_layers("mistral")
assert top_prev["layer"] not in lay and top_ind["layer"] not in lay, "Mistral boundary note no longer holds"
notes = dict(mistral=f"Boundary slice: top prev-token L{top_prev['layer']}H{top_prev['head']}, "
                     f"induction L{top_ind['layer']}H{top_ind['head']} fall outside.")


# ---------- Plate III: extrapolation ----------
def series(name, kind, evald, prefix=None):
    pts = [[int(k.split("_L")[1]) if prefix else int(k), v] for k, v in evald.items()
           if prefix is None or k.startswith(prefix)]
    return dict(name=name, kind=kind, pts=sorted(pts))


def scratch(arm, src=A2):
    return f"Scratch {src[arm]['trainable_params'] / 1e6:.1f}M"


def kparams(arm, src):
    return f"{src[arm]['trainable_params'] // 1000}k"


def base_series(base, key, name, kind):
    return series(name, kind, {L: d[key]["mse_second_half"] for L, d in BASE[base].items()})


curves = [
    dict(key="recall", title="1-Hop Recall", metric="bit error", train_max=config("llama_1a_mid_stats_s42")["train_max_len"],
         series=[series("Frozen", "frozen", A2["llama_1a_mid_stats_s42"]["final_eval"]),
                 series(scratch("mt_sweep_winner_base1M_randpos"), "scratch", A2["mt_sweep_winner_base1M_randpos"]["final_eval"]),
                 series("Row-shuffled", "control", A1["1a_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A1["1a_frt_rope"]["final_eval"]),
                 series("Bayes", "bayes", load(E2 / "arms" / "llama_1a_mid_stats_s42.json")["bayes_bit_error_floor"])]),
    dict(key="hop2", title="2-Hop Chasing", metric="bit error", train_max=config("llama_2hop_joint_mid_stats")["train_max_len"],
         series=[series("Frozen", "frozen", A2["llama_2hop_joint_mid_stats"]["final_eval"], "2hop"),
                 series(scratch("llama_2hop_joint_mt_rope_randpos"), "scratch", A2["llama_2hop_joint_mt_rope_randpos"]["final_eval"], "2hop")]),
    dict(key="c1a", title="Linear Regression", metric="MSE, second half", train_max=config("c1a_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "frozen", A2["c1a_llama_mid_stats"]["final_eval"]),
                 series("Qwen " + kparams("c1a_qwen_mid", A3), "qwen", A3["c1a_qwen_mid"]["final_eval"]),
                 series("Mistral " + kparams("c1a_mistral_mid", A3), "mistral", A3["c1a_mistral_mid"]["final_eval"]),
                 series(scratch("c1a_mt_rope_randpos"), "scratch", A2["c1a_mt_rope_randpos"]["final_eval"]),
                 series("Row-shuffled", "control", A2["c1a_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A2["c1a_llama_frt_rope"]["final_eval"]),
                 base_series("c1a_linear", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c1a_linear", "bayes_ridge_mse", "Bayes ridge", "bayes")]),
    dict(key="c1c", title="Nonlinear MLP", metric="MSE, second half", train_max=config("c1c_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "frozen", A2["c1c_llama_mid_stats"]["final_eval"]),
                 series(scratch("c1c_mt_rope_randpos"), "scratch", A2["c1c_mt_rope_randpos"]["final_eval"]),
                 series("Row-shuffled", "control", A2["c1c_llama_row_shuffle"]["final_eval"]),
                 base_series("c1c_nonlinear", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c1c_nonlinear", "bayes_ridge_mse", "Linear ridge", "control")]),
    dict(key="c2", title="Orthogonal Dynamics", metric="MSE, second half", train_max=config("c2_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "frozen", A2["c2_llama_mid_stats"]["final_eval"]),
                 series("Qwen " + kparams("c2_qwen_mid", A3), "qwen", A3["c2_qwen_mid"]["final_eval"]),
                 series("Mistral " + kparams("c2_mistral_mid", A3), "mistral", A3["c2_mistral_mid"]["final_eval"]),
                 series(scratch("c2_mt_rope_randpos"), "scratch", A2["c2_mt_rope_randpos"]["final_eval"]),
                 series("Row-shuffled", "control", A2["c2_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A2["c2_llama_frt_rope"]["final_eval"]),
                 base_series("c2_lds", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c2_lds", "online_rls_mse", "Online RLS", "bayes")]),
    dict(key="housing", title="Housing", metric="MSE, second half", train_max=config("real_cal_llama_mid_stats", E3)["train_max_len"],
         series=[series("Frozen Llama " + kparams("real_cal_llama_mid_stats", A3), "frozen", A3["real_cal_llama_mid_stats"]["final_eval"]),
                 series("Zero-shot Mistral " + kparams("c1a_mistral_mid", A3), "mistral", ZS_MISTRAL["per_length_mse_second_half"]),
                 series(scratch("real_cal_mt_rope", A3), "scratch", A3["real_cal_mt_rope"]["final_eval"]),
                 series(scratch("real_cal_mt_rope_randpos", A3) + " + RandPos", "scratch2", A3["real_cal_mt_rope_randpos"]["final_eval"]),
                 series("Row-shuffled", "control", A3["real_cal_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A3["real_cal_llama_frt_rope"]["final_eval"]),
                 base_series("cal_housing", "bayes_ridge_mse", "Bayes ridge", "bayes")]),
]


# ---------- Plate IV: depth and order (raw linear, 1-hop recall, longest length) ----------
def dot(name, arm, src, tag):
    L, v = last(src[arm]["final_eval"])
    return dict(name=name, L=L, v=v, src=f"{tag}/{arm}")


depth = {
    "Llama-3.1-8B": [dot("Early", "1a_frozen_early", A1, "exp1"), dot("Mid", "llama_1a_mid_s42", A2, "exp2"),
                     dot("Mid", "1a_frozen_mid", A1, "exp1"), dot("Late", "llama_1a_late_s42", A2, "exp2"),
                     dot("Reversed", "llama_1a_layer_reverse_s42", A2, "exp2"), dot("RowShuffle", "1a_row_shuffle", A1, "exp1")],
    "Qwen2.5-7B": [dot("Early", "qwen_1a_early_s42", A2, "exp2"), dot("Mid", "qwen_1a_mid_s42", A2, "exp2"),
                   dot("Late", "qwen_1a_late_s42", A2, "exp2"), dot("Reversed", "qwen_1a_layer_reverse_s42", A2, "exp2"),
                   dot("RowShuffle", "qwen_1a_row_shuffle_s42", A2, "exp2")],
}
slices = {m: S2["meta"][m]["slices"] for m in ["llama", "qwen"]}


# ---------- Plate V: docking (1-hop recall; rows ordered by residual std) ----------
def dock(label, model, corr, ab=None, intact=None):
    """corr: task-alignment correlations. ab: ablation block (intact and k=1 prev-token knockout from the same
    256-sample eval). intact: (L, value) from the arm's final_eval when no knockout was run."""
    if ab:
        L, b = last(ab["baseline"])
        g = ab["ablations"]["mean"]["1"]["top_prev_token"]
        ko, head = g["per_length"][str(L)], g["heads"][0]
    else:
        (L, b), ko, head = intact, None, None
    return dict(label=label, std=STD[model], L=L, base=b, ko=ko, head=head,
                prev=[corr["prev_token_vs_key_bind"]["rho"], corr["prev_token_vs_key_bind"]["p_value"]],
                ind=[corr["induction_vs_val_retrieval"]["rho"], corr["induction_vs_val_retrieval"]["p_value"]])


MM = MECH["mistral_1a_mech"]
docking = [dock("Mistral + stats", "mistral", MM["task_alignment_mid_stats"]["correlations"], MM["ablation"]),
           dock("Mistral raw", "mistral", MM["task_alignment_mid"]["correlations"], intact=last(A3["mistral_1a_mid"]["final_eval"])),
           *[dock(lab, mod, MECH[n]["task_alignment"]["correlations"], MECH[n]["ablation"]) for lab, mod, n in [
               ("Llama + stats", "llama", "llama_1a_mid_stats"), ("Llama raw", "llama", "llama_1a_mid"),
               ("Qwen raw", "qwen", "qwen_1a_mid"), ("Qwen + stats", "qwen", "qwen_1a_mid_stats")]]]

MODELS = {m: FAM[m]["model_id"].split("/")[1] for m in ["llama", "qwen", "mistral"]}
DATA = dict(models=MODELS, operator=operator, knock=knock, probes=probes, notes=notes, curves=curves, depth=depth,
            slices=slices, docking=docking)

# ---------- Parity: headline numbers (3 decimals) against the values read above ----------
r3 = lambda x: round(x, 3)
K = lambda m, t, k="1", g="prev": knock[m][t]["modes"]["mean"][k][g][0]
RND = lambda m, t, k="1": [r3(x) for x in knock[m][t]["modes"]["mean"][k]["rand"][:2]]
END = {(c["key"], s["name"]): s["pts"][-1][1] for c in curves for s in c["series"]}
DK = {d["label"]: d for d in docking}
EXPECT = [
    ("I housing MSE", operator["housing"]["value"], 0.505), ("I housing params", operator["housing"]["trainable"], 65537),
    ("I housing L14H26 critical", [14, 26] in [c[:2] for c in operator["housing"]["critical"]], True),
    ("II llama recall", [knock["llama"]["recall"]["base"], K("llama", "recall")], [0.059, 0.421]),
    ("II llama regression", [knock["llama"]["regression"]["base"], K("llama", "regression")], [0.132, 0.873]),
    ("II llama dynamics", [knock["llama"]["dynamics"]["base"], K("llama", "dynamics")], [0.130, 0.901]),
    ("II llama housing", [knock["llama"]["housing"]["base"], K("llama", "housing")], [0.509, 0.991]),
    ("II llama housing rand", RND("llama", "housing"), [0.508, 0.001]),
    ("II qwen recall", [knock["qwen"]["recall"]["base"], K("qwen", "recall")], [0.052, 0.392]),
    ("II qwen regression", [knock["qwen"]["regression"]["base"], K("qwen", "regression"), K("qwen", "regression", "8", "ind")], [0.142, 0.652, 0.796]),
    ("II qwen regression rand", RND("qwen", "regression"), [0.144, 0.003]),
    ("II qwen dynamics", [knock["qwen"]["dynamics"]["base"], K("qwen", "dynamics"), K("qwen", "dynamics", "8", "ind")], [0.136, 0.785, 0.831]),
    ("II qwen dynamics rand", RND("qwen", "dynamics"), [0.141, 0.009]),
    ("II qwen housing", [knock["qwen"]["housing"]["base"], K("qwen", "housing"), K("qwen", "housing", "2"), K("qwen", "housing", "8", "ind")], [0.593, 0.837, 0.994, 0.947]),
    ("II qwen housing rand", RND("qwen", "housing"), [0.588, 0.012]),
    ("II mistral recall", [knock["mistral"]["recall"]["base"], K("mistral", "recall", "16", "ind")], [0.070, 0.142]),
    ("II mistral regression/dynamics/housing", [knock["mistral"][t]["base"] for t in ["regression", "dynamics", "housing"]], [0.141, 0.301, 0.553]),
    ("III housing", [END[("housing", n)] for n in ["Frozen Llama 65k", "Zero-shot Mistral 57k", "Scratch 4.2M", "Scratch 4.2M + RandPos",
                                                    "Bayes ridge", "Row-shuffled", "Random init"]],
     [0.505, 0.543, 0.551, 0.421, 0.414, 1.028, 1.034]),
    ("III c1a/c2 Qwen, Mistral", [END[("c1a", "Qwen 50k")], END[("c2", "Qwen 50k")], END[("c1a", "Mistral 57k")], END[("c2", "Mistral 57k")]],
     [0.150, 0.142, 0.147, 0.311]),
    ("V std", [STD[m] for m in ["mistral", "llama", "qwen"]], [0.048, 0.102, 2.311]),
    ("V mistral raw", [DK["Mistral raw"][k] for k in ["base"]] + [DK["Mistral raw"]["ind"][0], DK["Mistral raw"]["prev"][0]], [0.411, 0.123, -0.162]),
    ("V mistral + stats", [DK["Mistral + stats"]["base"], DK["Mistral + stats"]["ind"][0], DK["Mistral + stats"]["prev"][0]], [0.070, 0.637, 0.606]),
    ("V llama raw", [DK["Llama raw"]["base"], DK["Llama raw"]["ind"][0]], [0.094, 0.109]),
    ("V llama + stats", [DK["Llama + stats"]["base"], DK["Llama + stats"]["ind"][0], DK["Llama + stats"]["ko"]], [0.059, 0.554, 0.421]),
    ("V qwen raw", [DK["Qwen raw"]["base"], DK["Qwen raw"]["ko"]], [0.052, 0.392]),
    ("V qwen + stats", DK["Qwen + stats"]["base"], 0.267),
]
for name, got, want in EXPECT:
    g = [r3(x) for x in got] if isinstance(got, list) else r3(got) if isinstance(got, float) else got
    assert g == want, f"parity {name}: disk {g} != expected {want}"
print(f"parity: {len(EXPECT)} checks OK")

CSS = """
:root{--paper:#F7F5F0;--sheet:#FCFBF8;--ink:#141413;--gr:#5E5B55;--rule:#DFDCD4;--blue:#1B3B6F;--red:#C83E2B;
--ctrl:#9B968C;--forest:#2F6B4F;--tint:#EFECE4;--serif:'Iowan Old Style','Palatino Linotype',Georgia,serif;
--sans:-apple-system,'Helvetica Neue',Helvetica,sans-serif;--mono:'SF Mono','JetBrains Mono',ui-monospace,monospace}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--paper);color:var(--ink);font:14px/1.4 var(--sans);-webkit-font-smoothing:antialiased}
main{max-width:1280px;margin:0 auto;padding:88px 72px 120px}
header{display:grid;grid-template-columns:240px 1fr;gap:56px;padding-bottom:56px}
h1{font:400 64px/1 var(--serif);letter-spacing:-.01em;grid-column:2}
.sub{grid-column:2;font:italic 22px/1.3 var(--serif);color:var(--gr);margin-top:18px}
.facts{grid-column:2;font:12px var(--mono);color:var(--gr);margin-top:22px;letter-spacing:.02em}
section{display:grid;grid-template-columns:240px 1fr;gap:56px;border-top:1px solid var(--rule);padding:48px 0 56px}
.num{font:400 15px var(--serif);color:var(--gr);letter-spacing:.12em}
h2{font:400 28px/1.15 var(--serif);margin-top:10px}
.line{font-size:13px;color:var(--gr);margin-top:14px;max-width:220px}
.ctl{display:flex;flex-wrap:wrap;gap:6px 28px;margin-bottom:22px;font-size:13px}
.ctl span{display:inline-flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
.ctl i{font:normal 10px var(--sans);text-transform:uppercase;letter-spacing:.12em;color:var(--ctrl)}
button{white-space:nowrap;font:inherit;background:none;border:0;color:var(--gr);cursor:pointer;padding:2px 0;border-bottom:1px solid transparent}
button:hover{color:var(--ink)}
button.on{color:var(--ink);border-bottom-color:var(--ink)}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font:11px var(--sans);fill:var(--gr)}
svg .m{font-family:var(--mono);font-variant-numeric:tabular-nums}
svg .k{fill:var(--ink)}
.read{font:12px var(--mono);font-variant-numeric:tabular-nums;color:var(--gr);min-height:18px;margin-top:14px;white-space:pre}
.big{font:400 40px var(--mono);font-variant-numeric:tabular-nums;color:var(--ink);letter-spacing:-.02em}
.cell{cursor:crosshair}
@media (prefers-reduced-motion:reduce){animateMotion{display:none}}
"""

JS = r"""
const D=JSON.parse(document.getElementById('data').textContent);
const NS='http://www.w3.org/2000/svg',C={blue:'#1B3B6F',red:'#C83E2B',ink:'#141413',gr:'#5E5B55',rule:'#DFDCD4',ctrl:'#9B968C',forest:'#2F6B4F',tint:'#EFECE4'};
const $=s=>document.querySelector(s);
function E(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)k==='text'?e.textContent=a[k]:e.setAttribute(k,a[k]);p&&p.appendChild(e);return e}
function svg(host,w,h){host.innerHTML='';return E('svg',{viewBox:`0 0 ${w} ${h}`},host)}
const f=(x,d=3)=>x.toFixed(d),pct=x=>(100*x).toFixed(1)+'%',int=x=>x.toLocaleString('en-US');
function tabs(host,label,opts,get,set){const s=document.createElement('span');if(label){const i=document.createElement('i');i.textContent=label;s.appendChild(i)}
 for(const [v,t] of opts){const b=document.createElement('button');b.textContent=t;b.className=get()===v?'on':'';
  b.onclick=()=>{set(v);[...s.querySelectorAll('button')].forEach(x=>x.className=x===b?'on':'')};s.appendChild(b)}host.appendChild(s);return s}
const TN={recall:'Recall',regression:'Regression',dynamics:'Dynamics',housing:'Housing'};

/* ---------- I ---------- */
const P1={t:'recall'};
function plate1(){
 const o=D.operator[P1.t],W=900,H=285,s=svg($('#p1'),W,H),y0=118,bx=300,bw=420,col=bw/6;
 const path=`M20 ${y0} H880`;E('path',{d:path,stroke:C.rule,fill:'none'},s);
 [[20,'input'],[880,'output']].forEach(([x,t],i)=>{E('circle',{cx:x,cy:y0,r:3,fill:C.ink},s);E('text',{x,y:y0+24,'text-anchor':i?'end':'start',text:t},s)});
 [[160,'Linear'],[800,'Linear']].forEach(([x,t])=>{E('rect',{x:x-26,y:y0-34,width:52,height:68,fill:'#FCFBF8',stroke:C.blue},s);E('text',{x,y:y0+4,'text-anchor':'middle',class:'k',text:t},s)});
 E('text',{x:480,y:y0+156,'text-anchor':'middle',class:'m',text:`${int(o.trainable)} trained  ·  ${int(o.frozen)} frozen`},s);
 E('path',{d:`M134 ${y0+44} v6 H826 v-6`,fill:'none',stroke:C.ctrl},s);
 E('rect',{x:bx,y:y0-92,width:bw,height:184,fill:'#FCFBF8',stroke:C.ink},s);
 const crit=new Map(o.critical.map(([l,h,v])=>[l+'_'+h,v])),al=new Set(o.align.map(([l,h])=>l+'_'+h));
 const layers=D.slices.llama.mid,nl=layers[1]-layers[0]+1,pos={};
 for(let i=0;i<nl;i++){const L=layers[0]+i,cx=bx+col*i+col/2;
  E('text',{x:cx,y:y0-100,'text-anchor':'middle',class:'m',text:'L'+L},s);
  for(let h=0;h<32;h++){const y=y0-84+h*5.25,key=L+'_'+h;pos[key]=[cx,y+1.5];
   E('rect',{x:cx-18,y,width:36,height:3,fill:crit.has(key)?C.red:al.has(key)?C.blue:C.rule},s);
  }}
 o.critical.forEach(([l,h],i)=>E('text',{x:bx+col*(l-layers[0])+col/2,y:y0+108+i*15,'text-anchor':'middle',class:'m',style:'fill:'+C.red,text:`L${l}H${h}`},s));
 o.critical.forEach(([l,h])=>o.align.forEach(([l2,h2])=>{const a=pos[l+'_'+h],b=pos[l2+'_'+h2];
   E('path',{d:`M${a[0]+18} ${a[1]} C${(a[0]+b[0])/2} ${a[1]},${(a[0]+b[0])/2} ${b[1]},${b[0]-18} ${b[1]}`,fill:'none',stroke:C.red,'stroke-width':.75,opacity:.6},s)}));
 const p=E('circle',{r:2.5,fill:C.blue},s);E('animateMotion',{dur:'3.2s',repeatCount:'indefinite',path},p);
 $('#p1m').innerHTML=`<span class="big">${o.metric==='bit error'?pct(o.value):f(o.value)}</span>`+
  `<div class="read">${o.metric}  ·  L=${o.L}  ·  trained L≤${o.train_max}${o.seeds.length?'  ·  seeds '+o.seeds.map(x=>f(x)).join(' '):''}</div>`;
}
tabs($('#c1'),'',Object.entries(TN),()=>P1.t,v=>{P1.t=v;plate1()});

/* ---------- II ---------- */
const P2={m:'llama',t:'recall',mode:'mean',g:'prev',k:'1',hover:null};
function plate2(){
 const pr=D.probes[P2.m],K=D.knock[P2.m][P2.t],row=P2.k==='0'?null:K.modes[P2.mode][P2.k]||null;
 const W=900,nh=pr.n,cw=(W-60)/nh,ch=22,s=svg($('#p2'),W,6*ch+34),gi=P2.g==='prev'?3:2;
 const mx=Math.max(...pr.heads.map(h=>h[gi])),hit=new Set(row?row[P2.g][1].map(([l,h])=>l+'_'+h):[]);
 pr.heads.forEach(hd=>{const [L,H]=hd,r=L-pr.layers[0],x=60+H*cw,y=r*ch,key=L+'_'+H,on=hit.has(key);
  const c=E('rect',{x:x+1,y:y+1,width:cw-2,height:ch-2,fill:on?C.red:C.ink,'fill-opacity':on?1:.04+.9*hd[gi]/mx,class:'cell'},s);
  c.onmouseenter=()=>{$('#r2').textContent=`L${L}H${H}   induction ${f(hd[2])}   prev-token ${f(hd[3])}   dup-token ${f(hd[4])}   entropy ${f(hd[5],2)}`}});
 pr.layers.forEach((L,r)=>E('text',{x:50,y:r*ch+15,'text-anchor':'end',class:'m',text:'L'+L},s));
 for(let H=0;H<nh;H+=4)E('text',{x:60+H*cw+cw/2,y:6*ch+16,'text-anchor':'middle',class:'m',text:'H'+H},s);
 s.onmouseleave=()=>{$('#r2').textContent=''};
 // comparison
 const b=svg($('#p2b'),W,150),x0=170,x1=W-90,top=Math.max(K.chance,K.base,row?row[P2.g][0]:0,row?row.rand[0]+row.rand[1]:0)*1.05,X=v=>x0+(x1-x0)*v/top;
 E('line',{x1:x0,x2:x1,y1:128,y2:128,stroke:C.rule},b);
 for(const t of [0,top/2,top].map(v=>+v.toFixed(2)))E('text',{x:X(t),y:144,'text-anchor':'middle',class:'m',text:t},b);
 E('line',{x1:X(K.chance),x2:X(K.chance),y1:8,y2:128,stroke:C.forest,'stroke-dasharray':'1 3'},b);
 E('text',{x:X(K.chance),y:4,'text-anchor':'middle',fill:C.forest,style:'fill:'+C.forest,text:K.chance_name},b);
 const R=(y,lab,v,col)=>{E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:lab},b);
  E('line',{x1:X(0),x2:X(v),y1:y,y2:y,stroke:col,'stroke-width':1},b);E('circle',{cx:X(v),cy:y,r:4,fill:col},b);
  E('text',{x:X(v)+10,y:y+4,class:'m k',text:f(v)},b)};
 R(30,'Intact',K.base,C.blue);
 if(row){const heads=row[P2.g][1].map(([l,h])=>`L${l}H${h}`);
  R(64,heads.length>2?`${heads.length} heads`:heads.join(' + '),row[P2.g][0],C.red);
  const [m,sd,dr]=row.rand,y=98;E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:'Random ×'+dr.length},b);
  E('rect',{x:X(m-sd),y:y-6,width:Math.max(1,X(m+sd)-X(m-sd)),height:12,fill:C.tint},b);
  dr.forEach(d=>E('line',{x1:X(d),x2:X(d),y1:y-6,y2:y+6,stroke:C.ctrl},b));
  E('text',{x:X(m+sd)+10,y:y+4,class:'m',text:`${f(m)} ± ${f(sd)}`},b)}
 $('#r2b').textContent=`${K.backbone}  ·  ${P2.t==='recall'?'bit error':'MSE, second half'}  ·  L=${K.L}  ·  ${P2.mode}-ablated`+(P2.k!=='0'&&!row?`  ·  k=${P2.k} not run`:'');
 $('#n2').textContent=D.notes[P2.m]||'';
}
const c2=$('#c2'),re2=k=>v=>{P2[k]=v;plate2()};
tabs(c2,'model',Object.keys(D.probes).map(m=>[m,D.models[m]]),()=>P2.m,re2('m'));
tabs(c2,'task',Object.entries(TN),()=>P2.t,re2('t'));
tabs(c2,'ablation',[['mean','Mean'],['zero','Zero']],()=>P2.mode,re2('mode'));
tabs(c2,'group',[['prev','PrevToken'],['ind','Induction']],()=>P2.g,re2('g'));
tabs(c2,'k',['0','1','2','4','8','16'].map(k=>[k,k]),()=>P2.k,re2('k'));

/* ---------- III ---------- */
const P3={i:0};
const STY={frozen:[C.blue,2,''],qwen:[C.blue,1,'6 3'],mistral:[C.blue,1,'1.5 2.5'],scratch:[C.ink,1,''],scratch2:[C.ink,1,'6 3'],control:[C.ctrl,1,'4 3'],bayes:[C.forest,1.25,'1 3']};
function plate3(){
 const c=D.curves[P3.i],W=900,H=380,l=56,r=170,t=16,bt=44,s=svg($('#p3'),W,H);
 const xs=[...new Set(c.series.flatMap(q=>q.pts.map(p=>p[0])))].sort((a,b)=>a-b);
 const lx=Math.log(xs[0]),hx=Math.log(xs[xs.length-1]),X=v=>l+(W-l-r)*(Math.log(v)-lx)/(hx-lx);
 const top=Math.max(...c.series.flatMap(q=>q.pts.map(p=>p[1])))*1.08,Y=v=>H-bt-(H-bt-t)*v/top;
 E('rect',{x:X(xs[0]),y:t,width:X(Math.min(c.train_max,xs[xs.length-1]))-X(xs[0]),height:H-bt-t,fill:C.tint},s);
 E('text',{x:X(xs[0])+6,y:t+14,text:'train'},s);E('text',{x:X(xs[xs.length-1])-6,y:t+14,'text-anchor':'end',text:'unseen lengths'},s);
 E('line',{x1:l,x2:W-r,y1:H-bt,y2:H-bt,stroke:C.rule},s);
 xs.forEach(v=>E('text',{x:X(v),y:H-bt+18,'text-anchor':'middle',class:'m',text:v},s));
 E('text',{x:W-r,y:H-6,'text-anchor':'end',text:'sequence length'},s);
 const yt=[0,top/3,2*top/3].map(v=>+v.toPrecision(2));
 yt.forEach(v=>{E('line',{x1:l,x2:W-r,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 E('text',{x:l,y:t-4,text:c.metric},s);
 const ends=[];
 c.series.forEach(q=>{const [col,w,da]=STY[q.kind];
  E('path',{d:q.pts.map((p,i)=>(i?'L':'M')+X(p[0])+' '+Y(p[1])).join(' '),fill:'none',stroke:col,'stroke-width':w,'stroke-dasharray':da},s);
  if(q.kind==='frozen'||q.kind==='scratch')q.pts.forEach(p=>E('circle',{cx:X(p[0]),cy:Y(p[1]),r:q.kind==='frozen'?3:2,fill:col},s));
  const p=q.pts[q.pts.length-1];ends.push({y:Y(p[1]),q,col,v:p[1]})});
 ends.sort((a,b)=>a.y-b.y);for(let i=1;i<ends.length;i++)ends[i].y=Math.max(ends[i].y,ends[i-1].y+14);
 const over=ends.length?ends[ends.length-1].y-(H-bt):0;if(over>0)ends.forEach(e=>e.y-=over);
 for(let i=ends.length-2;i>=0;i--)ends[i].y=Math.min(ends[i].y,ends[i+1].y-14);
 ends.forEach(e=>E('text',{x:W-r+10,y:e.y+4,fill:e.col,style:`fill:${e.col}`,text:`${e.q.name}  ${f(e.v)}`},s));
 const cross=E('line',{y1:t,y2:H-bt,stroke:C.ink,'stroke-width':.5,opacity:0},s);
 const ov=E('rect',{x:l,y:t,width:W-l-r,height:H-bt-t,fill:'transparent'},s);
 ov.onmousemove=ev=>{const pt=s.createSVGPoint();pt.x=ev.clientX;pt.y=ev.clientY;const u=pt.matrixTransform(s.getScreenCTM().inverse());
  const v=xs.reduce((a,b)=>Math.abs(X(b)-u.x)<Math.abs(X(a)-u.x)?b:a);cross.setAttribute('x1',X(v));cross.setAttribute('x2',X(v));cross.setAttribute('opacity',1);
  $('#r3').textContent=`L=${v}   `+c.series.map(q=>{const p=q.pts.find(p=>p[0]===v);return p?`${q.name} ${f(p[1])}`:null}).filter(Boolean).join('   ')};
 ov.onmouseleave=()=>{cross.setAttribute('opacity',0);$('#r3').textContent=''};
}
tabs($('#c3'),'',D.curves.map((c,i)=>[i,`${c.title} (L${c.train_max}→${Math.max(...c.series[0].pts.map(p=>p[0]))})`]),()=>P3.i,v=>{P3.i=v;plate3()});

/* ---------- IV ---------- */
function plate4(){
 const W=900,ms=Object.keys(D.depth),pw=(W-110)/ms.length,names=['Early','Mid','Late','Reversed','RowShuffle'],rh=42,H=names.length*rh+56,s=svg($('#p4'),W,H);
 names.forEach((n,i)=>E('text',{x:0,y:30+i*rh+4,class:'k',text:n},s));
 ms.forEach((m,j)=>{const x0=110+j*pw+10,x1=x0+pw-60,X=v=>x0+(x1-x0)*v/.5;
  E('text',{x:x0,y:8,class:'k',text:m},s);
  E('line',{x1:X(.5),x2:X(.5),y1:16,y2:H-36,stroke:C.ctrl,'stroke-dasharray':'4 3'},s);
  E('line',{x1:X(0),x2:X(0),y1:16,y2:H-36,stroke:C.forest,'stroke-dasharray':'1 3'},s);
  [0,.25,.5].forEach(v=>E('text',{x:X(v),y:H-20,'text-anchor':'middle',class:'m',text:v},s));
  E('text',{x:X(.5),y:H-4,'text-anchor':'middle',text:'chance'},s);E('text',{x:X(0),y:H-4,'text-anchor':'middle',fill:C.forest,style:'fill:'+C.forest,text:'Bayes'},s);
  const seen={};D.depth[m].forEach(d=>{const i=names.indexOf(d.name),o=seen[d.name]=(seen[d.name]||0)+1,y=30+i*rh+(o-1)*16,ex=d.src.startsWith('exp1');
   const col=d.name==='RowShuffle'?C.ctrl:C.blue;
   E('line',{x1:X(.5),x2:X(d.v),y1:y,y2:y,stroke:col},s);
   const c=E('circle',{cx:X(d.v),cy:y,r:4,fill:ex?'#F7F5F0':col,stroke:col,'stroke-width':1.25},s);
   E('text',{x:X(d.v)-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.v)},s);
   c.onmouseenter=()=>{$('#r4').textContent=`${m}  ${d.name}  bit error ${f(d.v,4)} at L=${d.L}   ${d.src}`}})});
 s.onmouseleave=()=>{$('#r4').textContent=''};
}

/* ---------- V ---------- */
function plate5(){
 const W=900,R=D.docking,rh=44,H=R.length*rh+60,s=svg($('#p5'),W,H),cols=[[170,380,'ρ  prev-token · key-bind',d=>d.prev,1],[420,630,'ρ  induction · value-retrieval',d=>d.ind,1],[670,840,'bit error  intact → knockout',null,.5]];
 cols.forEach(([a,b,t,g,mx])=>{const X=v=>a+(b-a)*v/mx;E('text',{x:a,y:10,class:'k',text:t},s);
  E('line',{x1:a,x2:b,y1:H-40,y2:H-40,stroke:C.rule},s);[0,mx/2,mx].forEach(v=>E('text',{x:X(v),y:H-24,'text-anchor':'middle',class:'m',text:v},s));
  R.forEach((d,i)=>{const y=40+i*rh;E('line',{x1:a,x2:b,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
   if(g){const [rho,p]=g(d);E('circle',{cx:X(rho),cy:y,r:4.5,fill:C.blue},s);E('text',{x:X(rho)+(rho>.8*mx?-10:10),y:y-8,'text-anchor':rho>.8*mx?'end':'start',class:'m k',text:f(rho)},s);
    E('rect',{x:X(rho)-8,y:y-8,width:16,height:16,fill:'transparent'},s).onmouseenter=()=>{$('#r5').textContent=`${d.label}   ρ ${f(rho)}   permutation p ${f(p,4)}`}}
   else{const ko=d.ko===null?d.base:d.ko;E('line',{x1:X(d.base),x2:X(ko),y1:y,y2:y,stroke:C.red,'stroke-width':1},s);E('circle',{cx:X(d.base),cy:y,r:4,fill:'#F7F5F0',stroke:C.ink},s);
    if(d.ko!==null){E('circle',{cx:X(ko),cy:y,r:4.5,fill:C.red},s);E('text',{x:X(ko)+8,y:y+4,class:'m k',text:f(ko)},s);
     E('text',{x:X(Math.min(d.base,ko))-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.base)},s)}
    else E('text',{x:X(d.base)-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.base)},s);
    E('rect',{x:a,y:y-10,width:b-a,height:20,fill:'transparent'},s).onmouseenter=()=>{$('#r5').textContent=d.ko===null?`${d.label}   intact ${f(d.base)} at L=${d.L}   no knockout run`:`${d.label}   L${d.head[0]}H${d.head[1]} mean-ablated   ${f(d.base)} → ${f(d.ko)} at L=${d.L}`}}})});
 R.forEach((d,i)=>{const y=40+i*rh;E('text',{x:0,y:y+1,class:'k',text:d.label},s);E('text',{x:0,y:y+15,class:'m',text:'resid. std '+d.std.toPrecision(3)},s)});
 s.onmouseleave=()=>{$('#r5').textContent=''};
}
plate1();plate2();plate3();plate4();plate5();

/* Layout self-check: open with #check. Renders every state, reports text overlap and clipping in body[data-check]. */
if(location.hash==='#check'){const bad=[];
 const scan=tag=>document.querySelectorAll('svg').forEach((s,si)=>{const vb=s.viewBox.baseVal,ts=[...s.querySelectorAll('text')].map(t=>[t,t.getBBox()]);
  ts.forEach(([t,b])=>{if(b.x<-1||b.y<-14||b.x+b.width>vb.width+1||b.y+b.height>vb.height+1)bad.push(`${tag} clip svg${si} "${t.textContent}"`)});
  for(let i=0;i<ts.length;i++)for(let j=i+1;j<ts.length;j++){const a=ts[i][1],b=ts[j][1];
   if(a.x<b.x+b.width-1&&b.x<a.x+a.width-1&&a.y<b.y+b.height-1&&b.y<a.y+a.height-1)bad.push(`${tag} overlap svg${si} "${ts[i][0].textContent}" / "${ts[j][0].textContent}"`)}});
 for(const t of Object.keys(TN)){P1.t=t;plate1();scan('I:'+t)}P1.t='recall';plate1();
 for(const m of Object.keys(D.probes))for(const t of Object.keys(TN))for(const mode of ['mean','zero'])for(const g of ['prev','ind'])for(const k of ['0','1','2','4','8','16']){Object.assign(P2,{m,t,mode,g,k});plate2();scan(`II:${m}/${t}/${mode}/${g}/${k}`)}
 Object.assign(P2,{m:'llama',t:'recall',mode:'mean',g:'prev',k:'1'});plate2();
 D.curves.forEach((c,i)=>{P3.i=i;plate3();scan('III:'+c.key)});P3.i=0;plate3();
 document.body.dataset.check=bad.length?bad.join(' | '):'OK'}
"""


def plate(n, title, line, body):
    return (f'<section><div><div class="num">{n}</div><h2>{title}</h2><p class="line">{line}</p></div>'
            f'<div>{body}</div></section>')


facts = " · ".join(MODELS[m].removeprefix("Meta-") for m in ["llama", "qwen", "mistral"]) + " · 0 frozen grad"
HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Borrowed Geometry</title><style>{CSS}</style></head><body><main>
<header><h1>Borrowed Geometry</h1><p class="sub">One frozen English circuit computes four non-language worlds.</p><p class="facts">{facts}</p></header>
{plate("I", "The Operator", "Linear in, six frozen layers, linear out.",
       '<div class="ctl" id="c1"></div><div id="p1"></div><div id="p1m"></div>')}
{plate("II", "Single-Head Knockout", "In Llama and Qwen, one English previous-token head carries every task.",
       '<div class="ctl" id="c2"></div><div id="p2"></div><div class="read" id="r2"></div><div id="p2b" style="margin-top:28px"></div><div class="read" id="r2b"></div><div class="read" id="n2"></div>')}
{plate("III", "Extrapolation", "Shaded: training lengths.",
       '<div class="ctl" id="c3"></div><div id="p3"></div><div class="read" id="r3"></div>')}
{plate("IV", "Depth &amp; Order", "Bit error at L=60. Stems run from chance.",
       '<div id="p4"></div><div class="read" id="r4"></div>')}
{plate("V", "Circuit Docking", "Stats matching docks small residual std, breaks large.",
       '<div id="p5"></div><div class="read" id="r5"></div>')}
</main><script type="application/json" id="data">{json.dumps(DATA, separators=(",", ":"))}</script>
<script>{JS}</script></body></html>
"""
OUT.write_text(HTML)
print(f"wrote {OUT} ({len(HTML):,} bytes)")
