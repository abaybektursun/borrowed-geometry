#!/usr/bin/env python3
"""Build visual/index.html for Borrowed Geometry from the result JSONs on disk.

Sources (all under studies/borrowed_geometry/):
  results/exp1_llama31_8b/summary.json
  results/exp2_full/summary.json, probes/, mech/, baselines/, arms/*.json (configs)
  results/exp3_full/summary.json, probes/, mech/, baselines/, evals/, arms/*.json
  results/exp4_full/summary_box{1,2,3}.json (meta), probes/, mech/, baselines/, arms/*.json
  results/exp5_full/summary_box{1,2,3}.json (meta), probes/, mech/, baselines/l5_s5.json, arms/*.json
  results/exp6_full/arms/, whitebox/sufficiency_*.json, stitch/topo_*.json, probes/, emergence/, universality/summary_6c.json,
    baselines/bidir_masked.json
  results/exp7_full/referee/protgpt2_control.json, baselines/physics_baselines.json, physics/scale_*.json, autopsy/autopsy_*_p2.json,
    stitch/physics_stitch.json, demos/lorenz_trajectories.json (demos/arm_trajectories.json is not shown)
  results/exp8_full/triangle/edge_*.json, tomography/tomo_edge_*.json, rosetta/rosetta_*.json (Plate XI; adapters_*, tomo_rosetta_*,
    probes/ and summary.json are not shown)
  results/exp9_full/compiler/, stitch/synth_to_*.json, robotics/baselines_*, eval_*_{pretrained,row_shuffle,random_init}, demo_*.json (Plate XII)
  results/exp10a/summary.json, carve/carving_audit.json, transfer/transfer_*.json, tomography/crystal_tomography.json (Plate XIII)
  results/exp10b/compiler/pretrain_*.json, compiler/curve_*.jsonl, stitch/stage2_to_*.json (Plate XIII)
  results/exp11a/ppl/symmetric_wikitext_ppl.json, transfer/transfer_*.json, stitch/attn_crystal_stitches.json, robotics/arm2link_*.json (Plate XIV)
  results/exp11b/compiler/transfer_ar_assoc_d512_*.json, ablation/causal_head_knockout.json (Plate XIV)
The Exp 5 decoder-reuse readout (geometry/metric3_*) is retracted (init_seed=42 RNG collision) and not shown.
  results/exp3_full/job.log: Llama and Mistral residual std_mean at the slice entry (printed by run_exp3.py,
    saved in no JSON). Qwen's std_mean comes from RESULTS.md (exp2 log line), since exp3 ran Qwen without stats.
Every continuous baseline uses mse_second_half, the metric of final_eval and per_length_mse_second_half.
"""

import json
import math
import re
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
E1 = STUDY / "results" / "exp1_llama31_8b"
E2 = STUDY / "results" / "exp2_full"
E3 = STUDY / "results" / "exp3_full"
E4 = STUDY / "results" / "exp4_full"
E5 = STUDY / "results" / "exp5_full"
E6 = STUDY / "results" / "exp6_full"
E7 = STUDY / "results" / "exp7_full"
E8 = STUDY / "results" / "exp8_full"
E9 = STUDY / "results" / "exp9_full"
E10A = STUDY / "results" / "exp10a"
E10B = STUDY / "results" / "exp10b"
E11A = STUDY / "results" / "exp11a"
E11B = STUDY / "results" / "exp11b"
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
MECH |= {n: load(E4 / "mech" / f"{n}.json") for n in [
    "mistral_L15_20_1a_mech", "gemma4_31b_1a_mech", "c1a_gemma4_31b_mech", "c1a_qwen_32b_mech", "l4b_qwen_32b_mech"]}
META4 = {k: v for i in [1, 2, 3] for k, v in load(E4 / f"summary_box{i}.json")["meta"].items()
         if isinstance(v, dict) and "model_id" in v}
A4 = {f.stem: load(f) for f in (E4 / "arms").glob("*.json")}
META5 = {k: v for i in [1, 2, 3] for k, v in load(E5 / f"summary_box{i}.json")["meta"].items()
         if isinstance(v, dict) and "model_id" in v}
A5 = {f.stem: load(f) for f in (E5 / "arms").glob("*.json")}
MECH |= {n: load(E5 / "mech" / f"{n}.json") for n in ["c1a_qwen_72b_mech", "l4b_qwen_72b_mech"]}
PROBE = {m: load(E2 / "probes" / f"{m}_english_probe.json") for m in ["llama", "qwen"]}
PROBE["mistral"] = load(E3 / "probes" / "mistral_english_probe.json")
PROBE |= {m: load(E4 / "probes" / f"{m}_english_probe.json") for m in ["mistral_shift", "gemma4_31b", "qwen_32b"]}
PROBE["qwen_72b"] = load(E5 / "probes" / "qwen_72b_english_probe.json")
BASE = {n: load(E2 / "baselines" / f"{n}.json")["by_length"] for n in ["c1a_linear", "c1c_nonlinear", "c2_lds"]}
BASE["cal_housing"] = load(E3 / "baselines" / "real_cal_housing.json")["by_length"]
BASE |= {n: load(E4 / "baselines" / f"{n}.json")["by_length"] for n in ["l4_bilinear", "l4_slds"]}
BASE["l5_s5"] = load(E5 / "baselines" / "l5_s5.json")["by_length"]
ZS_MISTRAL = load(E3 / "evals" / "zs_mistral_c1a_real_tabular.json")["models"]["c1a_mistral_mid"]["datasets"]["cal_housing"]
A6 = {f.stem: load(f) for f in (E6 / "arms").glob("*.json")}
TOPO = {n: load(E6 / "stitch" / f"topo_{n}.json") for n in ["gemma31b_vs_qwen32b", "llama8b_vs_qwen7b"]}
SUFF = {f.stem.removeprefix("sufficiency_"): load(f) for f in (E6 / "whitebox").glob("sufficiency_*.json")}
PROBE6 = {m: load(E6 / "probes" / f"{m}_english_probe.json") for m in ["llama_8b", "qwen_7b", "qwen_32b"]}
UNIV = load(E6 / "universality" / "summary_6c.json")["models"]
BIDIR = load(E6 / "baselines" / "bidir_masked.json")
TSTITCH = load(E6 / "emergence" / "olmo2_temporal_stitch_to_qwen7b.json")
GPT2 = load(E7 / "referee" / "protgpt2_control.json")["models"]
PBASE = load(E7 / "baselines" / "physics_baselines.json")
PSCALE = {m: load(E7 / "physics" / f"scale_{m}.json") for m in ["qwen_0p5b", "qwen_7b", "qwen_32b", "qwen_72b", "llama_70b"]}
PAUT = load(E7 / "autopsy" / "autopsy_qwen_72b_p2.json")
PSTITCH = load(E7 / "stitch" / "physics_stitch.json")
LORENZ = load(E7 / "demos" / "lorenz_trajectories.json")
EDGE = {e: load(E8 / "triangle" / f"edge_{e}.json")["tasks"] for e in ["1", "2a", "2b", "3"]}
TOMO = {e: load(E8 / "tomography" / f"tomo_edge_{e}.json") for e in ["1_c1a", "1_c2", "1_p2", "2a_c1a", "2b_c1a", "3_c1a"]}
ROSETTA = {n: load(E8 / "rosetta" / f"rosetta_{n}.json")["directions"]
           for n in ["llama_8b__qwen_7b", "qwen_7b__mistral_7b", "qwen_7b__mamba_7b", "qwen_7b__olmo2_genesis"]}

FAM = {m: S2["meta"][m] for m in ["llama", "qwen"]} | {"mistral": S3["meta"]["mistral"]} | META4 | {"qwen_72b": META5["qwen_72b"]}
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

PRE9 = {f.stem.removeprefix("pretrain_"): load(f) for f in (E9 / "compiler").glob("pretrain_*.json")}
TR9 = {f.stem.removeprefix("transfer_"): load(f) for f in (E9 / "compiler").glob("transfer_*.json")}
STITCH9 = {t: load(E9 / "stitch" / f"synth_to_{t}.json") for t in ["qwen", "protgpt2"]}
ENVS9 = ["quad2d", "arm2link"]
BASE9 = {e: load(E9 / "robotics" / f"baselines_{e}.json") for e in ENVS9}
DEMO9 = {e: load(E9 / "robotics" / f"demo_{e}.json") for e in ENVS9}
EVAL9 = {(e, b): load(E9 / "robotics" / f"eval_{e}_{b}.json") for e in ENVS9 for b in [
    "qwen_7b_pretrained", "qwen_7b_row_shuffle", "qwen_7b_random_init", "protgpt2_pretrained", "protgpt2_row_shuffle"]}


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
    "mistral_shift": {"recall": ("mistral_L15_20_1a_mech", None)},
    "gemma4_31b": {"recall": ("gemma4_31b_1a_mech", None), "regression": ("c1a_gemma4_31b_mech", "c1a_linear")},
    "qwen_32b": {"regression": ("c1a_qwen_32b_mech", "c1a_linear"), "bilinear": ("l4b_qwen_32b_mech", "l4_bilinear")},
    "qwen_72b": {"regression": ("c1a_qwen_72b_mech", "c1a_linear"), "bilinear": ("l4b_qwen_72b_mech", "l4_bilinear")},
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
                               chance_name="guess zero", modes=rows)


def slice_layers(m):
    f = FAM[m]
    a, b = f["slices"]["mid"] if "slices" in f else f["mid_slice"] if "mid_slice" in f else f["core_slice"]
    return list(range(a, b + 1))


probes = {}
for m, p in PROBE.items():
    lay = slice_layers(m)
    assert set(lay) <= set(p["layer_indices"]), m
    for name, _ in KNOCK[m].values():
        assert MECH[name].get("slice_indices", lay) == lay, (m, name)
    dims = MECH[next(iter(KNOCK[m].values()))[0]]["ablation"].get("head_dims_per_layer")
    probes[m] = dict(layers=lay, n=p["n_heads"], dims=dims if dims and len(set(dims)) > 1 else None,
                     heads=[[h["layer"], h["head"], h["induction"], h["prev_token"], h["dup_token"], h["entropy"]]
                            for h in p["heads"] if h["layer"] in lay])

# Mistral's strongest English heads over all 32 layers, and whether they sit outside the trained slice.
mp = PROBE["mistral"]["heads"]
top_prev, top_ind = max(mp, key=lambda h: h["prev_token"]), max(mp, key=lambda h: h["induction"])
lay = slice_layers("mistral")
assert top_prev["layer"] not in lay and top_ind["layer"] not in lay, "Mistral boundary note no longer holds"
lay2 = slice_layers("mistral_shift")
assert top_prev["layer"] not in lay2 and top_ind["layer"] in lay2, "Mistral shifted-slice note no longer holds"
notes = dict(mistral=f"Boundary slice: top prev-token L{top_prev['layer']}H{top_prev['head']}, "
                     f"induction L{top_ind['layer']}H{top_ind['head']} fall outside.",
             mistral_shift=f"Shifted slice: induction L{top_ind['layer']}H{top_ind['head']} inside.")

# Plate II sufficiency: mean-ablate every head of the slice except the top-k English prev-token + induction heads.
SUFF_MODELS = {"llama_8b": ("llama", "Meta-Llama-3.1-8B"), "qwen_7b": ("qwen", "Qwen2.5-7B"), "qwen_32b": ("qwen_32b", "Qwen2.5-32B")}
SUFF_TASK = {"1a": ("recall", None), "c1a": ("regression", "c1a_linear"), "real_cal": ("housing", "cal_housing"), "l4b": ("bilinear", "l4_bilinear")}
suff = {}
for m, (fam, label) in SUFF_MODELS.items():
    assert FAM[fam]["model_id"].endswith(label), m
    tasks, lay = {}, SUFF[f"{m}_c1a"]["layer_indices"]
    for tk, (t, base) in SUFF_TASK.items():
        if f"{m}_{tk}" not in SUFF:
            continue
        s = SUFF[f"{m}_{tk}"]
        assert s["model_tag"] == m and s["task_kind"] == tk and s["eval_samples"] == 256 and s["layer_indices"] == lay, (m, tk)
        L = max(s["lengths"])
        tasks[t] = dict(L=L, base=s["intact"][str(L)], all=s["ablate_all"][str(L)], n=s["n_heads_total"],
                        metric="bit error" if s["metric"] == "bit_err" else "MSE, second half",
                        chance=0.5 if base is None else zero_mse(base, L), chance_name="guess zero",
                        ks={k: dict(eng=b["keep_english_metric"][str(L)], heads=b["keep_english_heads"],
                                    rand=[b["keep_random_mean"][str(L)], b["keep_random_std"][str(L)], [d[str(L)] for d in b["keep_random_draws"]]],
                                    frac=b["kept_frac"], suff=b["sufficiency_fraction"][str(L)], rsuff=b["random_sufficiency_fraction"][str(L)])
                            for k, b in s["by_k"].items()})
    p = PROBE6[m]
    assert set(lay) <= set(p["layer_indices"]) and p["n_heads"] == SUFF[f"{m}_c1a"]["n_heads_per_layer"], m
    suff[m] = dict(name=label, tasks=tasks, probe=dict(layers=lay, n=p["n_heads"], dims=None, heads=[
        [h["layer"], h["head"], h["induction"], h["prev_token"], h["dup_token"], h["entropy"]] for h in p["heads"] if h["layer"] in lay]))


# ---------- Plate III: extrapolation ----------
def series(name, kind, evald, prefix=None):
    pts = [[int(k.split("_L")[1]) if prefix else int(k), v] for k, v in evald.items()
           if prefix is None or k.startswith(prefix)]
    return dict(name=name, kind=kind, pts=sorted(pts))


def scratch(arm, src=A2):
    return f"Scratch {src[arm]['trainable_params'] / 1e6:.1f}M"


def scratch_steps(arm, src):
    """Scratch MT-RoPE baseline labelled with its parameter count and training steps."""
    return f"{scratch(arm, src)} {src[arm]['config']['total_steps'] / 1000:g}k"


assert A6["l4b_mt_rope_lr3e4_20k"]["config"]["train_max_len"] == A4["l4b_mt_rope_randpos"]["config"]["train_max_len"] == 24


def kparams(arm, src):
    return f"{src[arm]['trainable_params'] // 1000}k"


def short(model_id):
    return model_id.split("/")[1].replace("Qwen2.5", "Qwen").replace("gemma", "Gemma")


def fname(arm):
    return f"{short(A4[arm]['model_id'])} {kparams(arm, A4)}"


def base_series(base, key, name, kind, metric="mse_second_half"):
    return series(name, kind, {L: d[key][metric] for L, d in BASE[base].items()})


def t50(arm, src=A5):
    """S5 horizon: last position whose slot error stays under 50%, at the longest eval length (L=64)."""
    return src[arm]["s5_details"]["64"]["horizon_t50"] if "s5_details" in src[arm] else None


def s5_name(arm):
    a = A5[arm]
    tag = "Scratch 4.2M" if a["interface_kind"] == "mt_rope" else (
        short(a["model_id"]).replace("Gemma-4-", "Gemma-") + {"centered6": " 6L", "looped_ntm": " looped"}[a["interface_kind"]])
    return f"{tag} t50={t50(arm)}"


S5_ARMS = [("qwen_32b_l5_s5_centered6", "f1"), ("qwen_7b_l5_s5_looped_ntm", "f2"), ("gemma4_31b_l5_s5_centered6", "f5"),
           ("qwen_0p5b_l5_s5_centered6", "f3"), ("l5_s5_mt_rope_randpos", "scratch")]
assert {A5[a]["config"]["train_max_len"] for a, _ in S5_ARMS} == {16}
H2_72 = [("qwen_72b_2hop_looped_ntm", "Qwen-72B looped", "f4"), ("qwen_72b_2hop_deep_softreg", "Qwen-72B deep 20L", "f5")]
assert {A5[a]["config"]["train_max_len"] for a, _, _ in H2_72} == {config("llama_2hop_joint_mid_stats")["train_max_len"]}
assert len(A5["qwen_72b_2hop_deep_softreg"]["slice_indices"]) == 20


curves = [
    dict(key="recall", title="1-Hop Recall", metric="bit error", train_max=config("llama_1a_mid_stats_s42")["train_max_len"],
         series=[series("Frozen", "f1", A2["llama_1a_mid_stats_s42"]["final_eval"]),
                 series(scratch("mt_sweep_winner_base1M_randpos"), "scratch", A2["mt_sweep_winner_base1M_randpos"]["final_eval"]),
                 series("Shuffled weights", "control", A1["1a_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A1["1a_frt_rope"]["final_eval"]),
                 series("Bayes", "bayes", load(E2 / "arms" / "llama_1a_mid_stats_s42.json")["bayes_bit_error_floor"])]),
    dict(key="hop2", title="2-Hop Chasing", metric="bit error", train_max=config("llama_2hop_joint_mid_stats")["train_max_len"],
         series=[series("Llama-8B 6L", "f1", A2["llama_2hop_joint_mid_stats"]["final_eval"], "2hop"),
                 *[series(n, k, A5[a]["final_eval"], "2hop") for a, n, k in H2_72],
                 series(scratch("llama_2hop_joint_mt_rope_randpos"), "scratch", A2["llama_2hop_joint_mt_rope_randpos"]["final_eval"], "2hop")]),
    dict(key="c1a", title="Linear Regression", metric="MSE, second half", train_max=config("c1a_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "f1", A2["c1a_llama_mid_stats"]["final_eval"]),
                 series("Qwen " + kparams("c1a_qwen_mid", A3), "f2", A3["c1a_qwen_mid"]["final_eval"]),
                 series("Mistral " + kparams("c1a_mistral_mid", A3), "f3", A3["c1a_mistral_mid"]["final_eval"]),
                 series(scratch("c1a_mt_rope_randpos"), "scratch", A2["c1a_mt_rope_randpos"]["final_eval"]),
                 series("Shuffled weights", "control", A2["c1a_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A2["c1a_llama_frt_rope"]["final_eval"]),
                 base_series("c1a_linear", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c1a_linear", "bayes_ridge_mse", "Bayes ridge", "bayes")]),
    dict(key="c1c", title="Nonlinear MLP", metric="MSE, second half", train_max=config("c1c_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "f1", A2["c1c_llama_mid_stats"]["final_eval"]),
                 series(scratch("c1c_mt_rope_randpos"), "scratch", A2["c1c_mt_rope_randpos"]["final_eval"]),
                 series("Shuffled weights", "control", A2["c1c_llama_row_shuffle"]["final_eval"]),
                 base_series("c1c_nonlinear", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c1c_nonlinear", "bayes_ridge_mse", "Linear ridge", "control")]),
    dict(key="c2", title="Orthogonal Dynamics", metric="MSE, second half", train_max=config("c2_llama_mid_stats")["train_max_len"],
         series=[series("Frozen", "f1", A2["c2_llama_mid_stats"]["final_eval"]),
                 series("Qwen " + kparams("c2_qwen_mid", A3), "f2", A3["c2_qwen_mid"]["final_eval"]),
                 series("Mistral " + kparams("c2_mistral_mid", A3), "f3", A3["c2_mistral_mid"]["final_eval"]),
                 series(scratch("c2_mt_rope_randpos"), "scratch", A2["c2_mt_rope_randpos"]["final_eval"]),
                 series("Shuffled weights", "control", A2["c2_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A2["c2_llama_frt_rope"]["final_eval"]),
                 base_series("c2_lds", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("c2_lds", "online_rls_mse", "Online RLS", "bayes")]),
    dict(key="housing", title="Housing", metric="MSE, second half", train_max=config("real_cal_llama_mid_stats", E3)["train_max_len"],
         series=[series("Frozen Llama " + kparams("real_cal_llama_mid_stats", A3), "f1", A3["real_cal_llama_mid_stats"]["final_eval"]),
                 series("Zero-shot Mistral " + kparams("c1a_mistral_mid", A3), "f3", ZS_MISTRAL["per_length_mse_second_half"]),
                 series(scratch("real_cal_mt_rope", A3), "scratch", A3["real_cal_mt_rope"]["final_eval"]),
                 series(scratch("real_cal_mt_rope_randpos", A3) + " + RandPos", "scratch2", A3["real_cal_mt_rope_randpos"]["final_eval"]),
                 series("Shuffled weights", "control", A3["real_cal_llama_row_shuffle"]["final_eval"]),
                 series("Random init", "control", A3["real_cal_llama_frt_rope"]["final_eval"]),
                 base_series("cal_housing", "bayes_ridge_mse", "Bayes ridge", "bayes")]),
    dict(key="l4b", title="Bilinear", metric="MSE, second half", train_max=A4["qwen_32b_l4b_bilinear"]["config"]["train_max_len"],
         series=[*[series(fname(a), k, A4[a]["final_eval"]) for a, k in [
                     ("gemma4_12b_l4b_bilinear", "f1"), ("qwen_7b_l4b_bilinear", "f2"), ("qwen_0p5b_l4b_bilinear", "f3"),
                     ("qwen_32b_l4b_bilinear", "f4"), ("gemma4_31b_l4b_bilinear", "f5")]],
                 series(scratch_steps("l4b_mt_rope_randpos", A4), "scratch", A4["l4b_mt_rope_randpos"]["final_eval"]),
                 series(scratch_steps("l4b_mt_rope_lr3e4_20k", A6), "scratch2", A6["l4b_mt_rope_lr3e4_20k"]["final_eval"]),
                 series("Shuffled weights Qwen-32B", "control", A4["qwen_32b_l4b_row_shuffle"]["final_eval"]),
                 base_series("l4_bilinear", "nadaraya_watson_mse", "Nadaraya-Watson", "control"),
                 base_series("l4_bilinear", "linear_bayes_ridge_mse", "Linear Bayes ridge", "control"),
                 base_series("l4_bilinear", "quadratic_ridge_oracle_mse", "Quadratic oracle", "bayes")]),
    dict(key="l4a", title="Switching LDS", metric="MSE, second half", train_max=A4["qwen_32b_l4a_slds"]["config"]["train_max_len"],
         series=[*[series(fname(a), k, A4[a]["final_eval"]) for a, k in [
                     ("gemma4_12b_l4a_slds", "f1"), ("qwen_7b_l4a_slds", "f2"), ("qwen_0p5b_l4a_slds", "f3"),
                     ("qwen_32b_l4a_slds", "f4"), ("gemma4_31b_l4a_slds", "f5")]],
                 series(scratch("l4a_mt_rope_randpos", A4), "scratch", A4["l4a_mt_rope_randpos"]["final_eval"]),
                 series("Shuffled weights Qwen-32B", "control", A4["qwen_32b_l4a_row_shuffle"]["final_eval"]),
                 base_series("l4_slds", "global_rls_mse", "Global RLS", "control"),
                 base_series("l4_slds", "forgetting_rls_mse", "Forgetting RLS", "control"),
                 base_series("l4_slds", "causal_dual_rls_oracle_mse", "Dual-RLS oracle", "bayes")]),
    dict(key="s5", title="S5 Tracking", metric="slot error, second half", train_max=16,
         series=[*[series(s5_name(a), k, A5[a]["final_eval"]) for a, k in S5_ARMS],
                 base_series("l5_s5", "bounded_8_hop", "8-hop bound", "bayes", "slot_err_second_half"),
                 base_series("l5_s5", "bounded_4_hop", "4-hop bound", "control", "slot_err_second_half"),
                 base_series("l5_s5", "abelian_mod2", "Abelian mod 2", "control", "slot_err_second_half"),
                 base_series("l5_s5", "uniform_chance", "Guess zero", "control", "slot_err_second_half")]),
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
docking = [dock("Mistral raw", "mistral", MM["task_alignment_mid"]["correlations"], intact=last(A3["mistral_1a_mid"]["final_eval"])),
           dock("Mistral rescaled", "mistral", MM["task_alignment_mid_stats"]["correlations"], MM["ablation"]),
           *[dock(lab, mod, MECH[n]["task_alignment"]["correlations"], MECH[n]["ablation"]) for lab, mod, n in [
               ("Llama raw", "llama", "llama_1a_mid"), ("Llama rescaled", "llama", "llama_1a_mid_stats"),
               ("Qwen raw", "qwen", "qwen_1a_mid"), ("Qwen rescaled", "qwen", "qwen_1a_mid_stats")]]]


# ---------- Plate VI: scale (frozen mid slice of 6 layers, longest eval length) ----------
def size_b(model_id):
    return float(re.search(r"-([0-9.]+)B$", model_id)[1])


QWEN, GEMMA = ["qwen_0p5b", "qwen_1p5b", "qwen_7b", "qwen_14b", "qwen_32b"], ["gemma4_12b", "gemma4_31b"]
A3F = {n: load(E3 / "arms" / f"{n}.json") for n in ["c1a_qwen_mid", "c1c_qwen_mid", "c1a_qwen_row_shuffle"]}
SCALE_SPEC = {  # task: (title, arm name per model, row-shuffle arms, reference lines)
    "c1a": ("Linear Regression (C1a)", {m: f"{m}_c1a" for m in QWEN + GEMMA} | {"qwen_7b": "c1a_qwen_mid"},
            [f"{m}_c1a_row_shuffle" for m in ["qwen_0p5b", "qwen_1p5b", "qwen_14b", "qwen_32b"] + GEMMA] + ["c1a_qwen_row_shuffle"],
            [(scratch("c1a_mt_rope_randpos"), "scratch", last(A2["c1a_mt_rope_randpos"]["final_eval"])),
             ("Bayes ridge", "bayes", (64, BASE["c1a_linear"]["64"]["bayes_ridge_mse"]["mse_second_half"]))]),
    "l4b": ("Bilinear (L4-B)", {m: f"{m}_l4b_bilinear" for m in QWEN + GEMMA},
            ["qwen_32b_l4b_row_shuffle", "gemma4_31b_l4b_row_shuffle"],
            [(scratch_steps("l4b_mt_rope_randpos", A4), "scratch", last(A4["l4b_mt_rope_randpos"]["final_eval"])),
             (scratch_steps("l4b_mt_rope_lr3e4_20k", A6), "scratch2", last(A6["l4b_mt_rope_lr3e4_20k"]["final_eval"])),
             ("Quadratic oracle", "bayes", (64, BASE["l4_bilinear"]["64"]["quadratic_ridge_oracle_mse"]["mse_second_half"]))]),
    "l4a": ("Switching LDS (L4-A)", {m: f"{m}_l4a_slds" for m in QWEN + GEMMA},
            ["qwen_32b_l4a_row_shuffle", "gemma4_31b_l4a_row_shuffle"],
            [(scratch("l4a_mt_rope_randpos", A4), "scratch", last(A4["l4a_mt_rope_randpos"]["final_eval"])),
             ("Forgetting RLS", "control", (128, BASE["l4_slds"]["128"]["forgetting_rls_mse"]["mse_second_half"])),
             ("Dual-RLS oracle", "bayes", (128, BASE["l4_slds"]["128"]["causal_dual_rls_oracle_mse"]["mse_second_half"]))]),
    "c1c": ("Nonlinear MLP (C1c)", {m: f"{m}_c1c" for m in QWEN + GEMMA} | {"qwen_7b": "c1c_qwen_mid"}, [],
            [(scratch("c1c_mt_rope_randpos"), "scratch", last(A2["c1c_mt_rope_randpos"]["final_eval"])),
             ("Linear ridge", "control", (64, BASE["c1c_nonlinear"]["64"]["bayes_ridge_mse"]["mse_second_half"]))]),
}


def scale_pt(arm):
    """Exp 4 arm files carry model_tag, slice_indices and use_stats_matcher; the Exp 3 Qwen-7B files carry
    backbone_kind ('mid' = no stats matcher) and use the Exp 2 Qwen mid slice."""
    if arm in A4:
        a = A4[arm]
        m, lay, stats = a["model_tag"], a["slice_indices"], a["use_stats_matcher"]
    else:
        a = A3F[arm]
        m, lay, stats = "qwen_7b", slice_layers("qwen"), a["backbone_kind"] == "mid_stats"
    assert a["model_id"] == META4[m]["model_id"] and lay == slice_layers(m), arm
    L, v = last(a["final_eval"])
    fam = "Qwen2.5" if m in QWEN else "Gemma 4"
    return dict(m=m, size=size_b(a["model_id"]), fam=fam, line=fam, name=short(a["model_id"]), v=v, L=L, H=META4[m]["hidden_dim"],
                info=f"L{lay[0]}–{lay[-1]}  H={META4[m]['hidden_dim']}  {a['trainable_params']:,} trained"
                     f"{' (stats matcher)' if stats else ''}   MSE {v:.3f} at L={L}   {arm}")


LINES2 = [dict(name="Qwen2.5", fam="Qwen2.5", dash=""), dict(name="Gemma 4", fam="Gemma 4", dash="5 3")]
scale = {}
for t, (title, arms, rs, refs) in SCALE_SPEC.items():
    pts, rsp = [scale_pt(arms[m]) for m in QWEN + GEMMA], [scale_pt(a) for a in rs]
    assert len({p["L"] for p in pts + rsp} | {L for _, _, (L, _) in refs}) == 1, t
    scale[t] = dict(title=title, ylab=f"MSE, second half, L={pts[0]['L']}", fmt="f", lines=LINES2, rsname="Shuffled weights",
                    pts=pts, rs=rsp, refs=[dict(name=n, kind=k, v=v) for n, k, (_, v) in refs])

# Exp 5 scale tabs: Qwen2.5 0.5B-72B and Gemma 4 12B/31B, one arm per (model, interface).
Q5, G5 = ["qwen_0p5b", "qwen_7b", "qwen_32b", "qwen_72b"], ["gemma4_12b", "gemma4_31b"]
IFACE = {"centered6": ("6L", "core_slice"), "deep_softreg": ("deep", "deep_slice"), "looped_ntm": ("looped", "loop_slice")}


def pt5(m, v, line, info, arm=None):
    meta = META5[m]
    if arm:
        a = A5[arm]
        assert a["model_id"] == meta["model_id"] and a["model_tag"] == m, arm
        assert [a["slice_indices"][0], a["slice_indices"][-1]] == meta[IFACE[a["interface_kind"]][1]], arm
        info = (f"{IFACE[a['interface_kind']][0]} L{a['slice_indices'][0]}–{a['slice_indices'][-1]} ({len(a['slice_indices'])} layers)"
                f"  H={meta['hidden_dim']}  {a['trainable_params']:,} trained   {info}   {arm}")
    fam = "Qwen2.5" if m in Q5 else "Gemma 4"
    return dict(m=m, size=size_b(meta["model_id"]), fam=fam, line=f"{fam} {line}" if line else fam,
                name=short(meta["model_id"]), v=v, info=info)


def lines4(a, b):
    return [dict(name=f"Qwen2.5 {a}", fam="Qwen2.5", dash=""), dict(name=f"Qwen2.5 {b}", fam="Qwen2.5", dash="1.5 2.5"),
            dict(name=f"Gemma 4 {a}", fam="Gemma 4", dash="5 3"), dict(name=f"Gemma 4 {b}", fam="Gemma 4", dash="8 2 1.5 2")]


H2 = lambda arm: A5[arm]["final_eval"]["2hop_L30"]
scale["hop2"] = dict(
    title="2-Hop OOD (L30)", ylab="bit error, 2-hop, L=30", fmt="f", lines=lines4("deep", "looped"), rsname="Shuffled weights",
    pts=[pt5(m, H2(f"{m}_2hop_{i}"), n, f"bit error {H2(f'{m}_2hop_{i}'):.3f} at L=30", f"{m}_2hop_{i}")
         for i, n in [("deep_softreg", "deep"), ("looped_ntm", "looped")] for m in Q5 + G5],
    rs=[pt5(m, H2(f"{m}_2hop_looped_ntm_row_shuffle"), None, f"bit error {H2(f'{m}_2hop_looped_ntm_row_shuffle'):.3f} at L=30",
            f"{m}_2hop_looped_ntm_row_shuffle") for m in ["qwen_0p5b", "qwen_32b", "gemma4_31b"]],
    refs=[dict(name=scratch("llama_2hop_joint_mt_rope_randpos"), kind="scratch", v=A2["llama_2hop_joint_mt_rope_randpos"]["final_eval"]["2hop_L30"]),
          dict(name="Llama-8B 6L", kind="control", v=A2["llama_2hop_joint_mid_stats"]["final_eval"]["2hop_L30"])])


S5RS = [a for a in A5 if a.endswith("_row_shuffle") and "_l5_s5_" in a]


def s5_seed(arm):
    """Exp 6 extra seed of an Exp 5 centered6 S5 arm; kept only when it runs on the same slice as the Exp 5 arm."""
    a, m = A6[arm], A6[arm]["model_tag"]
    assert a["config"]["train_max_len"] == 16 and len(a["slice_indices"]) == 6, arm
    same = a["slice_indices"] == A5[f"{m}_l5_s5_centered6"]["slice_indices"]
    return same, pt5(m, t50(arm, A6), "6L", f"seed {arm[-3:]}  t50 {t50(arm, A6)} at L=64   L{a['slice_indices'][0]}–{a['slice_indices'][-1]}   exp6/{arm}")


S5_SEEDS = {a: s5_seed(a) for a in sorted(A6) if "_l5_s5_centered6_s4" in a}

scale["s5"] = dict(
    title="S5 Horizon (t50)", ylab="S5 horizon t50 (steps under 50% slot error), L=64", fmt="i", lines=lines4("6L", "looped"),
    rsname="Shuffled weights",
    pts=[pt5(m, t50(f"{m}_l5_s5_{i}"), n, f"t50 {t50(f'{m}_l5_s5_{i}')} at L=64", f"{m}_l5_s5_{i}")
         for i, n in [("centered6", "6L"), ("looped_ntm", "looped")] for m in Q5 + G5],
    rs=[pt5(A5[a]["model_tag"], t50(a), None, f"t50 {t50(a)} at L=64", a) for a in sorted(S5RS)],
    seeds=[p for same, p in S5_SEEDS.values() if same],
    refs=[dict(name="Scratch 4.2M", kind="scratch", v=t50("l5_s5_mt_rope_randpos")),
          dict(name="8-hop bound", kind="bayes", v=BASE["l5_s5"]["64"]["bounded_8_hop"]["horizon_t50"]),
          dict(name="Abelian mod 2", kind="control", v=BASE["l5_s5"]["64"]["abelian_mod2"]["horizon_t50"])])
assert A5["l5_s5_mt_rope_randpos"]["trainable_params"] // 100000 == 42



# ---------- Plate VII: cross-family stitching, cut between the prev-token and the induction layer of each model ----------
# topo_<a>_vs_<b>.json: model A is the first name in the file name. Both files fit the ridge map S at L=16 and test at L=64.
TOPO_MODELS = {"gemma31b_vs_qwen32b": (("gemma4_31b", "Gemma-4-31B", "Gemma-31B"), ("qwen_32b", "Qwen2.5-32B", "Qwen-32B")),
               "llama8b_vs_qwen7b": (("llama", "Meta-Llama-3.1-8B", "Llama-8B"), ("qwen", "Qwen2.5-7B", "Qwen-7B"))}
STITCH_TABS = [  # tab label, file, task, directions
    ("C1a: Gemma-31B → Qwen-32B", "gemma31b_vs_qwen32b", "c1a", ["a_to_b"]),
    ("C1a: Qwen-32B → Gemma-31B", "gemma31b_vs_qwen32b", "c1a", ["b_to_a"]),
    ("C1a: Llama-8B ↔ Qwen-7B", "llama8b_vs_qwen7b", "c1a", ["a_to_b", "b_to_a"]),
    ("Bilinear: Llama-8B ↔ Qwen-7B", "llama8b_vs_qwen7b", "l4b", ["a_to_b", "b_to_a"]),
]
TOPO_BASE = {"c1a": "c1a_linear", "l4b": "l4_bilinear"}
TRIVIAL = 1.0  # lib/geometry.py _compute_stitch_summary_metrics: skill = (trivial - stitched) / (trivial - max(intact_a, intact_b))
stitch = []
for label, fn, task, dirs in STITCH_TABS:
    g, (ma, mb) = TOPO[fn], TOPO_MODELS[fn]
    c, rs = g["tasks"][task]["pretrained"], g["tasks"][task]["row_shuffle"]
    assert c["mode_a"] == c["mode_b"] == "pretrained" and rs["mode_a"] == rs["mode_b"] == "row_shuffle"
    assert (c["cal_length"], c["test_length"]) == (rs["cal_length"], rs["test_length"]) == (16, 64), fn
    for (tag, full, _), topo in [(ma, g["topo_a"]), (mb, g["topo_b"])]:
        assert FAM[tag]["model_id"].lower().endswith(full.lower()) and topo["first_half_layers"][-1] == topo["best_prev_layer"] \
            and topo["second_half_layers"][0] == topo["best_ind_layer"], (fn, tag)
    out = []
    for d in dirs:
        (src, ts), (dst, td) = ((ma, g["topo_a"]), (mb, g["topo_b"])) if d == "a_to_b" else ((mb, g["topo_b"]), (ma, g["topo_a"]))
        x, ctl, rx = c[d], c[d]["controls"], rs[d]
        intact = {ma[1]: c["intact_a"], mb[1]: c["intact_b"]}
        skill = (TRIVIAL - x["stitched_metric"]) / (TRIVIAL - max(c["intact_a"], c["intact_b"]))
        assert abs(skill - x["normalized_skill"]) < 1e-9, (fn, d)
        front, back = ts["first_half_layers"], td["second_half_layers"]
        out.append(dict(
            label=f"{src[2]} → {dst[2]}", src=src[1], dst=dst[1], front=[front[0], front[-1]], back=[back[0], back[-1]],
            prev=[ts["best_prev_layer"], ts["best_prev_head"]], ind=[td["best_ind_layer"], td["best_ind_heads"][0]],
            r2=x["val_hidden_r2"], alpha=x["best_alpha"], skill=x["normalized_skill"], trivial=zero_mse(TOPO_BASE[task], c["test_length"]),
            cal=c["cal_length"], test=c["test_length"], n_test=c["n_test"], task="MSE, second half",
            rows=[dict(name=f"Intact {src[1]}", v=intact[src[1]], kind="intact", desc=f"{src[1]} alone, own trained interface"),
                  dict(name=f"Intact {dst[1]}", v=intact[dst[1]], kind="intact", desc=f"{dst[1]} alone, own trained interface"),
                  dict(name="Stitched (zero-shot)", v=x["stitched_metric"], kind="stitch",
                       desc=f"{src[1]} L{front[0]}–{front[-1]} → S → {dst[1]} L{back[0]}–{back[-1]}"),
                  dict(name="Skip second model", v=ctl["bypass_second_half"]["metric"], kind="bypass",
                       desc=f"{src[1]} L{front[0]}–{front[-1]} → linear map straight to {dst[1]} readout"),
                  dict(name="Shuffled weights stitch", v=rx["stitched_metric"], kind="control",
                       desc=f"same stitch between shuffled-weight backbones (intact {rs['intact_a']:.3f} / {rs['intact_b']:.3f})"),
                  dict(name="Map fitted on mismatched pairs", v=ctl["episode_shuffled"]["metric"], kind="control", desc="linear map S fit on mismatched episode pairs"),
                  dict(name="Skip first model", v=ctl["bypass_first_half"]["metric"], kind="bypass",
                       desc=f"{src[1]} entry (no frozen layers) → S → {dst[1]} L{back[0]}–{back[-1]}")]))
    stitch.append(dict(label=label, dirs=out))

# ---------- Plate VIII: pretraining emergence (frozen slice of each checkpoint, fresh interface per checkpoint) ----------
def lastv(d):
    return last(d)[1]


def slice_ind(probe, lay):
    """Strongest English induction score among the heads of the trained slice."""
    hs = [h for h in probe["heads"] if h["layer"] in lay]
    assert {h["layer"] for h in hs} == set(lay)
    return max(h["induction"] for h in hs)


def probe6(stem):
    hits = sorted((E6 / "probes").glob(f"{stem}_*english_probe.json"))
    assert len(hits) <= 1, stem
    return load(hits[0]) if hits else None


OLMO = sorted([f.stem for f in (E6 / "emergence").glob("olmo2_*.json") if "temporal" not in f.stem],
              key=lambda n: 0 if "randinit" in n else int(re.search(r"tokens(\d+)B", n)[1]))
olmo = []
for n in OLMO:
    e, rev = load(E6 / "emergence" / f"{n}.json"), n.removeprefix("olmo2_")
    tk = 0 if rev == "step0_randinit" else int(re.search(r"tokens(\d+)B", rev)[1])
    ts, pr = TSTITCH["checkpoints"][rev], probe6(n)
    assert e["slice_indices"] == list(range(TSTITCH["olmo2_slice"][0], TSTITCH["olmo2_slice"][1] + 1)) == TSTITCH["olmo2_topo"]["layer_indices"]
    assert ts["mode_b"] == "pretrained" and ts["mode_a"] == ("random_init" if tk == 0 else "pretrained") and (ts["cal_length"], ts["test_length"]) == (16, 64)
    assert abs(ts["a_to_b"]["stitched_metric"] - e["stitch_to_qwen7b_summary"]["olmo2_to_qwen7b"]) < 1e-9
    olmo.append(dict(x=tk, rev=rev, ind=slice_ind(pr, e["slice_indices"]) if pr else None,
                     v={"1a": lastv(e["arms"]["1a"]), "c1a": lastv(e["arms"]["c1a"]), "l4b": lastv(e["arms"]["l4b"]),
                        "o2q": ts["a_to_b"]["stitched_metric"], "q2o": ts["b_to_a"]["stitched_metric"]}))
OLMO_SERIES = [("1a", "1A recall", "t1a"), ("c1a", "C1a", "tc1a"), ("l4b", "L4-B", "tl4b"),
               ("o2q", "OLMo-2 → Qwen-7B", "s1"), ("q2o", "Qwen-7B → OLMo-2", "s2")]
PYTHIA = {"410m": "Pythia-410M", "1p4b": "Pythia-1.4B", "6p9b": "Pythia-6.9B"}
PSTEPS = [0, 256, 512, 1000, 2000, 8000, 143000]
pythia = []
for m, name in PYTHIA.items():
    pts = []
    for st in PSTEPS:
        e = load(E6 / "emergence" / f"pythia_{m}_step{st}.json")
        assert e["revision"] == f"step{st}" and e["repo_id"] == f"EleutherAI/pythia-{m.replace('p', '.')}-deduped", (m, st)
        a = e["arms"]
        pts.append(dict(x=st, ind=slice_ind(probe6(f"pythia_{m}_step{st}"), e["slice_indices"]), lay=e["slice_indices"],
                        v={t: lastv(a[f"{t}_s42"]) for t in ["1a", "c1a", "l4b"]},
                        s43={t: lastv(a[f"{t}_s43"]) for t in ["c1a", "l4b"] if f"{t}_s43" in a}))
    assert len({tuple(p["lay"]) for p in pts}) == 1, m
    pythia.append(dict(name=name, lay=pts[0]["lay"], pts=pts))
emergence = dict(zero=dict(c1a=zero_mse("c1a_linear", 64), l4b=zero_mse("l4_bilinear", 64)),
                 olmo=dict(pts=olmo, series=OLMO_SERIES, slice=TSTITCH["olmo2_slice"]),
                 pythia=dict(models=pythia, series=OLMO_SERIES[:3]))

# ---------- Plate IX: universality (one frozen 6-layer slice per model, longest eval length; RS = row-shuffled weights) ----------
UNIV_ROWS = [  # tag, label, kind, causal-AR
    ("qwen_text_7b", "Qwen2.5-7B", "text · next-token · attention"), ("qwen_coder_7b", "Qwen2.5-Coder-7B", "code · next-token · attention"),
    ("falcon_mamba_7b", "Falcon-Mamba-7B", "text · next-token · pure SSM"), ("protgpt2", "ProtGPT2", "protein · next-token · no RoPE"),
    ("gpt2_large", "GPT-2-large", "text · next-token · no RoPE"),
    ("esm2_3b", "ESM-2-3B", "protein · masked-token · attention"), ("modernbert", "ModernBERT-large", "text · masked-token · attention"),
    ("dinov2_giant", "DINOv2-giant", "vision · self-supervised · ViT")]
UNIV_REPO = {"qwen_text_7b": "Qwen/Qwen2.5-7B", "qwen_coder_7b": "Qwen/Qwen2.5-Coder-7B", "falcon_mamba_7b": "tiiuae/falcon-mamba-7b",
             "protgpt2": "nferruz/ProtGPT2", "esm2_3b": "facebook/esm2_t36_3B_UR50D", "modernbert": "answerdotai/ModernBERT-large",
             "dinov2_giant": "facebook/dinov2-giant"}
UNIV_COLS = [  # key, title, arm-name candidates (first present wins), zero-predictor MSE at L=64
    ("c1a", "C1a", ["c1a", "causal_c1a"], zero_mse("c1a_linear", 64)),
    ("l4b", "L4-B", ["l4b", "causal_l4b"], zero_mse("l4_bilinear", 64)),
    ("c2", "C2", ["c2"], zero_mse("c2_lds", 64)),
    ("bc1a", "Masked C1a", ["bidir_c1a", "bidir_bidir_c1a"], BIDIR["bidir_c1a"]["64"]["trivial_zero"]),
    ("bl4b", "Masked L4-B", ["bidir_l4b", "bidir_bidir_l4b"], BIDIR["bidir_l4b"]["64"]["trivial_zero"])]
univ = dict(cols=[dict(key=k, title=t, zero=z) for k, t, _, z in UNIV_COLS], rows=[])
for tag, label, kind in UNIV_ROWS:
    if tag in GPT2:  # Exp 7 rerun of the GPT-2 architecture with a parameter-free RMSNorm before the readout
        g = GPT2[tag]
        assert g["repo_id"] == {"protgpt2": UNIV_REPO["protgpt2"], "gpt2_large": "openai-community/gpt2-large"}[tag] and g["pre_readout_rmsnorm"], tag
        cells = {k: dict(v=g["tasks"][f"{k}_pretrained"]["64"], rs=g["tasks"][f"{k}_row_shuffle"]["64"],
                         arm="Exp 7, RMSNorm before readout" + (f" (Exp 6 without: {lastv(UNIV[tag]['arms'][k]):.3f})" if tag in UNIV else ""))
                 for k in ["c1a", "l4b", "c2"]}
        univ["rows"].append(dict(tag=tag, name=label, kind=kind, slice=[g["slice_indices"][0], g["slice_indices"][-1]], cells=cells))
        continue
    u = UNIV[tag]
    assert u["repo_id"] == UNIV_REPO[tag], tag
    cells = {}
    for k, _, names, _ in UNIV_COLS:
        hit = [n for n in names if n in u["arms"]]
        assert len(hit) <= 1, (tag, k)
        if hit:
            n = hit[0]
            assert max(u["arms"][n], key=int) == "64", (tag, n)
            cells[k] = dict(v=lastv(u["arms"][n]), rs=lastv(u["arms"][f"{n}_rs"]) if f"{n}_rs" in u["arms"] else None, arm=n)
    univ["rows"].append(dict(tag=tag, name=label, kind=kind, slice=u["slice_bounds"], cells=cells))

# ---------- Plate X: borrowed physics ----------
# Lorenz rollouts are one seed, all Qwen2.5-72B except the stitch and Online RLS. ko_2 / keep_eng in the JSON are percentages of the
# slice's heads (run_physics autopsy: round(0.02 * n), round(0.10 * n)), so the head counts come from the autopsy file.
N_KO, N_KEEP = PAUT["fraction_to_k"]["0.02"], PAUT["fraction_to_k"]["0.10"]
assert PAUT["tag"] == PSTITCH["model_b"]["tag"] == "qwen_72b" and PSTITCH["model_a"]["tag"] == "llama_70b"
assert PAUT["n_heads_total"] == 384 and LORENZ["schema_version"] == "exp7_demo_v1"
LYAP, VPT_ERR = 0.9056, 0.4  # lib/physics_tasks.py run_lorenz_closed_loop_rollout: Lyapunov exponent, error threshold
CIRCUITS = [("intact", "Intact (72B)", "frozen"), ("stitch", "Llama-70B → Qwen-72B Stitch", "frozen"), ("zero_bp", "Shared input map, no physics training", "frozen"),
            ("ko_2", f"Knock Out {N_KO} Heads", "cut"), ("keep_eng", f"Keep {N_KEEP} English Heads", "cut"),
            ("row_shuffle", "Shuffled weights", "control"), ("online_rls", "Online RLS", "control")]
assert {k for k, _, _ in CIRCUITS} == set(LORENZ["circuits"])


def wings(xz):
    """Number of times x changes sign, i.e. passages between the two wings."""
    return sum(a * b < 0 for a, b in zip(xz[::2], xz[2::2]))


def tail_range(xz, n=20):
    """Largest x or z range over the last n frames."""
    return max(max(xz[i::2][-n:]) - min(xz[i::2][-n:]) for i in [0, 1])


rollouts = []
for key, label, kind in CIRCUITS:
    c = LORENZ["circuits"][key]
    assert len(c["err"]) == LORENZ["T"] == len(c["xz"]) // 2 == len(LORENZ["xz_true"]) // 2 and c["xz"][:2] == LORENZ["xz_true"][:2], key
    first = next(i for i, e in enumerate(c["err"]) if e > VPT_ERR)
    assert abs(first * LORENZ["dt_frame"] * LYAP - c["vpt_lyapunov"]) < 1e-4, key
    rollouts.append(dict(key=key, label=label, kind=kind, xz=c["xz"], err=c["err"], mean=sum(c["err"]) / LORENZ["T"], vpt=c["vpt_lyapunov"],
                         wings=wings(c["xz"]), settle=tail_range(c["xz"]) < 1, status="diverged" if c["diverged"] else "bounded, settles to a point"))
    assert c["diverged"] or rollouts[-1]["settle"], key

PTASKS = [("p1_id", "2-Link Arm (P1-ID)"), ("p2", "Lorenz-63 (P2)"), ("p3", "Double Pendulum (P3)")]
PNAMES = {"qwen_0p5b": "Qwen-0.5B", "qwen_7b": "Qwen-7B", "qwen_32b": "Qwen-32B", "qwen_72b": "Qwen-72B", "llama_70b": "Llama-70B"}
PREFS = [("Linear RLS", "linear_rls"), ("Forgetting RLS", "forgetting_rls"), ("SINDy", "sindy_deg2_ridge")]
assert PBASE["length"] == 64
physics = dict(
    lorenz=dict(T=LORENZ["T"], dt=LORENZ["dt_frame"], true=LORENZ["xz_true"], wings=wings(LORENZ["xz_true"]), vptErr=VPT_ERR, circuits=rollouts),
    tasks=[dict(title=title, zero=PBASE["analytical"][t]["zero"]["late_mse"],
                refs=[dict(name=n, kind="control", v=PBASE["analytical"][t][k]["late_mse"]) for n, k in PREFS]
                + [dict(name=f"Scratch {PBASE['mt_rope_randpos_3p2m'][t]['trainable_params'] / 1e6:.1f}M 10k", kind="scratch",
                        v=PBASE["mt_rope_randpos_3p2m"][t]["final_eval"]["64"])],
                rows=[dict(v=p["task_specific_linear"][t]["64"], rs=p.get("task_specific_row_shuffle", {}).get(t, {}).get("64"),
                           bus=p["zero_backprop_ridge_joint"][t]["per_length"]["64"]["mse_second_half"],
                           busrs=p["zero_backprop_ridge_row_shuffle"][t]["per_length"]["64"]["mse_second_half"]) for p in PSCALE.values()])
           for t, title in PTASKS],
    models=[dict(name=PNAMES[m], slice=[p["slice_indices"][0], p["slice_indices"][-1]]) for m, p in PSCALE.items()])

# ---------- Plate XI: cross-world triangle, stitch-map tomography, English-fitted maps ----------
# Every edge is drawn at the cut the runner selected, because the row-shuffled and random-init stitches exist only at that cut.
EDGES = [("2a", "prot", "gpt2"), ("2b", "prot", "qwen"), ("3", "prot", "mamba"), ("1", "mamba", "qwen")]
WORLD = {"prot": "ProtGPT2", "gpt2": "GPT-2-large", "qwen": "Qwen2.5-7B", "mamba": "Falcon-Mamba-7B"}
CTL8 = [("bypass_first_half", "bypass 1st half"), ("bypass_second_half", "bypass 2nd half"), ("episode_shuffled", "episode-shuffled")]


def edge_stitch(e, x):
    """Pretrained stitch of one edge and task at the selected cut, and that cut (layers kept in A, first layer used in B)."""
    if e == "1":
        sw = x["split_sweep"]
        c = sw["sweep_results"][str(x["best_mamba_split"])]
        assert sw["best_cut"]["mamba_split"] == c["mamba_split"] == x["best_mamba_split"]
        return {"a_to_b": c["mamba_to_qwen"], "b_to_a": c["qwen_to_mamba"], "intact": (c["intact_mamba"], c["intact_qwen"])}, [c["mamba_split"], c["qwen_split"]]
    c = x["stitch"] if e == "3" else x["sweep"][str(x["best_split" if e == "2a" else "best_prot_split"])]
    assert (c["cal_length"], c["test_length"], c["n_test"], c["trivial_metric"]) == (16, 64, 256, TRIVIAL), e
    return {"a_to_b": c["a_to_b"], "b_to_a": c["b_to_a"], "intact": (c["intact_a"], c["intact_b"])}, [c["split_a"], c["split_b"]]


triangle = {}
for tk, title in [("c1a", "Regression (C1a)"), ("c2", "Dynamics (C2)"), ("p2", "Lorenz-63 (P2)")]:
    rows = []
    for e, a, b in EDGES:
        if tk not in EDGE[e]:
            continue
        x = EDGE[e][tk]
        c, cut = edge_stitch(e, x)
        rs, ri = x["row_shuffle_stitch"], x.get("random_init_mamba_stitch")
        assert all([q["split_a"], q["split_b"]] == cut for q in [rs, ri] if q), (e, tk)
        for d, src, dst in [("a_to_b", a, b), ("b_to_a", b, a)]:
            q = c[d]
            assert abs((TRIVIAL - q["stitched_metric"]) / (TRIVIAL - max(c["intact"])) - q["normalized_skill"]) < 1e-9, (e, tk, d)
            ctl = {name: q["controls"][k]["metric"] for k, name in CTL8} | {"row-shuffled": rs[d]["stitched_metric"]}
            if ri:
                ctl["random-init Mamba"] = ri[d]["stitched_metric"]
            best = min(ctl, key=ctl.get)
            mid = x["split_sweep"]["sweep_results"]["4"][{"a_to_b": "mamba_to_qwen", "b_to_a": "qwen_to_mamba"}[d]]["stitched_metric"] if e == "1" else None
            rows.append(dict(edge=e, src=src, dst=dst, cut=cut if d == "a_to_b" else cut[::-1], v=q["stitched_metric"], skill=q["normalized_skill"],
                             intact=[c["intact"][0 if src == a else 1], c["intact"][0 if dst == a else 1]], ctl=ctl, best=best,
                             margin=ctl[best] - q["stitched_metric"], mid=mid))
    triangle[tk] = dict(title=title, rows=rows)

tomo = []
for e, label in [("1_c1a", "Mamba → Qwen C1a"), ("1_c2", "Mamba → Qwen C2"), ("1_p2", "Mamba → Qwen P2"), ("2a_c1a", "ProtGPT2 → GPT-2-large C1a"),
                 ("2b_c1a", "ProtGPT2 → Qwen C1a"), ("3_c1a", "ProtGPT2 → Mamba C1a")]:
    c, st = TOMO[e]["svd_stitch_curve"], TOMO[e]["sufficient_stats_tomography"]
    en, tk = e.split("_")
    assert [TOMO[e]["split_a"], TOMO[e]["split_b"]] == edge_stitch(en, EDGE[en][tk])[1] and st["r_sub"] == 32 and c["ranks"] == [4, 8, 16, 32, 64, 128, 256], e
    tomo.append(dict(key=e, label=label, ranks=c["ranks"], mse=c["stitched_mse"], full=c["full_stitched_mse"], skill=c["full_normalized_skill"],
                     skills=c["normalized_skill"], erank=c["erank"], maxrank=c["full_rank"], dim=st["ambient_dim"],
                     stats=[dict(name=k, sd=v["random_haar_r_std"], v=[v[n] for n in ["top_r_stitched", "top_r_pca", "random_haar_r_mean", "orth_complement"]])
                            for k, v in st["summary"].items()]))

# Teleport = mode1a (A front, English-fitted maps, B back, A readout path) and mode2_affine_none; each has its own S_rand control.
# A run counts only if the source adapter works on its own model; Qwen-7B's engpca512 adapter does not (intact near the zero predictor).
PAIRS8 = {"llama_8b__qwen_7b": "Llama-8B ↔ Qwen-7B", "qwen_7b__mistral_7b": "Qwen-7B ↔ Mistral-7B", "qwen_7b__mamba_7b": "Qwen-7B ↔ Mamba-7B",
          "qwen_7b__olmo2_genesis": "Qwen-7B → OLMo-2 3B, 21B"}
rosetta, dropped = [], []
for n, label in PAIRS8.items():
    runs = []
    for d, x in ROSETTA[n].items():
        for corpus, y in x["evaluations"].items():
            for ad, z in y.items():
                for tk, q in z.items():
                    m = {k: v["64"] for k, v in q["modes"].items()}
                    r = dict(d=d, name=f"{d.replace('_to_', ' → ')}  {tk}  {corpus}/{ad}", intact=m["intact_A"], tele=[m["mode1a"], m["mode2_affine_none"]],
                             rand=[m["mode1a_S_rand"], m["mode2_S_rand"]])
                    (runs if r["intact"] < 0.7 else dropped).append((ad, r))
    rosetta.append(dict(label=label, runs=[r for _, r in runs]))
assert {(ad, r["d"]) for ad, r in dropped} == {("engpca512", "qwen_7b_to_llama_8b")} and min(r["intact"] for _, r in dropped) > 0.85
cross = dict(world=WORLD, tasks=triangle, tomo=tomo, rosetta=rosetta)

# ---------- Plate XII: synthetic front halves stitched into frontier models; closed-loop control ----------
SYNTH = ["ar_bursty", "mlm_bursty", "ar_hmm", "ar_markov1", "ar_iid", "rand_init"]
assert all(set(d["pretrained_pairs"]) == set(SYNTH) for d in STITCH9.values())
SYNTH_PARAMS, = {p["metrics"]["non_emb_params"] for p in PRE9.values()}  # without the embedding; rand_init has the same architecture


def synth_cell(target, m, tk):
    """One synthetic model stitched into one target, both directions, with its controls. The *_rs pairs row-shuffle both models."""
    d = STITCH9[target]
    x, rs = d["pretrained_pairs"][m][tk], d["rs_controls"].get(f"{m}_rs", {}).get(tk)
    q = x["stitch"]
    assert (q["cal_length"], q["test_length"], q["n_test"], q["trivial_metric"]) == (16, 64, 256, TRIVIAL), (target, m, tk)
    ctl = {name: q["a_to_b"]["controls"][k]["metric"] for k, name in CTL8}
    if rs:
        assert (rs["split_synth"], rs["split_target"]) == (x["split_synth"], x["split_target"]), (target, m, tk)
        ctl["row-shuffled"] = rs["stitch"]["a_to_b"]["stitched_metric"]
    return dict(cut=[x["split_synth"], x["split_target"]], v=q["a_to_b"]["stitched_metric"], rev=q["b_to_a"]["stitched_metric"],
                intact=[q["intact_a"], q["intact_b"]], ctl=ctl)


def head9(m, kind):
    h = PRE9[m]["head_probe"][f"best_{kind}_head"] if m in PRE9 else None
    return h and [h["score"], f"L{h['layer']}H{h['head']}"]


compiler = dict(
    targets=[["qwen", "Qwen2.5-7B"], ["protgpt2", "ProtGPT2"]], tasks={"c1a": "Regression (C1a)", "c2": "Dynamics (C2)"},
    rows=[dict(name=m, prev=head9(m, "prev_token"), ind=head9(m, "induction"), alone={t: TR9[m]["tasks"][t]["final_eval"]["64"] for t in ["c1a", "c2"]},
               cells={t: {tg: synth_cell(tg, m, t) for tg in STITCH9} for t in ["c1a", "c2"]}) for m in SYNTH])

DRAWN = ["NominalPD", "FF_RLS_0.85", "qwen_7b", "protgpt2"]
SETTLE = 0.15  # lib/exp9_robotics.py _compute_metrics_from_rollout: settle_thresh, metres
METRICS9 = ["post_shock_rmse", "peak_overshoot", "settling_steps", "crash_rate"]


def pos9(env, p, st):
    """Tracked point: the quadrotor's centre, or the arm's tip."""
    if env == "quad2d":
        return st[0], st[1]
    return tuple(p["l1"] * g(st[0]) + p["l2"] * g(st[0] + st[1]) for g in [math.cos, math.sin])


flat = lambda xs: [v for x in xs for v in x]
flight = {}
for e in ENVS9:
    d, eps = DEMO9[e], []
    for ep in d["episodes"]:
        ref, ts, p = ep["target"]["pos_des" if e == "quad2d" else "q_des"], ep["t_shock"], ep["params_post"]
        for c in DRAWN:
            q = ep["controllers"][c]
            assert len(q["states"]) == len(q["err"]) == len(ref) == d["T"] == 160 and not q["crashed"], (e, c)
            # Saved poses, errors and metrics agree (poses are saved to 3 decimals, references to 2).
            assert max(abs(math.dist(pos9(e, p, a), pos9(e, p, b)) - v) for a, b, v in zip(q["states"], ref, q["err"])) < 0.025, (e, c)
            assert abs(math.sqrt(sum(v * v for v in q["err"][ts:]) / (d["T"] - ts)) - q["metrics"]["post_shock_rmse"]) < 1e-3, (e, c)
        eps.append(dict(shock=ts, pre=ep["params_pre"], post=p, ref=flat(ref),
                        ctl=[dict(s=flat(ep["controllers"][c]["states"]), e=ep["controllers"][c]["err"]) for c in DRAWN]))
    flight[e] = dict(T=d["T"], dt=d["dt_ctrl"], eps=eps)
assert all((x["n_episodes"], x["eval_seed"]) == (64, 9901) for x in [*BASE9.values(), *EVAL9.values()])
RROWS = [
    ("NominalPD", "Fixed controller (PD)", "base"),
    ("OnlineRLS", "Online least squares", "base"),
    ("FF_RLS_0.85", "Adaptive least squares (0.85)", "base"),
    ("FF_RLS_0.92", "Adaptive least squares (0.92)", "base"),
    ("FF_RLS_0.97", "Adaptive least squares (0.97)", "base"),
    ("qwen_7b_pretrained", "Frozen Qwen2.5-7B", "qwen"), ("qwen_7b_row_shuffle", "Shuffled weights", "ctl"), ("qwen_7b_random_init", "Random init", "ctl"),
    ("protgpt2_pretrained", "Frozen ProtGPT2", "prot"), ("protgpt2_row_shuffle", "Shuffled weights", "ctl"), ("Oracle", "Oracle (knows true physics)", "oracle")]
robo = {k: {e: [(BASE9[e]["controllers"][k] if k in BASE9[e]["controllers"] else EVAL9[(e, k)]["metrics"])[m] for m in METRICS9] for e in ENVS9} for k, _, _ in RROWS}
assert not list((E9 / "robotics").glob("*mamba*")), "Mamba is no longer omitted"
closed = dict(settle=SETTLE, envs=flight, table=[dict(name=n, kind=kd, v=robo[k]) for k, n, kd in RROWS])

# ---------- Plate XIII: The Algorithmic Crystal & Universal Compiler (Exp 10A & 10B) ----------
S10A = load(E10A / "summary.json")
assert S10A["model_id"] == "Qwen/Qwen3-30B-A3B" and (S10A["start_layer"], S10A["end_layer"]) == (16, 24)
CARVE_COND = [
    ("intact", "Intact (100% MoE)", "intact"),
    ("complement", "Complement (97% MoE)", "base"),
    ("top_norm", "Top-Norm (3% MoE)", "base"),
    ("core_raw", "Core-Raw (3% MoE)", "core"),
    ("core_chol", "Core-Chol (3% MoE)", "core"),
    ("attn_only", "Attn-Only (0% MoE)", "attn"),
    ("random_raw", "Random-Raw (3% MoE)", "ctl"),
    ("random_chol", "Random-Chol (3% MoE)", "ctl"),
    ("row_shuffle", "Shuffled weights", "rs"),
]
T10A = {(c, tk): load(E10A / "transfer" / f"transfer_{c}_{tk}.json") for c, _, _ in CARVE_COND for tk in ["c1a", "p2"]}
FROZEN_10A_TOTAL = T10A[("intact", "c1a")]["frozen_params"]
R11_Q3 = load(E11A / "robotics" / "arm2link_qwen3_30b_attn_only.json")
FROZEN_10A_ATTN = R11_Q3["frozen_attn_params"]
MOE_FRAC = 1.0 - FROZEN_10A_ATTN / FROZEN_10A_TOTAL
TOMO10A = load(E10A / "tomography" / "crystal_tomography.json")["results"]
tomo13 = {}
for tk in ["c1a", "p2"]:
    tomo13[tk] = {}
    for d in ["moe_to_qwen7b", "qwen7b_to_moe"]:
        conds = {}
        for c in ["intact", "core_chol", "attn_only"]:
            v = TOMO10A[c][tk][d]
            sc, ss = v["svd_stitch_curve"], v["sufficient_stats_tomography"]["summary"]
            conds[c] = dict(erank=sc["erank"], full_rank=sc["full_rank"], mse=sc["full_stitched_mse"],
                            stats={k: sv["top_r_stitched"] for k, sv in ss.items()})
        e0, e1 = conds["intact"]["erank"], conds["attn_only"]["erank"]
        tomo13[tk][d] = dict(conds=conds, erank_delta=(e1 - e0) / e0, stat_keys=list(conds["intact"]["stats"].keys()))

# Exp 10B: 25.3M Pure-Integer Compiler
SYNTH10B = ["ar_assoc_recall", "ar_uniform_span_copy", "ar_hybrid_compiler", "mlm_hybrid_compiler", "ar_iid_unif", "ar_hybrid_row_shuffle"]
PRE10B = {m: load(E10B / "compiler" / f"pretrain_{m}.json") for m in SYNTH10B[:5]}
SYNTH10B_PARAMS, = {p["metrics"]["non_emb_params"] for p in PRE10B.values()}
assert SYNTH10B_PARAMS == SYNTH_PARAMS == 25305600


def load_jsonl(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


curves10b = {}
for m in ["ar_uniform_span_copy", "ar_assoc_recall"]:
    pts = load_jsonl(E10B / "compiler" / f"curve_{m}.jsonl")
    curves10b[m] = [dict(step=q["step"], tok=q["tokens_seen"], loss=q["loss"], prev=q["max_prev"],
                         ind=q["min_P_max_ind"], ov=q["ov_ablation_loss_delta"]) for q in pts]

STITCH10B = {tg: load(E10B / "stitch" / f"stage2_to_{tg}.json") for tg in ["qwen_7b", "protgpt2"]}
stitch10b_rows = []
for m in SYNTH10B:
    pr = PRE10B[m]["probe"] if m in PRE10B else None
    cells = {}
    for tk in ["c2", "c1a"]:
        cells[tk] = {}
        for tg in ["qwen_7b", "protgpt2"]:
            x = STITCH10B[tg]["pairs"][m][tk]
            st = x["stitch"]
            assert (st["cal_length"], st["test_length"], st["n_test"]) == (16, 64, 256), (tg, m, tk)
            cells[tk][tg] = dict(
                cut=[x["split_synth"], x["split_target"]],
                ab=st["a_to_b"]["stitched_metric"], ba=st["b_to_a"]["stitched_metric"],
                intact=[st["intact_a"], st["intact_b"]],
                ctl={name: st["a_to_b"]["controls"][k]["metric"] for k, name in CTL8})
    stitch10b_rows.append(dict(
        name=m,
        prev=[pr["max_prev"], f"L{pr['best_prev_layer']}H{pr['best_prev_head']}"] if pr else None,
        ind=[pr["min_P_max_ind"], f"L{pr['best_ind_layer']}H{pr['best_ind_head']}"] if pr else None,
        cells=cells))

crystal13 = dict(
    moe_frac=MOE_FRAC, slice=[16, 23],
    carve={tk: [dict(key=c, label=lab, kind=kd, v=T10A[(c, tk)]["final_eval"]["64"],
                     l16=T10A[(c, tk)]["final_eval"]["16"], l32=T10A[(c, tk)]["final_eval"]["32"])
                for c, lab, kd in CARVE_COND] for tk in ["c1a", "p2"]},
    tomo=tomo13,
    params10b=SYNTH10B_PARAMS,
    curves=curves10b,
    targets=[["qwen_7b", "Qwen2.5-7B"], ["protgpt2", "ProtGPT2"]],
    stitch=stitch10b_rows,
)

# ---------- Plate XIV: The Pure-Attention Crystal, 288 MB Robotics & Causal Head Knockout (Exp 11A & 11B) ----------
PPL11A = load(E11A / "ppl" / "symmetric_wikitext_ppl.json")["results"]
ppl14 = [dict(key=k, label=lab, intact=PPL11A[k]["intact_ppl"], ablated=PPL11A[k]["ablated_ppl"],
              ratio=PPL11A[k]["ppl_ratio"], removed_b=PPL11A[k]["removed_mlp_params"] / 1e9)
         for k, lab in [("olmoe_L0_15", "OLMoE L0–15"), ("olmoe_L4_11", "OLMoE L4–11"), ("qwen25_7b_L10_17", "Qwen2.5-7B L10–17")]]


def t11a(stem):
    return load(E11A / "transfer" / f"transfer_{stem}.json")["final_eval"]["64"]


transfer14 = [
    dict(label="Qwen-7B C1a", intact=t11a("qwen25_7b_intact_c1a"), attn=t11a("qwen25_7b_attn_only_c1a"),
         rs=t11a("qwen25_7b_row_shuffle_attn_only_c1a"), zs=t11a("qwen25_7b_zero_shot_mlp_abl_c1a")),
    dict(label="Qwen-7B C2", intact=t11a("qwen25_7b_intact_c2"), attn=t11a("qwen25_7b_attn_only_c2"),
         rs=t11a("qwen25_7b_row_shuffle_attn_only_c2"), zs=t11a("qwen25_7b_zero_shot_mlp_abl_c2")),
    dict(label="Qwen-7B P2", intact=t11a("qwen25_7b_intact_p2"), attn=t11a("qwen25_7b_attn_only_p2"),
         rs=t11a("qwen25_7b_row_shuffle_attn_only_p2"), zs=t11a("qwen25_7b_zero_shot_mlp_abl_p2")),
    dict(label="Qwen-7B P3", intact=t11a("qwen25_7b_intact_p3"), attn=t11a("qwen25_7b_attn_only_p3"),
         rs=t11a("qwen25_7b_row_shuffle_attn_only_p3"), zs=t11a("qwen25_7b_zero_shot_mlp_abl_p3")),
    dict(label="OLMoE 8L P2", intact=t11a("olmoe_8l_intact_p2"), attn=t11a("olmoe_8l_attn_only_p2"),
         rs=t11a("olmoe_8l_row_shuffle_attn_only_p2"), zs=None),
    dict(label="OLMoE 16L P2", intact=t11a("olmoe_16l_intact_p2"), attn=t11a("olmoe_16l_attn_only_p2"),
         rs=t11a("olmoe_16l_row_shuffle_attn_only_p2"), zs=None),
]

ST11A = load(E11A / "stitch" / "attn_crystal_stitches.json")["results"]
stitch14 = []
for pair, label, tk in [
    ("olmoe_attn_to_qwen7b_attn", "OLMoE Attn ↔ Qwen-7B Attn (P2)", "p2"),
    ("olmoe_attn_to_qwen7b_intact", "OLMoE Attn ↔ Qwen-7B Intact (P2)", "p2"),
    ("qwen7b_attn_to_qwen7b_intact", "Qwen-7B Attn ↔ Qwen-7B Intact (P2)", "p2"),
    ("qwen7b_attn_to_qwen7b_intact", "Qwen-7B Attn ↔ Qwen-7B Intact (C1a)", "c1a"),
]:
    v = ST11A[pair][tk]
    stitch14.append(dict(
        pair=pair, label=label, tk=tk, intact=[v["intact_a"], v["intact_b"]],
        ab=v["a_to_b"]["stitched_metric"], ba=v["b_to_a"]["stitched_metric"],
        ctl_ab={name: v["a_to_b"]["controls"][k]["metric"] for k, name in CTL8},
        ctl_ba={name: v["b_to_a"]["controls"][k]["metric"] for k, name in CTL8},
    ))

RB11A_BASE = load(E11A / "robotics" / "arm2link_baselines.json")
RB11A_Q3_RS = load(E11A / "robotics" / "arm2link_qwen3_30b_row_shuffle_attn_only.json")
RB11A_Q7 = load(E11A / "robotics" / "arm2link_qwen25_7b_attn_only.json")
RB11A_TRAJ = load(E11A / "robotics" / "arm2link_attn_crystal_trajectories.json")
DRAWN14 = ["NominalPD", "FF_RLS_0.92", "qwen3_30b_attn_only", "qwen3_30b_row_shuffle_attn_only"]
robo14_eps = []
for ep in RB11A_TRAJ["episodes"]:
    ref, ts, p = ep["target"]["q_des"], ep["t_shock"], ep["params_post"]
    for c in DRAWN14:
        q = ep["controllers"][c]
        assert len(q["states"]) == len(q["err"]) == len(ref) == RB11A_TRAJ["T"] == 160 and not q["crashed"], ("14", ep["ep_idx"], c)
        assert max(abs(math.dist(pos9("arm2link", p, a), pos9("arm2link", p, b)) - v) for a, b, v in zip(q["states"], ref, q["err"])) < 0.025, ("14", ep["ep_idx"], c)
        assert abs(math.sqrt(sum(v * v for v in q["err"][ts:]) / (RB11A_TRAJ["T"] - ts)) - q["metrics"]["post_shock_rmse"]) < 1e-3, ("14", ep["ep_idx"], c)
    robo14_eps.append(dict(
        ep_idx=ep["ep_idx"], label=f"Ep {ep['ep_idx']} · +{p['m_p']:.1f} kg",
        shock=ts, pre=ep["params_pre"], post=p, ref=flat(ref),
        ctl=[dict(s=flat(ep["controllers"][c]["states"]), e=ep["controllers"][c]["err"]) for c in DRAWN14],
    ))
robo14_runs = dict(T=RB11A_TRAJ["T"], dt=RB11A_TRAJ["dt_ctrl"], settle=SETTLE, eps=robo14_eps)
robo14 = [
    dict(key="qwen3_attn", label="Qwen3-30B-A3B Attn-Only", kind="attn", mb=R11_Q3["state_dict_mb"], hz=R11_Q3["throughput_hz"],
         rmse=R11_Q3["closed_loop_metrics"]["post_shock_rmse"], peak=R11_Q3["closed_loop_metrics"]["peak_overshoot"],
         settle=R11_Q3["closed_loop_metrics"]["settling_steps"], crash=R11_Q3["closed_loop_metrics"]["crash_rate"]),
    dict(key="qwen3_rs", label="Shuffled weights (0% MLP)", kind="ctl", mb=RB11A_Q3_RS["state_dict_mb"], hz=RB11A_Q3_RS["throughput_hz"],
         rmse=RB11A_Q3_RS["closed_loop_metrics"]["post_shock_rmse"], peak=RB11A_Q3_RS["closed_loop_metrics"]["peak_overshoot"],
         settle=RB11A_Q3_RS["closed_loop_metrics"]["settling_steps"], crash=RB11A_Q3_RS["closed_loop_metrics"]["crash_rate"]),
    dict(key="qwen7_attn", label="Qwen2.5-7B Attn-Only", kind="base", mb=RB11A_Q7["state_dict_mb"], hz=RB11A_Q7["throughput_hz"],
         rmse=RB11A_Q7["closed_loop_metrics"]["post_shock_rmse"], peak=RB11A_Q7["closed_loop_metrics"]["peak_overshoot"],
         settle=RB11A_Q7["closed_loop_metrics"]["settling_steps"], crash=RB11A_Q7["closed_loop_metrics"]["crash_rate"]),
    dict(key="nominal_pd", label="Fixed controller (PD)", kind="ctl", mb=None, hz=None,
         rmse=RB11A_BASE["nominal_pd"]["post_shock_rmse"], peak=RB11A_BASE["nominal_pd"]["peak_overshoot"],
         settle=RB11A_BASE["nominal_pd"]["settling_steps"], crash=RB11A_BASE["nominal_pd"]["crash_rate"]),
    dict(key="oracle", label="Oracle (knows true physics)", kind="oracle", mb=None, hz=None,
         rmse=RB11A_BASE["oracle"]["post_shock_rmse"], peak=RB11A_BASE["oracle"]["peak_overshoot"],
         settle=RB11A_BASE["oracle"]["settling_steps"], crash=RB11A_BASE["oracle"]["crash_rate"]),
]

AB11B = load(E11B / "ablation" / "causal_head_knockout.json")["entries"]["ar_assoc_d512"]["c2"]
TR11B_C1A = load(E11B / "compiler" / "transfer_ar_assoc_d512_c1a.json")["final_eval"]["64"]
TR11B_C2 = load(E11B / "compiler" / "transfer_ar_assoc_d512_c2.json")["final_eval"]["64"]
ko14 = dict(
    c1a=TR11B_C1A, c2=TR11B_C2, base=AB11B["baseline_mse"],
    scores=AB11B["head_scores"],
    top=AB11B["ranked_heads"][:4],
    ks=[dict(k=0, mse=AB11B["baseline_mse"], rand_mean=AB11B["baseline_mse"], rand_std=0.0, rand_draws=[], z=0.0, heads=[])] + [
        dict(k=int(k), mse=v["ablated_mse"], rand_mean=v["random_mean"], rand_std=v["random_std"],
             rand_draws=v["random_mses"], z=None if math.isinf(v["z_score"]) else v["z_score"], heads=v["ablated_heads"])
        for k, v in sorted(AB11B["results_by_k"].items(), key=lambda kv: int(kv[0]))
    ],
)
pure14 = dict(ppl=ppl14, transfer=transfer14, stitch=stitch14, robo=robo14, robo_runs=robo14_runs, ko=ko14)

# ---------- Plate XV: Genesis & Rigid Rotation (Exp 12, 15A, 16A, 17A, 17D) ----------
R = STUDY / "results"
E16A_TR = load(R / "exp16a_eval/phase_transfer.json")
E16A_OP = load(R / "exp16a_eval/phase_order_params.json")
E15A_FV2 = load(R / "exp15a/phase_feynman_v2/feynman_v2_transfer.json")
E17A1 = load(R / "exp17a_full_p1/17a1_phase_diagram.json")
E17A2 = load(R / "exp17a_full_p2/17a2_beta_unlock.json")
E17D3 = load(R / "exp17d_colab_v3/exp17d_v3/proteins_reliability_and_stitch.json")
E12_BETA = load(R / "exp12/phase12a/beta_sweep.json")
GEN_STEPS = ["0M", "1M", "3M", "10M", "30M", "100M", "300M", "600M", "1000M"]
GEN_TOKS = [0, 1, 3, 10, 30, 100, 300, 600, 1000]
gen15_curves = {
    tk: {dom: [E16A_TR["full_attn_only"][dom][st][tk]["64"] for st in GEN_STEPS]
         for dom in ["english", "proteins", "integers"]}
    for tk in ["c1a", "c2", "p2"]
}
gen15_order = {
    dom: dict(
        ind=[E16A_OP[dom][st]["max_induction_score"] for st in GEN_STEPS],
        ov=[E16A_OP[dom][st]["schur_isotropy"]["max_ov_abs_identity_alignment"] for st in GEN_STEPS],
    )
    for dom in ["english", "proteins", "integers"]
}
def _bkey(b):
    return str(int(b)) if float(b).is_integer() else str(b)
gen15_beta = dict(
    betas=E12_BETA["betas"],
    tasks={tk: [E12_BETA["tasks"][tk]["by_beta"][_bkey(b)]["error"] for b in E12_BETA["betas"]]
           for tk in ["1a", "c1a", "c2"]},
)
PENT_NODES = [
    ("english_1000M", "English (1B training tokens)", "text · 25M"),
    ("proteins_1000M", "Proteins (1B tokens)", "attention sharpened 8×"),
    ("feynman_v2", "Feynman v2", "2 MB hand-written"),
    ("qwen3_30b", "Qwen3-30B", "30B MoE (0% MLP)"),
    ("pythia_410m", "Pythia-410M", "text · 410M"),
    ("musicgen_medium", "MusicGen", "audio · no RoPE"),
]
def _pack_dir(d):
    return dict(
        proc=dict(mse=d["procrustes"]["stitched_mse"], z=d["procrustes"]["perm_z"],
                  b1=d["procrustes"]["byp1_mse"], b2=d["procrustes"]["byp2_mse"],
                  ok=bool(d["procrustes"]["airtight_pass"])),
        ridge=dict(mse=d["ridge"]["stitched_mse"], z=d["ridge"]["perm_z"],
                   b1=d["ridge"]["byp1_mse"], b2=d["ridge"]["byp2_mse"],
                   ok=bool(d["ridge"]["airtight_pass"])),
    )
pent_edges = []
for fp in sorted((R / "exp17a_full_p2/17a5_pentagram/items").glob("*_c1a.json")):
    if fp.name.startswith("null_"):
        continue
    stem = fp.stem.removesuffix("_c1a")
    a, b = stem.split("_vs_")
    d = load(fp)
    if (a, b) == ("feynman_v2", "proteins_1000M"):
        d = E17D3["feynman_proteins_beta8_stitch"]["cooled_beta8"]
    pent_edges.append(dict(a=a, b=b, ab=_pack_dir(d["a_to_b"]), ba=_pack_dir(d["b_to_a"])))
gen15 = dict(
    steps=GEN_STEPS, toks=GEN_TOKS, curves=gen15_curves, order=gen15_order, beta=gen15_beta,
    fv2={tk: E15A_FV2["results"]["feynman_v2"][tk]["final_eval"]["64"] for tk in ["c1a", "c2", "p2"]},
    prot_unlock=dict(beta=E17A2["best_beta_star"], b1=E17A2["baseline_proteins_beta1_c1a_l64"],
                     b8=E17A2["best_proteins_c1a_l64"], rs=E17A2["rowshuffle_cooled_c1a_l64"]),
    nodes=[dict(id=i, name=n, sub=s) for i, n, s in PENT_NODES],
    edges=pent_edges,
    auroc=[
        dict(label="Head-composition score", v=E17A1["auroc_baselines"]["phi_kcomp"]["auroc"], kind="blue"),
        dict(label="Single-head weight score", v=E17A1["auroc_baselines"]["phi_bento_single_head"]["auroc"], kind="ink"),
        dict(label="Unsigned copying score", v=E17A1["auroc_baselines"]["phi_wang_unsigned"]["auroc"], kind="ctrl"),
    ],
)

# ---------- Plate XVI: Temperature & Positional Symmetry (Exp 16B, 17A4, 17D v10/v11, 17H) ----------
PY_SCALES = ["70m", "160m", "410m", "1b", "2.8b", "6.9b", "12b"]
_by_sc = {sc: [] for sc in PY_SCALES}
for fp in sorted((R / "exp16b/ckpts").glob("*.json")):
    d = load(fp)
    _by_sc[d["scale"]].append((d["step_int"], d["tokens_seen"] / 1e9, d["variants"]["mid50"]["c1a"]["final_eval"]["64"]))
pythia7 = []
for sc in PY_SCALES:
    pts = sorted(_by_sc[sc])
    pk_step, pk_tok, pk_mse = min(pts, key=lambda x: x[2])
    u300 = pts[-1][2]
    a4 = load(R / f"exp17a_full_p1/17a4_pythia_autopsy/items/{sc}_step143000_c1a.json")
    pythia7.append(dict(
        scale=sc.upper().replace("M", "M").replace("B", "B"),
        peak=pk_mse, peak_tok=round(pk_tok, 1),
        unheated=u300, circuit=a4["attn_only_circuit_l64"], heated=a4["attn_only_beta_best_l64"],
        beta=a4["best_beta"], slice=a4["circuit_slice"],
        rs=a4["row_shuffle_rung1_l64"],
    ))
E17H = load(R / "exp17h_pe_genesis/summary.json")["aggregated_final"]
E17H_D = load(R / "exp17h_pe_genesis/layer_depth_and_alibi_stitch_s42.json")
pe_twins = [
    dict(key=k, label=lab, rel=rel, c1a=E17H[k]["c1a_l64_mean"], c1a_sd=E17H[k]["c1a_l64_std"],
         c2=E17H[k]["c2_l64_mean"], p2=E17H[k]["p2_shuf_l64_mean"], ppl=E17H[k]["intact_ppl_mean"])
    for k, lab, rel in [
        ("alibi", "ALiBi (relative slope)", True),
        ("rope", "RoPE (relative rotation)", True),
        ("abs_learned", "Abs-PE (learned position)", False),
        ("nope", "NoPE (no position)", False),
    ]
]
V10 = R / "exp17d_colab_v10/exp17d_v10/rope_vs_abspos_disentanglement/items"
V11 = R / "exp17d_colab_v11/exp17d_v11/alibi_and_early_mlp_anatomy/items"
def _llm_pe(fp, label, pe, rel, key_fn):
    d = load(fp)
    return dict(label=label, pe=pe, rel=rel, c1a=key_fn(d), rs=d["rowshuffle_c1a_l64"])
pe_llms = [
    _llm_pe(V11 / "bloom_560m.json", "BLOOM-560M", "ALiBi", True, lambda d: d["alibi"]["c1a_l64"]),
    _llm_pe(V11 / "bloom_1b1.json", "BLOOM-1.1B", "ALiBi", True, lambda d: d["alibi"]["c1a_l64"]),
    _llm_pe(V10 / "pythia_410m.json", "Pythia-410M", "RoPE", True, lambda d: d["conditions"]["rope"]["c1a_l64"]),
    _llm_pe(V10 / "qwen25_0_5b.json", "Qwen2.5-0.5B", "RoPE", True, lambda d: d["conditions"]["rope"]["c1a_l64"]),
    _llm_pe(V10 / "gpt2_medium.json", "GPT-2-Med", "Abs-PE", False, lambda d: d["conditions"]["native_pe"]["c1a_l64"]),
    _llm_pe(V10 / "gpt2_large.json", "GPT-2-Large", "Abs-PE", False, lambda d: d["conditions"]["native_pe"]["c1a_l64"]),
    _llm_pe(V10 / "opt_350m.json", "OPT-350M", "Abs-PE", False, lambda d: d["conditions"]["native_pe"]["c1a_l64"]),
]
_st17h = E17H_D["alibi_early_split_stitches"]["alibi_sp3__vs__rope_sp7"]
pe_depth = dict(
    curves={k: E17H_D["layer_depth_profiles"][k]["intact"]["ind_by_layer"] for k in ["alibi", "rope", "abs_learned", "nope"]},
    peaks={k: E17H_D["layer_depth_profiles"][k]["intact"]["peak_ind_layer"] for k in ["alibi", "rope"]},
    stitch=dict(a2r=_st17h["alibi_to_other_proc"]["stitched_mse"], r2a=_st17h["other_to_alibi_proc"]["stitched_mse"],
                z_a2r=_st17h["alibi_to_other_proc"]["perm_z"], z_r2a=_st17h["other_to_alibi_proc"]["perm_z"]),
)
temp16 = dict(pythia=pythia7, twins=pe_twins, llms=pe_llms, depth=pe_depth)

# ---------- Plate XVII: Smooth vs. Sharp & 288 MB Coprocessor (Exp 13, 15A, 15B) ----------
E13 = load(R / "exp13/summary.json")
E15A_LT = load(R / "exp15a/phase_lie_trotter/lie_trotter_all.json")
E15B = load(R / "exp15b/summary.json")
lt_tasks = [
    dict(key=tk, label=lab,
         attn=E15A_LT["tasks"][tk]["arms"]["attn_only_no_mlp"]["eval"]["64"],
         gate=E15A_LT["tasks"][tk]["arms"]["attn_only_plus_lie_trotter"]["eval"]["64"],
         rs=E15A_LT["tasks"][tk]["arms"]["row_shuffle_plus_lie_trotter"]["eval"]["64"])
    for tk, lab in [("p2", "Smooth Physics (Lorenz P2)"), ("t1_billiards", "Sharp Impacts (Billiards)"), ("t2_friction", "Stick-Slip (Friction)")]
]
lt_layers = [
    dict(l=q["layer_idx"], ratio=q["selectivity_ratio"], disc=q["mean_gate_discontinuity"], smooth=q["mean_gate_smooth"])
    for q in E15A_LT["tasks"]["t1_billiards"]["arms"]["attn_only_plus_lie_trotter"]["gate_selectivity"]["per_layer"]
]
loop13 = dict(
    c1a=[E13["phase13a"][f"looped_qwen3_30b_attn_only_K{k}_c1a"]["final_eval"]["64"] for k in [1, 2, 4]],
    p2=[E13["phase13a"][f"looped_qwen3_30b_attn_only_K{k}_p2"]["final_eval"]["64"] for k in [1, 2, 4]],
)
W1, W2, W3, HS = E15B["phases"]["world1_ecg"], E15B["phases"]["world2_ks"], E15B["phases"]["world3_contact"], E15B["hotswap_benchmark"]
coproc17 = dict(
    tasks=lt_tasks,
    layers=lt_layers,
    p2_gate=E15A_LT["tasks"]["p2"]["arms"]["attn_only_plus_lie_trotter"]["gate_selectivity"]["mean_gate_overall"],
    billiards_ratio=E15A_LT["tasks"]["t1_billiards"]["arms"]["attn_only_plus_lie_trotter"]["gate_selectivity"]["contact_selectivity_ratio"],
    loop=loop13,
    telem=dict(mb=HS["backbone_mb"], vram=HS["resident_gpu_mb"], swap_us=HS["hot_swap_ms_mean"] * 1000.0, forget=HS["forgetting_pct"]),
    worlds=dict(
        ecg=dict(title="Clinical ECG (MIT-BIH)", unit="MSE at L=64", rows=[
            dict(name="288 MB Coprocessor (0% MLP)", v=W1["models"]["qwen3_30b_attn_only"]["eval_metrics"]["64"], kind="blue"),
            dict(name="Scratch Transformer", v=W1["models"]["scratch_transformer"]["eval_metrics"]["64"], kind="ink"),
            dict(name="Linear AR(4)", v=W1["models"]["linear_ar4"]["eval_metrics"]["L64_mse_second_half"], kind="ctrl"),
            dict(name="Forgetting RLS", v=W1["models"]["ff_rls"]["eval_metrics"]["L64_mse_second_half"], kind="ctrl"),
            dict(name="Shuffled weights", v=W1["models"]["qwen3_30b_row_shuffle"]["eval_metrics"]["64"], kind="ctrl"),
        ]),
        ks=dict(title="Chaotic PDE (Kuramoto-Sivashinsky)", unit="MSE × 10³ at L=64", rows=[
            dict(name="288 MB Coprocessor (K=2 loop)", v=W2["models"]["qwen3_30b_attn_only_k2"]["eval_metrics"]["64"] * 1000, kind="blue"),
            dict(name="288 MB Coprocessor (K=1)", v=W2["models"]["qwen3_30b_attn_only_k1"]["eval_metrics"]["64"] * 1000, kind="blue2"),
            dict(name="Scratch Transformer", v=W2["models"]["scratch_transformer"]["eval_metrics"]["64"] * 1000, kind="ink"),
            dict(name="Forgetting RLS (linear)", v=W2["models"]["ff_rls"]["eval_metrics"]["L64_mse_second_half"] * 1000, kind="ctrl"),
            dict(name="Shuffled weights", v=W2["models"]["qwen3_30b_row_shuffle"]["eval_metrics"]["64"] * 1000, kind="ctrl"),
        ]),
        hopper=dict(title="Hopping Robot (Contact Fault)", unit="Post-shock RMSE (m)", rows=[
            dict(name="Oracle (knows true physics)", v=W3["baselines"]["oracle"]["post_shock_rmse"], kind="forest"),
            dict(name="Scratch Transformer", v=W3["models"]["scratch_transformer"]["closed_loop_metrics"]["post_shock_rmse"], kind="ink"),
            dict(name="288 MB Coprocessor (+ 24 MB trained add-on)", v=W3["models"]["qwen3_30b_split_brain"]["closed_loop_metrics"]["post_shock_rmse"], kind="blue"),
            dict(name="Coprocessor (Linear Lens)", v=W3["models"]["qwen3_30b_linear_lens"]["closed_loop_metrics"]["post_shock_rmse"], kind="blue2"),
            dict(name="Shuffled weights", v=W3["models"]["qwen3_30b_row_shuffle_split_brain"]["closed_loop_metrics"]["post_shock_rmse"], kind="ctrl"),
            dict(name="Fixed controller (PD)", v=W3["baselines"]["nominal_pd"]["post_shock_rmse"], kind="ctrl"),
            dict(name="Forgetting RLS", v=W3["models"]["ff_rls_092"]["closed_loop_metrics"]["post_shock_rmse"], kind="ctrl"),
        ]),
    ),
)

# ---------- Plate XVIII: Anatomy of a 30B MoE (Exp 17B, 17E, 17F, 17G) ----------
E17B_AC = load(R / "exp17b_shell_pivot/anti_confound_sym.json")["results_by_k"]
E17B_LL = load(R / "exp17b_shell_pivot/logit_lens_trivia.json")["models"]
E17E = load(R / "exp17e_engram/summary.json")["aggregated_final"]
E17G2 = load(R / "exp17g_alu_surgery/part2_surgical_lobotomy.json")
E17G3 = load(R / "exp17g_alu_surgery/part3_core_restoration.json")
moe18 = dict(
    carving=[
        dict(k=int(k), gb=E17B_AC[k]["loaded_gb_bf16"],
             t2=E17B_AC[k]["summary"]["trivia_2shot_acc"],
             t0=E17B_AC[k]["summary"]["trivia_0shot_acc"],
             mcq=E17B_AC[k]["summary"]["stem_mcq_acc"],
             cloze=E17B_AC[k]["summary"]["stem_cloze_acc"])
        for k in ["0", "8", "16", "24", "32", "40"]
    ],
    logit_lens={
        m: E17B_LL[m]["trajectory"]["two_shot"]["top1_gold_acc"]
        for m in ["intact_K0", "sym_K32", "asym_L4_39", "asym_L8_43"]
    },
    engram=[
        dict(label=lab, attn_ppl=math.exp(E17E[k]["attn_only_val_loss_mean"]),
             eng_ppl=math.exp(E17E[k]["attn_plus_engram_zero_mlp_val_loss_mean"]),
             ratio=math.exp(E17E[k]["attn_only_val_loss_mean"] - E17E[k]["attn_plus_engram_zero_mlp_val_loss_mean"]),
             kind=kd)
        for k, lab, kd in [
            ("engram_moe", "Engram + MoE (0% MLP)", "blue"),
            ("engram_dense", "Engram + Dense (0% MLP)", "ink"),
            ("engram_frozen_ctrl", "Frozen Engram Null", "ctrl"),
        ]
    ],
    alu=dict(
        nec=[
            dict(name="Baseline (L12–35 stripped, intact ALU)", acc=E17G2["k24_baseline"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G2["k24_baseline"]["wt2_ppl"], kind="blue"),
            dict(name="Kill 64 ALU experts (1.04%, 16/L × 4)", acc=E17G2["lobotomy_arith_excess"]["16"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G2["lobotomy_arith_excess"]["16"]["wt2_ppl"], kind="red"),
            dict(name="Kill 64 WT2 language experts (16/L × 4)", acc=E17G2["lobotomy_wt2_ctrl"]["16"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G2["lobotomy_wt2_ctrl"]["16"]["wt2_ppl"], kind="ink"),
            dict(name="Kill 64 Random experts (3-seed)", acc=E17G2["lobotomy_random_ctrl"]["16"]["regime_summary_mean"]["arith_with_carry"],
                 ppl=E17G2["lobotomy_random_ctrl"]["16"]["wt2_ppl_mean"], kind="ctrl"),
        ],
        suff=[
            dict(name="Stripped Cavity (0 ALU experts)", acc=E17G3["k0_zero_alu_baseline"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G3["k0_zero_alu_baseline"]["wt2_ppl"], kind="ctrl"),
            dict(name="Restore 64 ALU experts (1.04%, 16/L × 4)", acc=E17G3["restore_arith_excess"]["16"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G3["restore_arith_excess"]["16"]["wt2_ppl"], kind="blue"),
            dict(name="Restore 64 WT2 language experts (16/L × 4)", acc=E17G3["restore_wt2_ctrl"]["16"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G3["restore_wt2_ctrl"]["16"]["wt2_ppl"], kind="ink"),
            dict(name="Restore 64 Random experts (3-seed)", acc=E17G3["restore_random_ctrl"]["16"]["regime_summary_mean"]["arith_with_carry"],
                 ppl=E17G3["restore_random_ctrl"]["16"]["wt2_ppl_mean"], kind="ctrl"),
            dict(name="Restore All 512 ALU-layer experts", acc=E17G3["k_all_full_alu_upper"]["regime_summary"]["arith_with_carry"],
                 ppl=E17G3["k_all_full_alu_upper"]["wt2_ppl"], kind="forest"),
        ],
    ),
)

# ---------- Plate XIX: The Modular Computer (Exp 17I, 17K) ----------
E17I = load(R / "exp17i_dual_cartridge/summary.json")
E17K = load(R / "exp17k_triple_cartridge/summary.json")
E17K_T = load(R / "exp17k_triple_cartridge/triple_tomography.json")
MOD_STATES = [
    ("cond0_unplugged", "0. Unplugged", [False, "off", False]),
    ("cond1_sub_only", "1. Sub Only", [True, "off", False]),
    ("cond2_dual_alu", "2. Dual ALU", [True, "off", True]),
    ("cond3_triple_v1", "3. Triple v1", [True, "v1", True]),
    ("cond4_triple_v2_hotswap", "4. O(1) Swap v2", [True, "v2", True]),
]
mod19_states = []
for key, label, slots in MOD_STATES:
    c, h = E17K["conditions"][key], E17K["hybrids"][key]
    hv1 = 0.5 * (h["v1_add"]["unseen_tpl"]["hybrid_end2end_exact"] + h["v1_sub"]["unseen_tpl"]["hybrid_end2end_exact"])
    hv2 = 0.5 * (h["v2_add"]["unseen_tpl"]["hybrid_end2end_exact"] + h["v2_sub"]["unseen_tpl"]["hybrid_end2end_exact"])
    mod19_states.append(dict(
        key=key, label=label, slots=slots,
        add=c["add_carry"], sub=c["sub_borrow"],
        rom_v2_unseen=c["rom_v2_unseen"],
        hv1=hv1, hv1_a=h["v1_add"]["unseen_tpl"]["hybrid_end2end_exact"], hv1_s=h["v1_sub"]["unseen_tpl"]["hybrid_end2end_exact"],
        hv2=hv2, hv2_a=h["v2_add"]["unseen_tpl"]["hybrid_end2end_exact"], hv2_s=h["v2_sub"]["unseen_tpl"]["hybrid_end2end_exact"],
        leak=c["rom_v2_stale_v1_leakage"], mul=c["mul_1d"], trivia=c["native_trivia"], ppl=c["wt2_ppl"],
    ))
TOMO_COLS = [
    ("sub_borrow", "Sub"), ("novel_rom_v2", "ROM v2"), ("add_carry", "Add"),
    ("mul_1d", "1d Mul"), ("pure_logic", "Logic"), ("native_trivia", "Trivia"), ("wikitext2", "WT2"),
]
TOMO_ROWS = [
    ("alu_sub", "ALU_Sub (L28–31)"),
    ("rom_v2", "ROM v2 (L32–35)"),
    ("alu_add", "ALU_Add (L36–39)"),
]
def _tomo_row(rk, rlab):
    vals = [E17K_T[rk][ck]["mean_delta_rms"] for ck, _ in TOMO_COLS]
    return dict(label=rlab, ratio=max(vals) / sorted(vals)[-2], vals=vals)
mod19 = dict(
    mb=E17I["alu_cart_meta"]["size_mb_bf16"],
    unplug_diff=E17K["unplugged_max_abs_logit_diff"],
    states=mod19_states,
    tomo_cols=[lab for _, lab in TOMO_COLS],
    tomo_rows=[_tomo_row(rk, rlab) for rk, rlab in TOMO_ROWS],
)

# ---------- Plate XX: Zero-Shot Robotics Teleportation (Exp 17J) ----------
E17J_CB = load(R / "exp17j_robotics_teleport/classical_baselines.json")
TELE_FILES = [
    ("Qwen2.5-7B → Llama-3.1-8B", R / "exp17j_robotics_teleport/target_qwen25_7b_to_llama31_8b.json"),
    ("Qwen2.5-7B → Qwen3-30B", R / "exp17j_robotics_teleport/target_qwen25_7b_to_qwen3_30b.json"),
    ("Qwen2.5-7B → Feynman v2", R / "exp17j_robotics_teleport/target_qwen25_7b_to_feynman_v2.json"),
    ("Feynman v2 → Qwen3-30B", R / "exp17j_robotics_teleport/from_feynman_v2/target_feynman_v2_to_qwen3_30b.json"),
    ("Feynman v2 → Llama-3.1-8B", R / "exp17j_robotics_teleport/from_feynman_v2/target_feynman_v2_to_llama31_8b.json"),
    ("Feynman v2 → Qwen2.5-7B", R / "exp17j_robotics_teleport/from_feynman_v2/target_feynman_v2_to_qwen25_7b.json"),
]
tele_pairs = []
for lab, fp in TELE_FILES:
    d = load(fp)
    row = dict(label=lab, r2_eng=d["platos_key_raw_english_r2"])
    for env in ["quad2d", "arm2link"]:
        ev = d["envs"][env]
        row[env] = dict(
            native=ev["native_target"]["post_shock_rmse"],
            proc=ev["teleport_proc_ols"]["post_shock_rmse"],
            ridge=ev["teleport_ridge"]["post_shock_rmse"],
            plato=ev["teleport_platos_key_eng"]["post_shock_rmse"] if ev.get("teleport_platos_key_eng") else None,
            rand=ev["teleport_rand_orth_mean"]["post_shock_rmse"],
            rs=ev["teleport_rowshuffle"]["post_shock_rmse"],
        )
    tele_pairs.append(row)
DRAWN20 = ["native_target", "teleport_proc", "nominal_pd", "teleport_rowshuffle"]
def _pack_demo20(fp):
    d = load(fp)
    eps = []
    for ep in d["episodes"]:
        eps.append(dict(
            shock=ep["t_shock"], pre=ep["params_pre"], post=ep["params_post"],
            ref=flat(ep["target"]["pos_des"]),
            ctl=[dict(s=flat(ep["controllers"][c]["states"]), e=ep["controllers"][c]["err"],
                      rmse=ep["controllers"][c]["metrics"]["post_shock_rmse"]) for c in DRAWN20],
        ))
    return dict(T=d["T"], dt=d["dt_ctrl"], eps=eps)
tele20 = dict(
    oracle={e: E17J_CB[e]["oracle"]["post_shock_rmse"] for e in ["quad2d", "arm2link"]},
    pairs=tele_pairs,
    demos=dict(
        q2l=_pack_demo20(R / "exp17j_robotics_teleport/demo_qwen25_7b_to_llama31_8b_quad2d.json"),
        f2q=_pack_demo20(R / "exp17j_robotics_teleport/from_feynman_v2/demo_feynman_v2_to_qwen3_30b_quad2d.json"),
    ),
)

SPECIMENS = load(Path(__file__).resolve().parent / "task_specimens.json")
_P15_PREDS_PATH = STUDY / "results" / "plate15_preds" / "predictions.json"
PLATE15_PREDS = load(_P15_PREDS_PATH) if _P15_PREDS_PATH.is_file() else {}

MODELS = {m: (lambda n: n[0].upper() + n[1:])(FAM[m]["model_id"].split("/")[1]) for m in knock}
for m in ["mistral", "mistral_shift"]:
    MODELS[m] = f"Mistral-7B L{slice_layers(m)[0]}–{slice_layers(m)[-1]}"
DATA = dict(models=MODELS, operator=operator, knock=knock, probes=probes, notes=notes, curves=curves, depth=depth,
            slices=slices, docking=docking, scale=scale, stitch=stitch, suff=suff, emergence=emergence, univ=univ,
            physics=physics, cross=cross, compiler=compiler, closed=closed, crystal13=crystal13, pure14=pure14,
            gen15=gen15, temp16=temp16, coproc17=coproc17, moe18=moe18, mod19=mod19, tele20=tele20,
            specimens=SPECIMENS, plate15_preds=PLATE15_PREDS)

fmt_b = lambda x: f"{x:g}B"
QS = [size_b(META4[m]["model_id"]) for m in QWEN] + [size_b(META5[m]["model_id"]) for m in Q5]
GS = [size_b(META4[m]["model_id"]) for m in GEMMA] + [size_b(META5[m]["model_id"]) for m in G5]
facts = "Language, protein, code, audio and vision models, 70M–72B parameters · 21 plates"

# ---------- Parity: headline numbers (3 decimals) against the values read above ----------
r3 = lambda x: [r3(y) for y in x] if isinstance(x, list) else round(x, 3) if isinstance(x, float) else x
K = lambda m, t, k="1", g="prev": knock[m][t]["modes"]["mean"][k][g][0]
RND = lambda m, t, k="1": [r3(x) for x in knock[m][t]["modes"]["mean"][k]["rand"][:2]]
END = {(c["key"], s["name"]): s["pts"][-1][1] for c in curves for s in c["series"]}
DK = {d["label"]: d for d in docking}
KM = lambda m, t, k, g: max(abs(knock[m][t]["modes"]["mean"][k][g][0] - knock[m][t]["base"]) for k in ["1", "2", "4", "8"] for g in ["prev", "ind"])
SC = {t: {p["m"]: p["v"] for p in d["pts"]} for t, d in scale.items()}
SR = {t: {p["m"]: p["v"] for p in d["rs"]} for t, d in scale.items()}
SREF = {t: {q["name"]: q["v"] for q in d["refs"]} for t, d in scale.items()}
BEST = {t: min(d["pts"], key=lambda p: p["v"])["size"] for t, d in scale.items()}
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
                                                    "Bayes ridge", "Shuffled weights", "Random init"]],
     [0.505, 0.543, 0.551, 0.421, 0.414, 1.028, 1.034]),
    ("III c1a/c2 Qwen, Mistral", [END[("c1a", "Qwen 50k")], END[("c2", "Qwen 50k")], END[("c1a", "Mistral 57k")], END[("c2", "Mistral 57k")]],
     [0.150, 0.142, 0.147, 0.311]),
    ("V std", [STD[m] for m in ["mistral", "llama", "qwen"]], [0.048, 0.102, 2.311]),
    ("V mistral raw", [DK["Mistral raw"][k] for k in ["base"]] + [DK["Mistral raw"]["ind"][0], DK["Mistral raw"]["prev"][0]], [0.411, 0.123, -0.162]),
    ("V mistral rescaled", [DK["Mistral rescaled"]["base"], DK["Mistral rescaled"]["ind"][0], DK["Mistral rescaled"]["prev"][0]], [0.070, 0.637, 0.606]),
    ("V llama raw", [DK["Llama raw"]["base"], DK["Llama raw"]["ind"][0]], [0.094, 0.109]),
    ("V llama rescaled", [DK["Llama rescaled"]["base"], DK["Llama rescaled"]["ind"][0], DK["Llama rescaled"]["ko"]], [0.059, 0.554, 0.421]),
    ("V qwen raw", [DK["Qwen raw"]["base"], DK["Qwen raw"]["ko"]], [0.052, 0.392]),
    ("V qwen rescaled", DK["Qwen rescaled"]["base"], 0.267),
    ("masthead facts", facts, "Language, protein, code, audio and vision models, 70M–72B parameters · 21 plates"),
    ("II mistral L15-20 slice/heads", [slice_layers("mistral_shift"), probes["mistral_shift"]["n"]], [[15, 16, 17, 18, 19, 20], 32]),
    ("II mistral L15-20 recall", [knock["mistral_shift"]["recall"]["base"], K("mistral_shift", "recall"), K("mistral_shift", "recall", "8", "ind")], [0.063, 0.330, 0.498]),
    ("II mistral L15-20 k=1 head", knock["mistral_shift"]["recall"]["modes"]["mean"]["1"]["prev"][1], [[17, 22]]),
    ("II mistral L15-20 rand", [r3(knock["mistral_shift"]["recall"]["modes"]["mean"]["1"]["rand"][0]), round(knock["mistral_shift"]["recall"]["modes"]["mean"]["1"]["rand"][1], 4) == 0.0005], [0.063, True]),
    ("II gemma31b slice/heads/dims", [slice_layers("gemma4_31b"), probes["gemma4_31b"]["n"], probes["gemma4_31b"]["dims"]], [[18, 19, 20, 21, 22, 23], 32, [256, 256, 256, 256, 256, 512]]),
    ("II gemma31b regression", [knock["gemma4_31b"]["regression"]["base"], K("gemma4_31b", "regression"), K("gemma4_31b", "regression", "1", "ind")], [0.227, 0.571, 0.385]),
    ("II gemma31b regression heads", [knock["gemma4_31b"]["regression"]["modes"]["mean"]["1"][g][1] for g in ["prev", "ind"]], [[[22, 5]], [[23, 20]]]),
    ("II gemma31b regression rand", RND("gemma4_31b", "regression"), [0.241, 0.033]),
    ("II gemma31b recall intact", knock["gemma4_31b"]["recall"]["base"], 0.091),
    ("II gemma31b recall flat (max |knockout - intact|, k=1..8 < 0.005)", KM("gemma4_31b", "recall", "1", "prev") < 0.005, True),
    ("II qwen32b slice/heads", [slice_layers("qwen_32b"), probes["qwen_32b"]["n"]], [[30, 31, 32, 33, 34, 35], 40]),
    ("II qwen32b regression", [knock["qwen_32b"]["regression"]["base"], K("qwen_32b", "regression")], [0.173, 0.561]),
    ("II qwen32b regression head", knock["qwen_32b"]["regression"]["modes"]["mean"]["1"]["prev"][1], [[34, 2]]),
    ("II qwen32b regression rand", RND("qwen_32b", "regression"), [0.185, 0.017]),
    ("II qwen32b bilinear", [knock["qwen_32b"]["bilinear"]["base"], K("qwen_32b", "bilinear", "2", "ind")], [0.341, 0.862]),
    ("II qwen32b bilinear heads", knock["qwen_32b"]["bilinear"]["modes"]["mean"]["2"]["ind"][1], [[35, 24], [35, 23]]),
    ("II qwen32b bilinear rand k=2", RND("qwen_32b", "bilinear", "2"), [0.374, 0.027]),
    ("III l4b", [END[("l4b", n)] for n in ["Scratch 4.2M 4.5k", "Linear Bayes ridge", "Nadaraya-Watson", "Shuffled weights Qwen-32B",
                                           "Gemma-4-12B 46k", "Qwen-7B 35k", "Qwen-0.5B 8k", "Qwen-32B 51k", "Gemma-4-31B 53k", "Quadratic oracle"]],
     [1.019, 1.186, 0.962, 1.031, 0.200, 0.202, 0.324, 0.353, 0.994, 0.015]),
    ("III l4a", [END[("l4a", n)] for n in ["Gemma-4-12B 46k", "Forgetting RLS", "Global RLS", "Scratch 4.2M", "Dual-RLS oracle",
                                           "Qwen-7B 35k", "Qwen-0.5B 8k", "Qwen-32B 51k", "Gemma-4-31B 53k", "Shuffled weights Qwen-32B"]],
     [0.405, 0.464, 0.529, 0.289, 0.221, 0.447, 0.452, 0.495, 0.495, 0.981]),
    ("VI c1a", [SC["c1a"][m] for m in QWEN + GEMMA], [0.196, 0.194, 0.150, 0.257, 0.182, 0.156, 0.246]),
    ("VI l4b", [SC["l4b"][m] for m in QWEN + GEMMA], [0.324, 0.326, 0.202, 0.445, 0.353, 0.200, 0.994]),
    ("VI l4a", [SC["l4a"][m] for m in QWEN + GEMMA], [0.452, 0.467, 0.447, 0.517, 0.495, 0.405, 0.495]),
    ("VI c1c", [SC["c1c"][m] for m in QWEN + GEMMA], [0.196, 0.246, 0.217, 0.259, 0.251, 0.236, 0.355]),
    ("VI row shuffle c1a", [SR["c1a"][m] for m in QWEN + GEMMA], [0.883, 0.960, 0.738, 0.881, 0.872, 1.056, 0.420]),
    ("VI row shuffle l4b/l4a", [SR["l4b"]["qwen_32b"], SR["l4b"]["gemma4_31b"], SR["l4a"]["qwen_32b"], SR["l4a"]["gemma4_31b"]], [1.031, 1.027, 0.981, 0.775]),
    ("VI refs", [SREF["c1a"]["Scratch 4.2M"], SREF["l4b"]["Scratch 4.2M 4.5k"], SREF["l4b"]["Scratch 3.2M 20k"], SREF["l4a"]["Scratch 4.2M"],
                 SREF["c1c"]["Scratch 4.2M"]], [0.018, 1.019, 0.091, 0.289, 0.124]),
    ("VI width-matched 14B/32B H", [scale["c1a"]["pts"][3]["H"], scale["c1a"]["pts"][4]["H"]], [5120, 5120]),
    ("VI caption: best size in 7B-12B for C1a, L4-B, L4-A; 0.5B for C1c", [BEST[t] for t in ["c1a", "l4b", "l4a", "c1c"]], [7.0, 12.0, 12.0, 0.5]),
]
S6 = {t: {(p["line"], p["m"]): p["v"] for p in scale[t]["pts"]} for t in ["hop2", "s5"]}
R6 = {t: sorted(r3(p["v"]) for p in scale[t]["rs"]) for t in ["hop2", "s5"]}
C3 = {c["key"]: c for c in curves}
EXPECT += [
    # Exp 5, Plate II: Qwen2.5-72B
    ("II qwen72b slice/heads/dims", [slice_layers("qwen_72b"), probes["qwen_72b"]["n"], probes["qwen_72b"]["dims"]], [[58, 59, 60, 61, 62, 63], 64, None]),
    ("II qwen72b regression", [knock["qwen_72b"]["regression"]["base"], K("qwen_72b", "regression"), K("qwen_72b", "regression", "4"),
                               K("qwen_72b", "regression", "8")], [0.188, 0.190, 0.359, 0.899]),
    ("II qwen72b regression rand k=1/k=8", [RND("qwen_72b", "regression"), RND("qwen_72b", "regression", "8")], [[0.188, 0.005], [0.187, 0.007]]),
    ("II qwen72b regression k=1 head", knock["qwen_72b"]["regression"]["modes"]["mean"]["1"]["prev"][1], [[59, 0]]),
    ("II qwen72b bilinear", [knock["qwen_72b"]["bilinear"]["base"]] + [K("qwen_72b", "bilinear", k) for k in ["1", "4", "8"]],
     [0.255, 0.435, 0.855, 1.295]),
    ("II qwen72b bilinear rand k=1/4/8", [RND("qwen_72b", "bilinear", k) for k in ["1", "4", "8"]], [[0.257, 0.002], [0.261, 0.007], [0.283, 0.020]]),
    ("II qwen72b bilinear k=1 head", knock["qwen_72b"]["bilinear"]["modes"]["mean"]["1"]["prev"][1], [[59, 0]]),
    # Exp 5, Plate III
    ("III s5 Qwen-32B 6L L4/L8/L12", [dict(C3["s5"]["series"][0]["pts"])[L] for L in [4, 8, 12]], [0.009, 0.179, 0.492]),
    ("III s5 names (t50 at L=64)", [q["name"] for q in C3["s5"]["series"][:5]],
     ["Qwen-32B 6L t50=9", "Qwen-7B looped t50=7", "Gemma-31B 6L t50=6", "Qwen-0.5B 6L t50=3", "Scratch 4.2M t50=11"]),
    ("III s5 L64 ends", [END[("s5", n)] for n in ["Qwen-32B 6L t50=9", "Scratch 4.2M t50=11", "Guess zero", "8-hop bound", "4-hop bound", "Abelian mod 2"]],
     [0.802, 0.800, 0.800, 0.803, 0.804, 0.801]),
    ("III s5 L8 baselines", [dict(q["pts"])[8] for q in C3["s5"]["series"][5:]], [0.0, 0.620, 0.677, 0.800]),
    ("III 2-hop L30", [END[("hop2", n)] for n in ["Llama-8B 6L", "Qwen-72B looped", "Qwen-72B deep 20L", "Scratch 4.2M"]], [0.317, 0.167, 0.208, 0.086]),
    # Exp 5, Plate VI
    ("VI 2-hop deep", [S6["hop2"][("Qwen2.5 deep", m)] for m in Q5] + [S6["hop2"][("Gemma 4 deep", m)] for m in G5],
     [0.410, 0.358, 0.480, 0.208, 0.481, 0.493]),
    ("VI 2-hop looped", [S6["hop2"][("Qwen2.5 looped", m)] for m in Q5] + [S6["hop2"][("Gemma 4 looped", m)] for m in G5],
     [0.460, 0.448, 0.385, 0.167, 0.477, 0.447]),
    ("VI 2-hop row shuffle / refs", [R6["hop2"], [r3(q["v"]) for q in scale["hop2"]["refs"]]], [[0.478, 0.479, 0.484], [0.086, 0.317]]),
    ("VI s5 t50 6L", [S6["s5"][("Qwen2.5 6L", m)] for m in Q5] + [S6["s5"][("Gemma 4 6L", m)] for m in G5], [3, 4, 9, 5, 4, 6]),
    ("VI s5 t50 looped", [S6["s5"][("Qwen2.5 looped", m)] for m in Q5] + [S6["s5"][("Gemma 4 looped", m)] for m in G5], [4, 7, 5, 4, 5, 4]),
    ("VI s5 row shuffle t50 / refs", [R6["s5"], [q["v"] for q in scale["s5"]["refs"]]], [[3, 3, 3, 3, 3, 4, 4], [11, 9, 4]]),
    ("VI caption: 2-hop best at 72B, S5 max at 32B",
     [min(scale["hop2"]["pts"], key=lambda p: p["v"])["size"], max(scale["s5"]["pts"], key=lambda p: p["v"])["size"]], [72.0, 32.0]),
]
SK = lambda m, t, k: suff[m]["tasks"][t]["ks"][k]
STD7 = {(c["label"], d["label"]): d for c in stitch for d in c["dirs"]}
SV = lambda tab, d: [r["v"] for r in STD7[(tab, d)]["rows"]]
OL = {p["rev"]: p for p in olmo}
PY = {(m["name"], p["x"]): p for m in pythia for p in m["pts"]}
UV = {r["tag"]: r["cells"] for r in univ["rows"]}
UC = lambda tag, k: [UV[tag][k]["v"], UV[tag][k]["rs"]]
EXPECT += [
    # Exp 6, Plate II sufficiency (longest eval length)
    ("II suff llama housing k=4", [SK("llama_8b", "housing", "4")[x] for x in ["eng", "suff", "rsuff", "frac"]] + [SK("llama_8b", "housing", "4")["rand"][:2]],
     [0.614, 0.800, -0.005, 0.021, [1.046, 0.004]]),
    ("II suff llama housing intact/all", [suff["llama_8b"]["tasks"]["housing"][x] for x in ["base", "all", "L", "n"]], [0.506, 1.043, 64, 192]),
    ("II suff llama housing k=4 heads", SK("llama_8b", "housing", "4")["heads"][:2], [[15, 30], [16, 20]]),
    ("II suff qwen32b regression k=4/k=8", [SK("qwen_32b", "regression", k)[x] for k in ["4", "8"] for x in ["eng", "suff", "frac"]]
     + [SK("qwen_32b", "regression", "8")["rand"][:2]], [0.364, 0.807, 0.017, 0.319, 0.865, 0.033, [0.987, 0.008]]),
    ("II suff qwen7b regression k=16", [SK("qwen_7b", "regression", "16")[x] for x in ["eng", "suff", "frac"]] + [SK("qwen_7b", "regression", "16")["rand"][:2]],
     [0.208, 0.925, 0.095, [1.016, 0.007]]),
    ("II suff bilinear k=16 llama/qwen7b/qwen32b", [SK(m, "bilinear", "16")["suff"] for m in ["llama_8b", "qwen_7b", "qwen_32b"]], [0.731, 0.725, 0.413]),
    ("II suff bilinear k=16 kept/random", [[SK(m, "bilinear", "16")["eng"], SK(m, "bilinear", "16")["rand"][0]] for m in ["llama_8b", "qwen_7b", "qwen_32b"]],
     [[0.416, 1.024], [0.430, 1.862], [0.781, 1.100]]),
    ("II suff non-monotone in k: llama bilinear k=8", SK("llama_8b", "bilinear", "8")["suff"], 0.048),
    ("II suff probe slices", [suff[m]["probe"]["layers"] for m in ["llama_8b", "qwen_7b", "qwen_32b"]],
     [[12, 13, 14, 15, 16, 17], [10, 11, 12, 13, 14, 15], [33, 34, 35, 36, 37, 38]]),
    # Exp 6, Plate III and VI: 20k-step scratch on L4-B
    ("III l4b scratch 20k lr 3e-4", [END[("l4b", "Scratch 3.2M 20k")], A6["l4b_mt_rope_lr3e4_20k"]["config"]["lr"] == 3e-4, A6["l4b_mt_rope_lr3e4_20k"]["trainable_params"]],
     [0.091, True, 3166721]),
    ("III l4b scratch 20k lr 1e-3 / 3e-3 stay flat", [lastv(A6[f"l4b_mt_rope_lr{x}_20k"]["final_eval"]) for x in ["1e3", "3e3"]], [1.019, 1.019]),
    # Exp 6, Plate VI: S5 extra seeds (only seeds on the Exp 5 slice are drawn)
    ("VI s5 seeds t50 (same slice?)", {a: [same, p["v"]] for a, (same, p) in S5_SEEDS.items()},
     {"qwen_0p5b_l5_s5_centered6_s43": [True, 3], "qwen_0p5b_l5_s5_centered6_s44": [True, 4], "qwen_32b_l5_s5_centered6_s43": [True, 8],
      "qwen_32b_l5_s5_centered6_s44": [True, 6], "qwen_7b_l5_s5_centered6_s43": [False, 7], "qwen_7b_l5_s5_centered6_s44": [False, 5]}),
    # Exp 6, Plate VII: topological split
    ("VII g2q layers", [STD7[(STITCH_TABS[0][0], "Gemma-31B → Qwen-32B")][k] for k in ["front", "back", "prev", "ind"]], [[21, 22], [35, 38], [22, 5], [35, 24]]),
    ("VII g2q bars", SV(STITCH_TABS[0][0], "Gemma-31B → Qwen-32B"), [0.198, 0.204, 0.204, 1.113, 1.019, 1.026, 1.063]),
    ("VII g2q skill/R2", [STD7[(STITCH_TABS[0][0], "Gemma-31B → Qwen-32B")][k] for k in ["skill", "r2"]], [1.000, 0.977]),
    ("VII q2g bars", SV(STITCH_TABS[1][0], "Qwen-32B → Gemma-31B"), [0.204, 0.198, 0.186, 1.135, 0.915, 1.018, 0.580]),
    ("VII q2g skill/R2", [STD7[(STITCH_TABS[1][0], "Qwen-32B → Gemma-31B")][k] for k in ["skill", "r2"]], [1.022, 0.971]),
    ("VII llama/qwen7b c1a bars", [SV(STITCH_TABS[2][0], d) for d in ["Llama-8B → Qwen-7B", "Qwen-7B → Llama-8B"]],
     [[0.133, 0.141, 0.153, 0.949, 0.603, 1.021, 1.036], [0.141, 0.133, 0.198, 1.154, 0.674, 1.022, 1.084]]),
    ("VII llama/qwen7b c1a skill", [STD7[(STITCH_TABS[2][0], d)]["skill"] for d in ["Llama-8B → Qwen-7B", "Qwen-7B → Llama-8B"]], [0.986, 0.933]),
    ("VII llama/qwen7b l4b bars", [SV(STITCH_TABS[3][0], d) for d in ["Llama-8B → Qwen-7B", "Qwen-7B → Llama-8B"]],
     [[0.196, 0.202, 0.236, 1.057, 1.002, 1.035, 1.044], [0.202, 0.196, 0.194, 1.064, 0.989, 0.989, 1.088]]),
    ("VII llama/qwen7b l4b skill", [STD7[(STITCH_TABS[3][0], d)]["skill"] for d in ["Llama-8B → Qwen-7B", "Qwen-7B → Llama-8B"]], [0.957, 1.009]),
    ("VII llama/qwen7b layers", [STD7[(STITCH_TABS[2][0], "Llama-8B → Qwen-7B")][k] for k in ["front", "back"]]
     + [STD7[(STITCH_TABS[2][0], "Qwen-7B → Llama-8B")][k] for k in ["front", "back"]], [[12, 14], [14, 15], [10, 13], [15, 17]]),
    # Exp 6, Plate VIII: OLMo-2-7B checkpoints
    ("VIII olmo tokens", [p["x"] for p in olmo], [0, 1, 3, 5, 21, 105, 1049, 3896]),
    ("VIII olmo C1a", [p["v"]["c1a"] for p in olmo], [1.055, 1.055, 1.049, 1.039, 0.254, 0.163, 0.151, 0.154]),
    ("VIII olmo 1A", [p["v"]["1a"] for p in olmo], [0.496, 0.490, 0.490, 0.487, 0.074, 0.069, 0.071, 0.063]),
    ("VIII olmo L4-B", [p["v"]["l4b"] for p in olmo], [1.028, 1.047, 1.038, 1.039, 0.411, 0.299, 0.288, 0.278]),
    ("VIII olmo→qwen stitch", [p["v"]["o2q"] for p in olmo], [0.681, 0.664, 0.695, 0.689, 0.160, 0.175, 0.185, 0.193]),
    ("VIII qwen→olmo stitch", [p["v"]["q2o"] for p in olmo], [0.999, 1.027, 1.016, 1.010, 0.273, 0.165, 0.154, 0.158]),
    ("VIII olmo induction (slice max)", [p["ind"] for p in olmo], [None, 0.032, 0.085, 0.695, 0.897, 0.902, 0.841, 0.830]),
    # Exp 6, Plate VIII: Pythia
    ("VIII pythia step1000 1A/C1a/L4-B 410M, 1.4B", [[PY[(n, 1000)]["v"][t] for t in ["1a", "c1a", "l4b"]] for n in ["Pythia-410M", "Pythia-1.4B"]],
     [[0.102, 0.261, 0.351], [0.066, 0.223, 0.361]]),
    ("VIII pythia step512 C1a at chance", [PY[(n, 512)]["v"]["c1a"] for n in PYTHIA.values()], [1.052, 1.054, 1.005]),
    ("VIII pythia-6.9B staggered 1A@1k, C1a@2k, L4-B@8k", [[PY[("Pythia-6.9B", s)]["v"][t] for t in ["1a", "c1a", "l4b"]] for s in [1000, 2000, 8000]],
     [[0.218, 1.045, 1.022], [0.144, 0.253, 1.021], [0.175, 0.251, 0.425]]),
    ("VIII pythia-6.9B step2000 C1a seed 43", PY[("Pythia-6.9B", 2000)]["s43"]["c1a"], 0.496),
    ("VIII pythia step143000 L4-B s42/s43", [[PY[(n, 143000)]["v"]["l4b"], PY[(n, 143000)]["s43"]["l4b"]] for n in PYTHIA.values()],
     [[0.341, 0.314], [1.003, 0.555], [0.613, 0.991]]),
    ("VIII pythia induction step1000", [PY[(n, 1000)]["ind"] for n in PYTHIA.values()], [0.690, 0.882, 0.784]),
    # Exp 6, Plate IX: universality (frozen / row-shuffled)
    ("IX qwen text", [UC("qwen_text_7b", k) for k in ["c1a", "l4b", "c2"]] + [UV["qwen_text_7b"][k]["v"] for k in ["bc1a", "bl4b"]],
     [[0.163, 0.830], [0.220, 1.026], [0.119, 0.912], 0.157, 0.241]),
    ("IX qwen coder", [UC("qwen_coder_7b", k) for k in ["c1a", "l4b", "c2"]], [[0.189, 0.942], [0.198, 1.028], [0.118, 0.879]]),
    ("IX falcon mamba", [UC("falcon_mamba_7b", k) for k in ["c1a", "l4b", "c2"]], [[0.181, 0.299], [0.300, 0.320], [0.273, 0.365]]),
    ("IX protgpt2 (Exp 7)", [UC("protgpt2", k) for k in ["c1a", "l4b", "c2"]], [[0.536, 0.975], [1.017, 1.017], [0.531, 0.852]]),
    ("IX gpt2-large (Exp 7)", [UC("gpt2_large", k) for k in ["c1a", "l4b", "c2"]], [[0.723, 0.979], [1.017, 1.018], [0.661, 0.909]]),
    ("IX protgpt2 without RMSNorm (Exp 6, hover)", [lastv(UNIV["protgpt2"]["arms"][k]) for k in ["c1a", "l4b", "c2"]], [9.222, 3.350, 2.154]),
    ("IX esm2 causal + masked", [UC("esm2_3b", k) for k in ["c1a", "l4b", "bc1a", "bl4b"]], [[1.132, 1.075], [1.033, 1.168], [1.244, 1.220], [1.268, 1.326]]),
    ("IX modernbert / dinov2 masked", [UC(t, k) for t in ["modernbert", "dinov2_giant"] for k in ["bc1a", "bl4b"]],
     [[1.138, 1.160], [1.208, 1.180], [1.135, 1.133], [1.172, 1.174]]),
    ("IX zero predictors L=64", [c["zero"] for c in univ["cols"]], [1.055, 1.019, 0.973, 1.133, 1.169]),
]
RO = {c["key"]: c for c in rollouts}
PT = {k: t for (k, _), t in zip(PTASKS, physics["tasks"])}
PV = lambda t, k: [r[k] for r in PT[t]["rows"]]  # order: Qwen 0.5B, 7B, 32B, 72B, Llama-70B
EXPECT += [
    # Exp 7, Plate X: Lorenz-63 rollouts
    ("X rollout mean error", {k: c["mean"] for k, c in RO.items()},
     dict(intact=1.122, stitch=1.094, zero_bp=1.247, ko_2=1.126, keep_eng=8.517, row_shuffle=8.479, online_rls=2.676)),
    ("X rollout VPT (Lyapunov times)", {k: c["vpt"] for k, c in RO.items()},
     dict(intact=0.226, stitch=0.272, zero_bp=0.181, ko_2=0.136, keep_eng=0.181, row_shuffle=0.181, online_rls=0.181)),
    ("X rollout status", {k: c["status"] for k, c in RO.items()},
     {k: "bounded, settles to a point" for k in ["intact", "stitch", "zero_bp", "ko_2"]} | {k: "diverged" for k in ["keep_eng", "row_shuffle", "online_rls"]}),
    ("X wing changes true / intact, stitch, bus, ko", [physics["lorenz"]["wings"]] + [RO[k]["wings"] for k in ["intact", "stitch", "zero_bp", "ko_2"]], [6, 1, 1, 1, 0]),
    ("X true path does not settle", tail_range(LORENZ["xz_true"]) > 10, True),
    ("X head counts", [N_KO, N_KEEP], [8, 38]),
    ("X stitch open-loop P1-ID/P2 L64, both directions", [[PSTITCH["tasks"][t][d]["metric"] for d in ["a_to_b", "b_to_a"]] for t in ["p1_id", "p2"]],
     [[0.186, 0.194], [0.214, 0.320]]),
    # Exp 7, Plate X: physics scale, MSE second half, L=64
    ("X slice P1-ID/P2/P3", [PV(t, "v") for t in PT],
     [[0.199, 0.112, 0.146, 0.161, 0.197], [0.208, 0.070, 0.144, 0.146, 0.334], [0.192, 0.079, 0.160, 0.165, 0.173]]),
    ("X bus P1-ID/P2/P3", [PV(t, "bus") for t in PT],
     [[0.640, 0.383, 0.549, 0.295, 0.390], [0.976, 0.265, 0.632, 0.375, 0.261], [0.885, 0.553, 0.788, 0.701, 0.714]]),
    ("X slice RowShuffle P1-ID/P2/P3", [PV(t, "rs") for t in PT],
     [[None, 0.189, None, 0.207, 0.346], [None, 0.496, None, 0.445, 1.052], [None] * 5]),
    ("X bus RowShuffle P1-ID/P2/P3", [PV(t, "busrs") for t in PT],
     [[0.838, 0.380, 0.324, 0.284, 0.263], [4.092, 0.935, 0.831, 0.688, 0.687], [1.108, 0.679, 0.606, 0.604, 0.595]]),
    ("X refs: linear RLS, forgetting RLS, SINDy, scratch", [[q["v"] for q in PT[t]["refs"]] for t in PT],
     [[0.977, 0.736, 1.644, 0.040], [0.779, 0.840, 0.005, 0.047], [1.090, 1.143, 1.331, 0.015]]),
    ("X zero predictors", [PT[t]["zero"] for t in PT], [2.016, 1.001, 1.084]),
    ("X scratch label", {t["refs"][-1]["name"] for t in PT.values()} == {"Scratch 3.2M 10k"}, True),
]
TV = lambda t, k: [r[k] for r in triangle[t]["rows"]]  # row order: 2a, 2b, 3, 1, each in both directions
TC = lambda t, k: [r["ctl"].get(k) for r in triangle[t]["rows"]]
TM = {q["key"]: q for q in tomo}
TS = {q["key"]: {k["name"]: k["v"] for k in q["stats"]} for q in tomo}
RG = lambda k: [[min(v), max(v)] for v in [[x for r in p["runs"] for x in r[k]] for p in rosetta]]
EXPECT += [
    # Exp 8, Plate XI: triangle at the selected cut, MSE second half, L=64
    ("XI rows", [(r["edge"], r["src"]) for r in triangle["c1a"]["rows"]],
     [("2a", "prot"), ("2a", "gpt2"), ("2b", "prot"), ("2b", "qwen"), ("3", "prot"), ("3", "mamba"), ("1", "mamba"), ("1", "qwen")]),
    ("XI cuts", {t: [r["cut"] for r in triangle[t]["rows"][::2]] for t in triangle},
     dict(c1a=[[4, 4], [4, 4], [4, 1], [1, 4]], c2=[[4, 4], [4, 4], [4, 2], [2, 4]], p2=[[2, 4]])),
    ("XI stitched", {t: TV(t, "v") for t in triangle}, dict(c1a=[0.726, 0.593, 0.523, 0.490, 0.155, 0.407, 0.196, 0.153],
     c2=[0.606, 0.538, 0.485, 0.468, 0.332, 0.408, 0.228, 0.349], p2=[0.085, 0.114])),
    ("XI skill", {t: TV(t, "skill") for t in triangle}, dict(c1a=[0.887, 1.317, 1.049, 1.121, 1.859, 1.304, 0.982, 1.035],
     c2=[1.050, 1.231, 1.040, 1.075, 1.351, 1.197, 1.117, 0.942], p2=[1.008, 0.977])),
    ("XI margin over the strongest control", {t: TV(t, "margin") for t in triangle}, dict(c1a=[0.027, 0.185, 0.240, 0.455, 0.005, -0.024, -0.010, 0.008],
     c2=[0.137, 0.286, 0.282, 0.460, 0.031, -0.009, -0.021, 0.014], p2=[0.004, -0.009])),
    ("XI bypass 1st half", {t: TC(t, "bypass 1st half") for t in triangle}, dict(c1a=[0.961, 0.945, 0.958, 0.945, 0.160, 0.945, 0.957, 0.160],
     c2=[1.104, 0.928, 0.964, 0.929, 0.363, 0.928, 0.963, 0.363], p2=[0.647, 0.291])),
    ("XI bypass 2nd half", {t: TC(t, "bypass 2nd half") for t in triangle}, dict(c1a=[0.753, 0.777, 0.763, 0.984, 0.753, 0.968, 0.996, 0.987],
     c2=[0.743, 0.824, 0.767, 0.983, 0.757, 0.544, 0.671, 1.002], p2=[0.196, 0.214])),
    ("XI episode-shuffled", {t: TC(t, "episode-shuffled") for t in triangle}, dict(c1a=[0.954, 0.955, 0.996, 0.954, 0.997, 0.957, 0.992, 0.988],
     c2=[1.001, 0.990, 1.013, 0.991, 1.055, 0.992, 1.017, 1.051], p2=[1.138, 1.022])),
    ("XI row-shuffled", {t: TC(t, "row-shuffled") for t in triangle}, dict(c1a=[0.957, 0.953, 0.961, 0.952, 0.196, 0.952, 0.964, 0.192],
     c2=[0.872, 0.927, 0.939, 0.970, 0.514, 0.897, 0.913, 0.516], p2=[0.298, 0.281])),
    ("XI random-init Mamba", {t: TC(t, "random-init Mamba") for t in triangle}, dict(c1a=[None] * 4 + [0.446, 0.383, 0.186, 0.451],
     c2=[None] * 4 + [0.593, 0.399, 0.208, 0.651], p2=[0.089, 0.105])),
    ("XI note: random-init Mamba front within 0.004 of pretrained or better",
     all(r["ctl"]["random-init Mamba"] < r["v"] + 0.0045 for t in triangle.values() for r in t["rows"] if r["src"] == "mamba"), True),
    ("XI Mamba-Qwen at cut 4|4", {t: [r["mid"] for r in triangle[t]["rows"][-2:]] for t in triangle}, dict(c1a=[0.209, 0.226], c2=[0.231, 0.438], p2=[0.086, 0.120])),
    # Exp 8, Plate XI: tomography (its own test draw, so full-map MSE differs slightly from the triangle)
    ("XI full map MSE, skill", {k: [q["full"], q["skill"]] for k, q in TM.items()}, {"1_c1a": [0.206, 0.981], "1_c2": [0.238, 1.126], "1_p2": [0.086, 1.012],
     "2a_c1a": [0.805, 0.890], "2b_c1a": [0.554, 1.033], "3_c1a": [0.172, 2.116]}),
    ("XI effective rank", {k: round(q["erank"], 1) for k, q in TM.items()},
     {"1_c1a": 1272.4, "1_c2": 1673.6, "1_p2": 1490.1, "2a_c1a": 659.4, "2b_c1a": 904.4, "3_c1a": 630.4}),
    ("XI truncated MSE, ranks 4 to 256", {k: q["mse"] for k, q in TM.items()}, {
        "1_c1a": [1.126, 1.098, 1.071, 1.082, 1.074, 1.018, 0.851], "1_c2": [1.014, 1.003, 0.875, 0.840, 0.819, 0.804, 0.784],
        "1_p2": [1.555, 1.373, 1.317, 1.292, 1.092, 0.895, 0.640], "2a_c1a": [1.029, 0.914, 0.911, 0.863, 0.858, 0.848, 0.832],
        "2b_c1a": [1.088, 1.111, 1.102, 1.033, 1.029, 1.008, 0.876], "3_c1a": [1.200, 1.013, 0.296, 0.173, 0.160, 0.169, 0.167]}),
    ("XI R2 stitch / PCA / Haar / other dims", [TS["1_c1a"]["lag1_pair"], TS["1_c2"]["lag1_x"], TS["1_p2"]["gram_vech"], TS["2a_c1a"]["bayes_pred"],
      TS["2b_c1a"]["lag1_pair"], TS["3_c1a"]["lag1_pair"]],
     [[0.266, 0.081, 0.102, 0.797], [0.833, 0.429, 0.278, 0.753], [0.399, 0.126, 0.131, 0.865], [0.400, 0.400, 0.217, 0.283],
      [0.337, 0.097, 0.106, 0.779], [0.093, -0.003, 0.045, 0.875]]),
    # Exp 8, Plate XI: English-fitted maps, runs whose source adapter works
    ("XI rosetta run counts, omitted", [len(p["runs"]) for p in rosetta] + [len(dropped)], [24, 6, 4, 4, 8]),
    ("XI rosetta teleport range", RG("tele"), [[0.895, 2.433], [0.964, 1.217], [0.948, 1.06], [1.023, 1.134]]),
    ("XI rosetta random-map range", RG("rand"), [[0.935, 1.686], [1.033, 1.655], [0.994, 1.329], [0.985, 1.137]]),
    ("XI task-fitted range", [f([r["v"] for t in triangle.values() for r in t["rows"]]) for f in [min, max]], [0.085, 0.726]),
]
SY = lambda tg, t, k: [r["cells"][t][tg][k] for r in compiler["rows"]]  # row order: SYNTH
SX = lambda tg, t, k: [r["cells"][t][tg]["ctl"].get(k) for r in compiler["rows"]]
RB = lambda e, j: [robo[k][e][j] for k, _, _ in RROWS]
EXPECT += [
    # Exp 9, Plate XII: synthetic front half -> frontier back half, MSE second half, L=64
    ("XII synthetic parameters", SYNTH_PARAMS, 25305600),
    ("XII prev-token, induction", [[r[k] and r[k][0] for r in compiler["rows"]] for k in ["prev", "ind"]],
     [[0.996, 0.242, 0.141, 0.065, 0.337, None], [0.056, 0.033, 0.064, 0.022, 0.069, None]]),
    ("XII ar_bursty heads", [compiler["rows"][0][k][1] for k in ["prev", "ind"]], ["L3H5", "L6H7"]),
    ("XII cuts", {tg: SY(tg, "c1a", "cut") + SY(tg, "c2", "cut") for tg in STITCH9}, {tg: [[4, 4], [4, 4], [3, 4], [4, 4], [4, 4], [4, 4]] * 2 for tg in STITCH9}),
    ("XII to Qwen", [SY("qwen", t, "v") for t in ["c1a", "c2"]], [[0.343, 0.728, 0.881, 0.879, 0.804, 0.904], [0.301, 0.719, 0.723, 0.872, 0.829, 0.902]]),
    ("XII to ProtGPT2", [SY("protgpt2", t, "v") for t in ["c1a", "c2"]], [[0.563, 0.689, 0.830, 0.808, 0.796, 0.821], [0.501, 0.638, 0.634, 0.744, 0.785, 0.757]]),
    ("XII Qwen to synthetic", [SY("qwen", t, "rev") for t in ["c1a", "c2"]], [[0.953, 0.954, 0.954, 0.957, 0.954, 0.956], [0.964, 0.941, 0.925, 0.951, 0.972, 0.955]]),
    ("XII ProtGPT2 to synthetic", [SY("protgpt2", t, "rev") for t in ["c1a", "c2"]], [[0.953, 0.954, 0.954, 0.958, 0.954, 0.956], [0.951, 0.931, 0.930, 0.956, 0.975, 0.959]]),
    ("XII bypass 1st half", {tg: [SX(tg, t, "bypass 1st half") for t in ["c1a", "c2"]] for tg in STITCH9},
     dict(qwen=[[0.956, 0.955, 0.955, 0.955, 0.955, 0.955], [0.965, 0.966, 0.964, 0.965, 0.969, 0.965]],
          protgpt2=[[0.943, 0.943, 0.942, 0.942, 0.943, 0.943], [0.933, 0.931, 0.932, 0.931, 0.931, 0.932]])),
    ("XII bypass 2nd half", {tg: [SX(tg, t, "bypass 2nd half") for t in ["c1a", "c2"]] for tg in STITCH9},
     dict(qwen=[[0.956, 0.967, 0.965, 0.970, 0.963, 0.960], [1.013, 1.010, 0.979, 0.995, 0.987, 0.977]],
          protgpt2=[[0.956, 0.980, 0.965, 0.968, 0.963, 0.957], [1.002, 0.983, 0.963, 0.986, 0.983, 0.973]])),
    ("XII episode-shuffled", {tg: [SX(tg, t, "episode-shuffled") for t in ["c1a", "c2"]] for tg in STITCH9},
     dict(qwen=[[0.977, 0.984, 0.974, 0.971, 0.978, 0.971], [1.009, 1.014, 1.014, 1.008, 1.003, 1.009]],
          protgpt2=[[0.955, 0.959, 0.957, 0.954, 0.955, 0.954], [0.999, 0.998, 0.994, 0.999, 1.000, 0.998]])),
    ("XII row-shuffled", {tg: [SX(tg, t, "row-shuffled")[:3] for t in ["c1a", "c2"]] for tg in STITCH9},
     dict(qwen=[[0.971, None, 0.964], [0.958, None, 0.962]], protgpt2=[[0.955, None, 0.955], [0.970, None, 0.967]])),
    ("XII intact ar_bursty, target", {tg: [compiler["rows"][0]["cells"][t][tg]["intact"] for t in ["c1a", "c2"]] for tg in STITCH9},
     dict(qwen=[[0.954, 0.181], [0.942, 0.155]], protgpt2=[[0.954, 0.555], [0.942, 0.505]])),
    ("XII synthetic slice alone", [[r["alone"][t] for r in compiler["rows"]] for t in ["c1a", "c2"]],
     [[0.980, 0.979, 0.979, 0.978, 0.979, 0.978], [0.961, 0.952, 0.952, 0.967, 0.982, 0.970]]),
    ("XII caption: ar_bursty stitches best everywhere", all(min(SY(tg, t, "v")) == SY(tg, t, "v")[0] for tg in STITCH9 for t in ["c1a", "c2"]), True),
    # Exp 9, Plate XII: closed loop, 64 episodes. Order: RROWS
    ("XII Quad2D post-shock RMSE", RB("quad2d", 0), [1.130, 3.434, 0.053, 0.053, 0.054, 0.033, 0.042, 0.211, 0.035, 0.039, 0.024]),
    ("XII Quad2D peak", RB("quad2d", 1), [1.486, 3.960, 0.130, 0.131, 0.131, 0.076, 0.087, 0.305, 0.079, 0.086, 0.052]),
    ("XII Quad2D settle", [round(v, 1) for v in RB("quad2d", 2)], [84.4, 83.9, 5.0, 5.3, 5.3, 0.2, 1.0, 73.2, 0.2, 0.7, 0.0]),
    ("XII Quad2D crashes of 64", [v * 64 for v in RB("quad2d", 3)], [0.0, 36.0] + [0.0] * 9),
    ("XII Arm2Link post-shock RMSE", RB("arm2link", 0), [1.618, 1.204, 0.107, 0.146, 0.105, 0.131, 0.182, 0.479, 0.145, 0.270, 0.013]),
    ("XII Arm2Link peak", RB("arm2link", 1), [2.325, 1.895, 0.242, 0.265, 0.240, 0.234, 0.378, 0.768, 0.187, 0.223, 0.025]),
    ("XII Arm2Link settle", [round(v, 1) for v in RB("arm2link", 2)], [83.2, 82.6, 11.8, 14.1, 15.3, 15.0, 39.8, 62.4, 14.2, 20.0, 0.0]),
    ("XII Arm2Link crashes of 64", [v * 64 for v in RB("arm2link", 3)], [1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0]),
    ("XII caption: quadrotor, frozen < RowShuffle < best RLS", max(RB("quad2d", 0)[i] for i in [5, 8]) < min(RB("quad2d", 0)[i] for i in [6, 9])
     and max(RB("quad2d", 0)[i] for i in [6, 9]) < min(RB("quad2d", 0)[1:5]), True),
    ("XII caption: arm, best RLS < frozen", min(RB("arm2link", 0)[1:5]) < min(RB("arm2link", 0)[i] for i in [5, 8]), True),
    ("XII demo shock steps", {e: [p["shock"] for p in flight[e]["eps"]] for e in ENVS9}, dict(quad2d=[65, 68], arm2link=[82, 63])),
    ("XII demo quad shock", [[p["post"][k] for k in ["eta1", "m", "F_w"]] for p in flight["quad2d"]["eps"]], [[0.6, 1.42, -1.749], [0.6, 1.579, 4.008]]),
    ("XII demo arm shock", [[p["post"][k] for k in ["m_p", "b1", "b2"]] for p in flight["arm2link"]["eps"]], [[2.909, 0.64, 0.968], [3.56, 0.275, 0.462]]),
    ("XII demo post-shock RMSE", {e: [[p["controllers"][c]["metrics"]["post_shock_rmse"] for c in DRAWN] for p in DEMO9[e]["episodes"]] for e in ENVS9},
     dict(quad2d=[[0.950, 0.044, 0.017, 0.018], [1.263, 0.078, 0.026, 0.036]], arm2link=[[1.986, 0.163, 0.171, 0.117], [1.595, 0.065, 0.078, 0.092]])),
    # Exp 10A & 10B, Plate XIII: Algorithmic Crystal & Pure-Integer Compiler
    ("XIII Qwen3-30B-A3B MoE frac", MOE_FRAC, 0.970),
    ("XIII carving ladder C1a (intact, core_raw, core_chol, attn_only, row_shuffle)",
     [T10A[(c, "c1a")]["final_eval"]["64"] for c in ["intact", "core_raw", "core_chol", "attn_only", "row_shuffle"]],
     [0.150, 0.115, 0.118, 0.112, 0.906]),
    ("XIII carving ladder P2 (intact, core_raw, core_chol, attn_only, row_shuffle)",
     [T10A[(c, "p2")]["final_eval"]["64"] for c in ["intact", "core_raw", "core_chol", "attn_only", "row_shuffle"]],
     [0.207, 0.179, 0.184, 0.187, 0.388]),
    ("XIII tomography P2 erank compression (qwen7b_to_moe)",
     [round(tomo13["p2"]["qwen7b_to_moe"]["conds"][c]["erank"], 1) for c in ["intact", "core_chol", "attn_only"]]
     + [tomo13["p2"]["qwen7b_to_moe"]["erank_delta"]],
     [1393.0, 1048.0, 996.6, -0.285]),
    ("XIII tomography P2 query_quad unmasking (moe_to_qwen7b)",
     [tomo13["p2"]["moe_to_qwen7b"]["conds"][c]["stats"]["query_quad"] for c in ["intact", "core_chol", "attn_only"]],
     [0.502, 0.921, 0.920]),
    ("XIII tomography C1a erank compression (qwen7b_to_moe)",
     [round(tomo13["c1a"]["qwen7b_to_moe"]["conds"][c]["erank"], 1) for c in ["intact", "core_chol", "attn_only"]]
     + [tomo13["c1a"]["qwen7b_to_moe"]["erank_delta"]],
     [1212.3, 902.4, 886.1, -0.269]),
    ("XIII 10B Olsson snap ar_uniform_span_copy (step 900 -> 1200 -> 1832 ind)",
     [curves10b["ar_uniform_span_copy"][i]["ind"] for i in [2, 3, -1]], [0.117, 0.799, 0.966]),
    ("XIII 10B Olsson snap ar_assoc_recall (step 600 -> 900 -> 1832 ind)",
     [curves10b["ar_assoc_recall"][i]["ind"] for i in [1, 2, -1]], [0.043, 0.982, 0.987]),
    ("XIII 10B ar_assoc_recall C2 bidirectional stitch (Qwen, ProtGPT2)",
     [[stitch10b_rows[0]["cells"]["c2"][tg][d] for d in ["ab", "ba"]] for tg in ["qwen_7b", "protgpt2"]],
     [[0.198, 0.262], [0.463, 0.481]]),
    # Exp 11A & 11B, Plate XIV: Pure-Attention Crystal, 288 MB Robotics & Causal Head Knockout
    ("XIV WikiText-2 PPL ratios (OLMoE L0-15, OLMoE L4-11, Qwen-7B L10-17)",
     [round(q["ratio"], 2) for q in ppl14], [3545.22, 32.60, 3.07]),
    ("XIV Qwen-7B Attn-Only continuous transfer (C1a, C2, P2, P3)",
     [[q["intact"], q["attn"], q["rs"]] for q in transfer14[:4]],
     [[0.160, 0.209, 0.599], [0.164, 0.172, 0.862], [0.062, 0.167, 2.230], [0.074, 0.211, 1.098]]),
    ("XIV OLMoE Attn-Only P2 (8L, 16L)",
     [[q["intact"], q["attn"], q["rs"]] for q in transfer14[4:]],
     [[0.280, 0.288, 0.505], [0.274, 0.297, 1.172]]),
    ("XIV Zero-MLP <-> Zero-MLP stitch (OLMoE Attn <-> Qwen-7B Attn P2)",
     [stitch14[0]["ab"], stitch14[0]["ba"]], [0.347, 0.271]),
    ("XIV 288 MB 129.5 Hz Robotics (Qwen3 Attn, RowShuffle, Nominal PD)",
     [round(robo14[0]["mb"], 1), round(robo14[0]["hz"], 1), robo14[0]["rmse"], round(robo14[0]["settle"], 1),
      robo14[1]["rmse"], round(robo14[1]["settle"], 1), robo14[3]["rmse"]],
     [288.3, 129.5, 0.146, 12.1, 0.217, 43.9, 1.618]),
    ("XIV ar_assoc_d512 standalone transfer (C1a, C2)", [TR11B_C1A, TR11B_C2], [0.396, 0.283]),
    ("XIV causal head knockout k=0,1,2,4 & z-scores",
     [ko14["ks"][0]["mse"], ko14["ks"][1]["mse"], round(ko14["ks"][1]["z"], 1),
      ko14["ks"][2]["mse"], round(ko14["ks"][2]["z"], 1), ko14["ks"][2]["rand_mean"], ko14["ks"][2]["rand_std"]],
     [0.353, 0.757, 21.5, 1.176, 30.1, 0.388, 0.026]),
    ("XIV causal head knockout top-2 heads", ko14["ks"][2]["heads"], [[2, 1], [2, 0]]),
    # Phase II-VIII, Plates XV-XX parity checks
    ("XV AUROC (Phi_kcomp, Bento, Wang)", [q["v"] for q in gen15["auroc"]], [1.0, 0.906, 0.781]),
    ("XV Proteins beta*=8 unlock", [gen15["prot_unlock"]["beta"], gen15["prot_unlock"]["b1"], gen15["prot_unlock"]["b8"]], [8.0, 1.094, 0.296]),
    ("XVI Pythia-12B unheated -> heated revival", [pythia7[-1]["unheated"], pythia7[-1]["heated"], pythia7[-1]["beta"]], [1.021, 0.131, 0.5]),
    ("XVI ALiBi <-> RoPE rigid stitch", [pe_depth["stitch"]["a2r"], pe_depth["stitch"]["r2a"]], [0.246, 0.258]),
    ("XVII Lie-Trotter L3 selectivity & P2 gate", [round(lt_layers[3]["ratio"], 0), round(coproc17["p2_gate"] * 1e7, 2)], [30945.0, 1.1]),
    ("XVII 288 MB Coprocessor telemetry", [round(coproc17["telem"]["mb"], 1), round(coproc17["telem"]["vram"], 1), round(coproc17["telem"]["swap_us"], 2), coproc17["telem"]["forget"]], [288.1, 329.5, 0.38, 0.0]),
    ("XVIII 16-expert ALU surgery (Kill on K24, Restore on Stripped)", [moe18["alu"]["nec"][0]["acc"], moe18["alu"]["nec"][1]["acc"], moe18["alu"]["suff"][0]["acc"], moe18["alu"]["suff"][1]["acc"]], [0.99, 0.25, 0.0, 0.97]),
    ("XIX Triple cartridge O(1) swap & unplug diff", [mod19["states"][4]["hv2_a"], mod19["states"][4]["hv2_s"], mod19["states"][4]["leak"], mod19["unplug_diff"]], [1.0, 1.0, 0.0, 0.0]),
    ("XX Teleport Qwen-7B -> Llama-8B quad2d (Native, Rigid O(d), Plato English, Rand)", [tele_pairs[0]["quad2d"][k] for k in ["native", "proc", "plato", "rand"]], [0.067, 0.096, 2.159, 2.159]),
    ("XX Teleport Feynman v2 -> Qwen3-30B quad2d (Native, Rigid O(d), Ridge)", [tele_pairs[3]["quad2d"][k] for k in ["native", "proc", "ridge"]], [0.042, 0.372, 0.086]),
]
assert [round(T10A[(c, "c1a")]["final_eval"]["64"], 4) for c in ["intact", "attn_only"]] == [0.1497, 0.1120]
assert [round(T10A[(c, "p2")]["final_eval"]["64"], 4) for c in ["intact", "attn_only"]] == [0.2073, 0.1874]
assert [round(robo14[i]["rmse"], 4) for i in [0, 1, 3]] == [0.1457, 0.2166, 1.6179]
assert [round(TR11B_C1A, 4), round(TR11B_C2, 4)] == [0.3962, 0.2827]
r3d = lambda x: {k: r3(v) for k, v in x.items()} if isinstance(x, dict) else r3(x)
bad = [f"parity {name}: disk {r3d(got)} != expected {want}" for name, got, want in EXPECT if r3d(got) != want]
assert not bad, "\n".join(bad)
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
.sub{grid-column:2;font:italic 19px/1.4 var(--serif);color:var(--gr);margin-top:18px;max-width:780px}
.facts{grid-column:2;font:12px var(--mono);color:var(--gr);margin-top:18px;letter-spacing:.02em}
.key{grid-column:2;font:11.5px/1.5 var(--sans);color:var(--gr);margin-top:14px;padding-top:12px;border-top:1px solid var(--rule)}
section{display:grid;grid-template-columns:240px minmax(0,1fr);gap:56px;border-top:1px solid var(--rule);padding:48px 0 56px}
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
.read{font:12px var(--mono);font-variant-numeric:tabular-nums;color:var(--gr);min-height:18px;margin-top:14px;white-space:pre-wrap}
.big{font:400 40px var(--mono);font-variant-numeric:tabular-nums;color:var(--ink);letter-spacing:-.02em}
.cell{cursor:crosshair}
#play10,#play12,#play14,#play20{margin-left:auto}
canvas{display:block;width:100%}
.scrub{cursor:ew-resize;touch-action:none}
#c2 span:first-child{width:100%}
.spec-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px 22px}
@media (max-width:860px){.spec-grid{grid-template-columns:1fr}}
.spec-card{background:var(--sheet);border:1px solid var(--rule);padding:11px 13px 9px;display:flex;flex-direction:column;gap:6px}
.spec-card.wide{grid-column:1/-1}
.spec-head{display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px solid var(--rule);padding-bottom:5px;flex-wrap:wrap}
.spec-left{display:flex;align-items:baseline;gap:7px;min-width:0}
.spec-code{font:600 11px var(--mono);color:var(--blue);letter-spacing:.02em;flex-shrink:0}
.spec-title{font:600 12.5px var(--sans);color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.spec-badge{font:600 8.5px var(--mono);letter-spacing:.04em;padding:2px 6px;border:1px solid var(--rule);white-space:nowrap;flex-shrink:0}
.spec-badge.real{color:var(--blue);background:#EEF2F8;border-color:#C5D2E4}
.spec-badge.nomodel{color:var(--gr);background:var(--paper);border-color:var(--rule)}
.spec-desc{font:11.5px/1.38 var(--sans);color:#3B3935;margin:0}
.spec-legend{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:center;font:11px/1.3 var(--mono);color:var(--ink);background:var(--sheet);border:1px solid var(--rule);padding:8px 12px;margin:0 0 14px}
.spec-leg-item{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.spec-sw{display:inline-block;width:16px;height:0;border-top:2px solid var(--ink)}
.spec-sw.blue{border-color:var(--blue)}
.spec-sw.grey{border-color:var(--ctrl);border-top-style:dashed}
.spec-sw.red{width:8px;height:8px;border:none;border-radius:50%;background:var(--red)}
.spec-viz{width:100%}
.spec-viz canvas{display:block;width:100%;height:auto}
.spec-sub{font:10px/1.35 var(--mono);font-variant-numeric:tabular-nums;color:var(--gr);min-height:14px;white-space:normal;word-break:break-word}
.prompt-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin-top:2px}
.prompt-box{background:var(--paper);border:1px solid var(--rule);padding:8px 10px;font:10.5px/1.38 var(--mono);color:var(--ink);white-space:pre-wrap;overflow:hidden}
.prompt-lbl{font:600 9.5px var(--sans);text-transform:uppercase;letter-spacing:.08em;color:var(--gr);margin-bottom:5px;display:flex;justify-content:space-between;border-bottom:1px solid var(--rule);padding-bottom:3px}
.prompt-tgt{color:var(--ink);font-weight:700;background:#EFECE4;padding:0 4px}
@media (prefers-reduced-motion:reduce){animateMotion{display:none}}
"""

JS = r"""
const D=JSON.parse(document.getElementById('data').textContent);
const NS='http://www.w3.org/2000/svg',C={blue:'#1B3B6F',red:'#C83E2B',ink:'#141413',gr:'#5E5B55',rule:'#DFDCD4',ctrl:'#9B968C',forest:'#2F6B4F',tint:'#EFECE4',paper:'#F7F5F0',sheet:'#FCFBF8'};
const $=s=>document.querySelector(s);
function E(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)k==='text'?e.textContent=a[k]:e.setAttribute(k,a[k]);p&&p.appendChild(e);return e}
function svg(host,w,h){host.innerHTML='';return E('svg',{viewBox:`0 0 ${w} ${h}`},host)}
const f=(x,d=3)=>x.toFixed(d),pct=x=>(100*x).toFixed(1)+'%',int=x=>x.toLocaleString('en-US');
function tabs(host,label,opts,get,set){const s=document.createElement('span');if(label){const i=document.createElement('i');i.textContent=label;s.appendChild(i)}
 for(const [v,t] of opts){const b=document.createElement('button');b.textContent=t;b.className=get()===v?'on':'';
  b.onclick=()=>{set(v);[...s.querySelectorAll('button')].forEach(x=>x.className=x===b?'on':'')};s.appendChild(b)}host.appendChild(s);return s}
const TN={recall:'Recall',regression:'Regression',dynamics:'Dynamics',housing:'Housing',bilinear:'Bilinear'};
const OP=['recall','regression','dynamics','housing'];

/* ---------- I ---------- */
const P1={t:'recall'};
function plate1(){
 const o=D.operator[P1.t],W=900,H=295,s=svg($('#p1'),W,H),y0=124,bx=300,bw=420,col=bw/6;
 const path=`M20 ${y0} H880`;E('path',{d:path,stroke:C.rule,fill:'none'},s);
 [[20,'input'],[880,'output']].forEach(([x,t],i)=>{E('circle',{cx:x,cy:y0,r:3,fill:C.ink},s);E('text',{x,y:y0+24,'text-anchor':i?'end':'start',text:t},s)});
 [[160,'Linear'],[800,'Linear']].forEach(([x,t])=>{E('rect',{x:x-26,y:y0-34,width:52,height:68,fill:'#FCFBF8',stroke:C.blue},s);E('text',{x,y:y0+4,'text-anchor':'middle',class:'k',text:t},s)});
 E('text',{x:480,y:y0+162,'text-anchor':'middle',class:'m',text:`${int(o.trainable)} trained  ·  ${int(o.frozen)} frozen`},s);
 E('path',{d:`M134 ${y0+44} v6 H826 v-6`,fill:'none',stroke:C.ctrl},s);
 E('rect',{x:bx,y:y0-92,width:bw,height:184,fill:'#FCFBF8',stroke:C.ink},s);
 const crit=new Map(o.critical.map(([l,h,v])=>[l+'_'+h,v])),al=new Set(o.align.map(([l,h])=>l+'_'+h));
 const layers=D.slices.llama.mid,nl=layers[1]-layers[0]+1;
 E('text',{x:bx,y:12,style:'fill:'+C.gr,text:'red: removing this head alone raises error  ·  blue: attends to answer'},s);
 for(let i=0;i<nl;i++){const L=layers[0]+i,cx=bx+col*i+col/2;
  E('text',{x:cx,y:y0-98,'text-anchor':'middle',class:'m',text:'L'+L},s);
  for(let h=0;h<32;h++){const y=y0-84+h*5.25,key=L+'_'+h;
   E('rect',{x:cx-18,y,width:36,height:3,fill:crit.has(key)?C.red:al.has(key)?C.blue:C.rule},s);
  }}
 o.critical.forEach(([l,h],i)=>E('text',{x:bx+col*(l-layers[0])+col/2,y:y0+108+i*15,'text-anchor':'middle',class:'m',style:'fill:'+C.red,text:`L${l}H${h}`},s));
 const p=E('circle',{r:2.5,fill:C.blue},s);E('animateMotion',{dur:'3.2s',repeatCount:'indefinite',path},p);
 $('#p1m').innerHTML=o.metric==='bit error'
  ?`<span class="big">${pct(o.value)}</span><div class="read">${pct(o.value)} of bits wrong (guessing: 50%)  ·  ${o.L} pairs, trained on ≤${o.train_max}${o.seeds.length?'  ·  seeds '+o.seeds.map(x=>f(x)).join(' '):''}</div>`
  :`<span class="big">${f(o.value)}</span><div class="read">${o.metric}  ·  L=${o.L}, trained on L≤${o.train_max}</div>`;
}
tabs($('#c1'),'',OP.map(t=>[t,TN[t]]),()=>P1.t,v=>{P1.t=v;plate1()});

/* ---------- II ---------- */
const P2={view:'ko',m:'llama',t:'recall',mode:'mean',g:'prev',k:'1',sm:'llama_8b',st:'housing',sk:'4'};
function heads2(pr,hit,val,title){
 const W=900,nh=pr.n,cw=(W-60)/nh,ch=Math.min(22,cw),ty=20,s=svg($('#p2'),W,ty+6*ch+30),mx=Math.max(...pr.heads.map(val));
 E('text',{x:60,y:12,class:'k',text:title},s);
 pr.heads.forEach(hd=>{const [L,H]=hd,r=L-pr.layers[0],x=60+H*cw,y=ty+r*ch,on=hit.has(L+'_'+H);
  const c=E('rect',{x:x+(on?1.5:1),y:y+(on?1.5:1),width:cw-(on?3:2),height:ch-(on?3:2),fill:C.ink,'fill-opacity':.04+.9*val(hd)/mx,stroke:on?C.red:'none','stroke-width':on?2:0,class:'cell'},s);
  c.onmouseenter=()=>{$('#r2').textContent=`L${L}H${H}   induction ${f(hd[2])}   prev-token ${f(hd[3])}   dup-token ${f(hd[4])}   entropy ${f(hd[5],2)}`+(pr.dims?`   head dim ${pr.dims[r]}`:'')}});
 pr.layers.forEach((L,r)=>E('text',{x:50,y:ty+r*ch+ch/2+4,'text-anchor':'end',class:'m',text:'L'+L},s));
 for(let H=0;H<nh;H+=nh>40?8:4)E('text',{x:60+H*cw+cw/2,y:ty+6*ch+16,'text-anchor':'middle',class:'m',text:'H'+H},s);
 s.onmouseleave=()=>{$('#r2').textContent=''}}
function plate2s(){
 const M=D.suff[P2.sm],T=M.tasks[P2.st],q=T.ks[P2.sk],W=900;
 heads2(M.probe,new Set(q.heads.map(([l,h])=>l+'_'+h)),h=>Math.max(h[2],h[3]),'Each cell is one attention head; darker = stronger English head (red outline = kept)');
 const b=svg($('#p2b'),W,184),x0=170,x1=W-230,yb=162,top=Math.max(T.chance,T.all,T.base,q.eng,...q.rand[2])*1.05,X=v=>x0+(x1-x0)*v/top;
 E('line',{x1:x0,x2:x1,y1:yb,y2:yb,stroke:C.rule},b);
 for(const t of [0,top/2,top].map(v=>+v.toFixed(2)))E('text',{x:X(t),y:yb+16,'text-anchor':'middle',class:'m',text:t},b);
 E('line',{x1:X(T.chance),x2:X(T.chance),y1:12,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},b);
 E('text',{x:X(T.chance),y:8,'text-anchor':'middle',class:'k',text:T.chance_name},b);
 const R=(y,lab,v,col,txt)=>{E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:lab},b);
  E('line',{x1:X(0),x2:X(v),y1:y,y2:y,stroke:col,'stroke-width':1},b);E('circle',{cx:X(v),cy:y,r:4,fill:col},b);
  E('text',{x:X(v)+10,y:y+4,class:'m k',text:txt||f(v)},b)};
 R(30,'Intact',T.base,C.blue);
 R(64,`Keep ${P2.sk} English`,q.eng,C.red,`${f(q.eng)}   ${pct(q.suff)} recovered`);
 const [m,sd,dr]=q.rand,y=98;E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:`Keep ${P2.sk} random ×${dr.length}`},b);
 E('rect',{x:X(m-sd),y:y-6,width:Math.max(1,X(m+sd)-X(m-sd)),height:12,fill:C.tint},b);
 dr.forEach(d=>E('line',{x1:X(d),x2:X(d),y1:y-6,y2:y+6,stroke:C.ctrl},b));
 E('text',{x:X(Math.max(m+sd,...dr))+10,y:y+4,class:'m',text:`${f(m)} ± ${f(sd)}   ${pct(q.rsuff)}`},b);
 R(132,'All heads ablated',T.all,C.ctrl);
 $('#r2b').textContent=`${M.name}  ·  ${T.metric}  ·  L=${T.L}  ·  keep ${P2.sk} of ${T.n} heads (${pct(q.frac)}), mean-ablate the rest`;
 $('#n2').textContent='recovered = (all ablated − kept) / (all ablated − intact)';
}
function plate2(){
 if(P2.view==='suff')return plate2s();
 const pr=D.probes[P2.m],K=D.knock[P2.m][P2.t],row=P2.k==='0'?null:K.modes[P2.mode][P2.k]||null;
 const W=900,gi=P2.g==='prev'?3:2,hit=new Set(row?row[P2.g][1].map(([l,h])=>l+'_'+h):[]);
 heads2(pr,hit,hd=>hd[gi],P2.g==='prev'?'Each cell is one attention head; darker = attends more to previous token':'Each cell is one attention head; darker = stronger induction score');
 // comparison
 const b=svg($('#p2b'),W,150),x0=170,x1=W-90,top=Math.max(K.chance,K.base,row?row[P2.g][0]:0,row?row.rand[0]+row.rand[1]:0)*1.05,X=v=>x0+(x1-x0)*v/top;
 E('line',{x1:x0,x2:x1,y1:128,y2:128,stroke:C.rule},b);
 for(const t of [0,top/2,top].map(v=>+v.toFixed(2)))E('text',{x:X(t),y:144,'text-anchor':'middle',class:'m',text:t},b);
 E('line',{x1:X(K.chance),x2:X(K.chance),y1:12,y2:128,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},b);
 E('text',{x:X(K.chance),y:8,'text-anchor':'middle',class:'k',text:K.chance_name},b);
 const R=(y,lab,v,col)=>{E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:lab},b);
  E('line',{x1:X(0),x2:X(v),y1:y,y2:y,stroke:col,'stroke-width':1},b);E('circle',{cx:X(v),cy:y,r:4,fill:col},b);
  E('text',{x:X(v)+10,y:y+4,class:'m k',text:f(v)},b)};
 R(30,'Intact',K.base,C.blue);
 if(row){const heads=row[P2.g][1].map(([l,h])=>`L${l}H${h}`);
  R(64,heads.length>2?`${heads.length} heads`:heads.join(' + '),row[P2.g][0],C.red);
  const [m,sd,dr]=row.rand,y=98;E('text',{x:x0-14,y:y+4,'text-anchor':'end',class:'k',text:'Random ×'+dr.length},b);
  E('rect',{x:X(m-sd),y:y-6,width:Math.max(1,X(m+sd)-X(m-sd)),height:12,fill:C.tint},b);
  dr.forEach(d=>E('line',{x1:X(d),x2:X(d),y1:y-6,y2:y+6,stroke:C.ctrl},b));
  E('text',{x:X(m+sd)+10,y:y+4,class:'m',text:`${f(m)} ± ${f(sd,sd<.001?4:3)}`},b)}
 $('#r2b').textContent=`${K.backbone}  ·  ${P2.t==='recall'?'bit error':'MSE, second half'}  ·  L=${K.L}  ·  ${P2.mode}-ablated`+(P2.k!=='0'&&!row?`  ·  k=${P2.k} not run`:'');
 $('#n2').textContent=D.notes[P2.m]||'';
}
const c2=$('#c2'),re2=k=>v=>{P2[k]=v;plate2()};
function ctl2(){c2.innerHTML='';
 tabs(c2,'mode',[['ko','Knockout (Necessity)'],['suff','Sufficiency']],()=>P2.view,v=>{P2.view=v;ctl2();plate2()});
 if(P2.view==='suff'){
  tabs(c2,'model',Object.keys(D.suff).map(m=>[m,D.suff[m].name]),()=>P2.sm,v=>{P2.sm=v;if(!D.suff[v].tasks[P2.st])P2.st=Object.keys(D.suff[v].tasks)[0];ctl2();plate2()});
  tabs(c2,'task',Object.keys(D.suff[P2.sm].tasks).map(t=>[t,TN[t]]),()=>P2.st,re2('st'));
  tabs(c2,'kept heads',Object.keys(D.suff[P2.sm].tasks[P2.st].ks).map(k=>[k,k]),()=>P2.sk,re2('sk'));return}
 tabs(c2,'model',Object.keys(D.knock).map(m=>[m,D.models[m]]),()=>P2.m,v=>{P2.m=v;if(!D.knock[v][P2.t])P2.t=Object.keys(D.knock[v])[0];ctl2();plate2()});
 tabs(c2,'task',Object.keys(D.knock[P2.m]).map(t=>[t,TN[t]]),()=>P2.t,re2('t'));
 tabs(c2,'ablation',[['mean','Mean'],['zero','Zero']],()=>P2.mode,re2('mode'));
 tabs(c2,'group',[['prev','PrevToken'],['ind','Induction']],()=>P2.g,re2('g'));
 tabs(c2,'k',['0','1','2','4','8','16'].map(k=>[k,k]),()=>P2.k,re2('k'))}
ctl2();

/* ---------- III ---------- */
const P3={i:0};
const STY={f1:[C.blue,2,''],f2:[C.blue,1,'6 3'],f3:[C.blue,1,'1.5 2.5'],f4:[C.blue,1,''],f5:[C.blue,1,'8 2 1.5 2'],scratch:[C.ink,1,''],scratch2:[C.ink,1,'6 3'],control:[C.ctrl,1,'4 3'],bayes:[C.forest,1.25,'1 3']};
function plate3(){
 const c=D.curves[P3.i],W=900,H=380,l=56,r=195,t=16,bt=44,s=svg($('#p3'),W,H);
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
  if(q.kind==='f1'||q.kind==='scratch')q.pts.forEach(p=>E('circle',{cx:X(p[0]),cy:Y(p[1]),r:q.kind==='f1'?3:2,fill:col},s));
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
 const W=900,ms=Object.keys(D.depth),pw=(W-120)/ms.length,names=['Early','Mid','Late','Reversed','RowShuffle'],rh=42,H=names.length*rh+56,s=svg($('#p4'),W,H);
 names.forEach((n,i)=>E('text',{x:0,y:30+i*rh+4,class:'k',text:n==='RowShuffle'?'Shuffled weights':n},s));
 ms.forEach((m,j)=>{const x0=120+j*pw+10,x1=x0+pw-60,X=v=>x0+(x1-x0)*v/.5;
  E('text',{x:x0,y:8,class:'k',text:m},s);
  E('line',{x1:X(.5),x2:X(.5),y1:16,y2:H-36,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  E('line',{x1:X(0),x2:X(0),y1:16,y2:H-36,stroke:C.forest,'stroke-dasharray':'1 3'},s);
  [0,.25,.5].forEach(v=>E('text',{x:X(v),y:H-20,'text-anchor':'middle',class:'m',text:v},s));
  E('text',{x:X(.5),y:H-4,'text-anchor':'middle',class:'k',text:'guess zero'},s);E('text',{x:X(0),y:H-4,'text-anchor':'middle',fill:C.forest,style:'fill:'+C.forest,text:'Bayes'},s);
  const seen={};D.depth[m].forEach(d=>{const i=names.indexOf(d.name),o=seen[d.name]=(seen[d.name]||0)+1,y=30+i*rh+(o-1)*16,ex=d.src.startsWith('exp1');
   const col=d.name==='RowShuffle'?C.ctrl:C.blue;
   E('line',{x1:X(.5),x2:X(d.v),y1:y,y2:y,stroke:col},s);
   const c=E('circle',{cx:X(d.v),cy:y,r:4,fill:ex?'#F7F5F0':col,stroke:col,'stroke-width':1.25},s);
   E('text',{x:X(d.v)-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.v)},s);
   c.onmouseenter=()=>{$('#r4').textContent=`${m}  ${d.name==='RowShuffle'?'Shuffled weights':d.name}  bit error ${f(d.v,4)} at L=${d.L}   ${d.src}`}})});
 s.onmouseleave=()=>{$('#r4').textContent=''};
}

/* ---------- V ---------- */
function plate5(){
 const W=900,R=D.docking,rh=44,H=R.length*rh+60,s=svg($('#p5'),W,H),cols=[[170,380,'ρ  prev-token · key-bind',d=>d.prev,-0.25,1],[420,630,'ρ  induction · value-retrieval',d=>d.ind,-0.25,1],[670,840,'bit error  intact → knockout',null,0,.5]];
 cols.forEach(([a,b,t,g,mn,mx])=>{const X=v=>a+(b-a)*(v-mn)/(mx-mn);E('text',{x:a,y:10,class:'k',text:t},s);
  E('line',{x1:a,x2:b,y1:H-40,y2:H-40,stroke:C.rule},s);
  if(mn<0)E('line',{x1:X(0),x2:X(0),y1:20,y2:H-40,stroke:C.rule,'stroke-dasharray':'2 2'},s);
  (mn<0?[-0.25,0,0.5,1]:[0,0.25,0.5]).forEach(v=>E('text',{x:X(v),y:H-24,'text-anchor':'middle',class:'m',text:v},s));
  R.forEach((d,i)=>{const y=40+i*rh;E('line',{x1:a,x2:b,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
   if(g){const [rho,p]=g(d);E('circle',{cx:X(rho),cy:y,r:4.5,fill:C.blue},s);E('text',{x:X(rho)+(rho>.75*mx?-10:10),y:y-8,'text-anchor':rho>.75*mx?'end':'start',class:'m k',text:f(rho)},s);
    E('rect',{x:X(rho)-8,y:y-8,width:16,height:16,fill:'transparent'},s).onmouseenter=()=>{$('#r5').textContent=`${d.label}   ρ ${f(rho)}   permutation p ${f(p,4)}`}}
   else{const ko=d.ko===null?d.base:d.ko;E('line',{x1:X(d.base),x2:X(ko),y1:y,y2:y,stroke:C.red,'stroke-width':1},s);E('circle',{cx:X(d.base),cy:y,r:4,fill:'#F7F5F0',stroke:C.ink},s);
    if(d.ko!==null){E('circle',{cx:X(ko),cy:y,r:4.5,fill:C.red},s);E('text',{x:X(ko)+8,y:y+4,class:'m k',text:f(ko)},s);
     E('text',{x:X(Math.min(d.base,ko))-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.base)},s)}
    else E('text',{x:X(d.base)-8,y:y+4,'text-anchor':'end',class:'m',text:f(d.base)},s);
    E('rect',{x:a,y:y-10,width:b-a,height:20,fill:'transparent'},s).onmouseenter=()=>{$('#r5').textContent=d.ko===null?`${d.label}   intact ${f(d.base)} at L=${d.L}   no knockout run`:`${d.label}   L${d.head[0]}H${d.head[1]} mean-ablated   ${f(d.base)} → ${f(d.ko)} at L=${d.L}`}}})});
 R.forEach((d,i)=>{const y=40+i*rh;E('text',{x:0,y:y+1,class:'k',text:d.label},s);E('text',{x:0,y:y+15,class:'m',text:'resid. std '+d.std.toPrecision(3)},s)});
 s.onmouseleave=()=>{$('#r5').textContent=''};
}
/* ---------- VI ---------- */
const P6={t:'c1a'};
const FMT={f:v=>f(v),x:v=>v.toFixed(1)+'×',i:v=>String(v)};
function plate6(){
 const c=D.scale[P6.t],F=FMT[c.fmt],W=900,H=400,l=56,r=170,t=16,bt=76,s=svg($('#p6'),W,H),x1=W-r;
 const lx=Math.log(.35),hx=Math.log(100),X=v=>l+(x1-l)*(Math.log(v)-lx)/(hx-lx);
 const top=Math.max(...c.pts.map(p=>p.v),...c.rs.map(p=>p.v),...c.refs.map(q=>q.v))*1.1,Y=v=>H-bt-(H-bt-t)*v/top;
 E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
 [0,top/3,2*top/3].map(v=>c.fmt==='i'?Math.round(v):+v.toPrecision(2)).forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 E('text',{x:l,y:t-4,text:c.ylab},s);
 const fams=['Qwen2.5','Gemma 4'],placed=[],ends=[];
 fams.forEach((fm,i)=>{const y=H-bt+18+i*16;E('text',{x:l-8,y,'text-anchor':'end',text:fm},s);
  [...new Set(c.pts.filter(p=>p.fam===fm).map(p=>p.size))].forEach(z=>E('text',{x:X(z),y,'text-anchor':'middle',class:'m',text:z+'B'},s))});
 E('text',{x:x1,y:H-6,'text-anchor':'end',text:'parameters (log)'},s);
 c.refs.forEach(q=>{const [col,w,da]=STY[q.kind];E('line',{x1:l,x2:x1,y1:Y(q.v),y2:Y(q.v),stroke:col,'stroke-width':w,'stroke-dasharray':da},s);ends.push({y:Y(q.v),t:`${q.name}  ${F(q.v)}`,col})});
 const lab=(x,y,txt,col,order,opt)=>{for(const o of order){const [dx,dy,a]={r:[8,4,'start'],l:[-8,4,'end'],u:[0,-9,'middle'],d:[0,16,'middle']}[o];
   const e=E('text',{x:x+dx,y:y+dy,'text-anchor':a,class:'m',style:`fill:${col};stroke:#F7F5F0;stroke-width:3px;paint-order:stroke`,text:txt},s),b=e.getBBox();
   if((!opt&&o===order[order.length-1])||!placed.some(q=>b.x<q.x+q.width&&q.x<b.x+b.width&&b.y<q.y+q.height&&q.y<b.y+b.height)){placed.push(b);return}e.remove()}};
 const hov=(p,x,y,what)=>E('circle',{cx:x,cy:y,r:8,fill:'transparent'},s).onmouseenter=()=>{$('#r6').textContent=`${p.name}  ${what}  ${p.info}`};
 c.lines.forEach(ln=>{const q=c.pts.filter(p=>p.line===ln.name).sort((a,b)=>a.size-b.size),hollow=ln.fam==='Gemma 4';
  E('path',{d:q.map((p,j)=>(j?'L':'M')+X(p.size)+' '+Y(p.v)).join(' '),fill:'none',stroke:C.blue,'stroke-width':1.5,'stroke-dasharray':ln.dash},s);
  q.forEach(p=>E('circle',{cx:X(p.size),cy:Y(p.v),r:3.5,fill:hollow?'#F7F5F0':C.blue,stroke:C.blue,'stroke-width':1.5},s));
  const e=q[q.length-1];ends.push({y:Y(e.v),t:ln.name,col:C.blue})});
 c.rs.forEach(p=>E('rect',{x:X(p.size)-3,y:Y(p.v)-3,width:6,height:6,fill:C.ctrl},s));
 (c.seeds||[]).forEach(p=>{E('circle',{cx:X(p.size),cy:Y(p.v),r:3.5,fill:'#F7F5F0',stroke:C.blue,'stroke-width':1.25},s);hov(p,X(p.size),Y(p.v),'extra seed')});
 if(c.rs.length){const e=c.rs.reduce((a,b)=>a.size>b.size||(a.size===b.size&&a.v>b.v)?a:b);ends.push({y:Y(e.v),t:c.rsname,col:C.ctrl})}
 c.pts.forEach(p=>{lab(X(p.size),Y(p.v),F(p.v),C.ink,p.fam==='Qwen2.5'?['u','r','d','l']:['d','l','u','r']);hov(p,X(p.size),Y(p.v),'frozen')});
 if(c.fmt!=='x')c.rs.forEach(p=>{lab(X(p.size),Y(p.v),F(p.v),C.gr,['r','l','u','d'],true);hov(p,X(p.size),Y(p.v),'shuffled weights')});
 else c.rs.forEach(p=>hov(p,X(p.size),Y(p.v),'null'));
 ends.sort((a,b)=>a.y-b.y);for(let i=1;i<ends.length;i++)ends[i].y=Math.max(ends[i].y,ends[i-1].y+14);
 const over=ends[ends.length-1].y-(H-bt);if(over>0)ends.forEach(e=>e.y-=over);
 for(let i=ends.length-2;i>=0;i--)ends[i].y=Math.min(ends[i].y,ends[i+1].y-14);
 ends.forEach(e=>E('text',{x:x1+28,y:e.y+4,style:`fill:${e.col}`,text:e.t},s));
 s.onmouseleave=()=>{$('#r6').textContent=''};
}
tabs($('#c6'),'',Object.entries(D.scale).map(([k,c])=>[k,c.title]),()=>P6.t,v=>{P6.t=v;plate6()});

/* ---------- VII ---------- */
const P7={i:0,d:0};
function plate7(){
 const c=D.stitch[P7.i].dirs[P7.d],W=900,a=E('svg',{viewBox:`0 0 ${W} 96`},(($('#p7').innerHTML=''),$('#p7'))),y=40;
 const box=(x,w,t1,t2,col)=>{E('rect',{x,y:y-28,width:w,height:56,fill:'#FCFBF8',stroke:col},a);
  E('text',{x:x+w/2,y:y-4,'text-anchor':'middle',class:'k',text:t1},a);E('text',{x:x+w/2,y:y+14,'text-anchor':'middle',class:'m',text:t2},a)};
 box(0,250,c.src,`L${c.front[0]}–${c.front[1]} frozen · prev-token L${c.prev[0]}H${c.prev[1]}`,C.blue);
 box(W-250,250,c.dst,`L${c.back[0]}–${c.back[1]} frozen · induction L${c.ind[0]}H${c.ind[1]}`,C.blue);
 box(325,250,'Linear map, fitted on activations only',`val R² ${f(c.r2)}  ·  no task training`,C.ink);
 [[250,325],[575,W-250]].forEach(([p,q])=>{E('line',{x1:p,x2:q-6,y1:y,y2:y,stroke:C.ink},a);E('path',{d:`M${q-6} ${y-4} L${q} ${y} L${q-6} ${y+4}Z`,fill:C.ink},a)});
 E('text',{x:W/2,y:92,'text-anchor':'middle',class:'m',text:`fit at L=${c.cal}  ·  tested at L=${c.test} (${c.test/c.cal}× OOD)`},a);
 const rh=26,H=c.rows.length*rh+36,b=E('svg',{viewBox:`0 0 ${W} ${H}`,style:'margin-top:24px'},$('#p7')),x0=215,x1=W-180;
 const top=Math.max(c.trivial,...c.rows.map(q=>q.v||0))*1.05,X=v=>x0+(x1-x0)*v/top,yb=H-28;
 E('line',{x1:x0,x2:x1,y1:yb,y2:yb,stroke:C.rule},b);
 [0,.5,1].filter(v=>v<=top).forEach(v=>E('text',{x:X(v),y:yb+16,'text-anchor':'middle',class:'m',text:v},b));
 E('text',{x:x0,y:8,text:c.task+`, L=${c.test}`},b);
 E('line',{x1:X(c.trivial),x2:X(c.trivial),y1:12,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},b);
 E('text',{x:X(c.trivial),y:8,'text-anchor':'middle',class:'k',text:'guess zero'},b);
 const COL={intact:C.blue,stitch:C.blue,bypass:C.red,control:C.ctrl};
 c.rows.forEach((q,i)=>{const yy=24+i*rh,col=COL[q.kind],bold=q.kind==='stitch';
  E('text',{x:x0-14,y:yy+4,'text-anchor':'end',class:'k',style:bold?'font-weight:600':'',text:q.name},b);
  if(q.v===null){E('text',{x:X(0),y:yy+4,class:'m',text:'not run'},b)}
  else{E('line',{x1:X(0),x2:X(q.v),y1:yy,y2:yy,stroke:col,'stroke-width':bold?2.5:1},b);E('circle',{cx:X(q.v),cy:yy,r:bold?5:4,fill:col},b);
   const skTxt=Math.round(100*c.skill)>=99?'  matches weaker model':`  ${Math.round(100*c.skill)}% of weaker model`;
   E('text',{x:X(q.v)+10,y:yy+4,class:'m k',style:bold?'font-weight:600':'',text:f(q.v)+(bold?skTxt:'')},b)}
  E('rect',{x:0,y:yy-rh/2,width:W,height:rh,fill:'transparent'},b).onmouseenter=()=>{$('#r7').textContent=`${q.name}   ${q.v===null?'':f(q.v)+'   '}${q.desc}`}});
 b.onmouseleave=()=>{$('#r7').textContent=''};
 $('#r7b').textContent=`ridge α ${c.alpha}  ·  ${c.n_test} test episodes  ·  100% = matches weaker model`;
}
function ctl7(){const h=$('#c7');h.innerHTML='';
 tabs(h,'',D.stitch.map((c,i)=>[i,c.label]),()=>P7.i,v=>{P7.i=v;P7.d=0;ctl7();plate7()});
 if(D.stitch[P7.i].dirs.length>1)tabs(h,'direction',D.stitch[P7.i].dirs.map((d,i)=>[i,d.label]),()=>P7.d,v=>{P7.d=v;plate7()})}
ctl7();
/* ---------- VIII ---------- */
const P8={t:'olmo'};
const ESTY={t1a:[C.blue,1,'1.5 2.5'],tc1a:[C.blue,2,''],tl4b:[C.blue,1,'6 3'],s1:[C.ink,1.5,''],s2:[C.ink,1,'6 3']};
function logx(xs,a,b){const pos=xs.filter(v=>v>0),lo=Math.log(Math.min(...pos)),hi=Math.log(Math.max(...pos)),g=xs.includes(0)?30:0;
 return v=>v===0?a:a+g+(b-a-g)*(Math.log(v)-lo)/(hi-lo)}
const tok=v=>v===0?'0':v>=1000?(v/1000).toPrecision(3).replace(/\.?0+$/,'')+'T':v+'B',stp=v=>v>=1000?v/1000+'k':String(v);
function epanel(s,X,a,b,y0,y1,ymax,ticks,lab){const Y=v=>y1-(y1-y0)*v/ymax;
 ticks.forEach(v=>{E('line',{x1:a,x2:b,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:a-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 if(lab)E('text',{x:a,y:y0-6,text:lab},s);return Y}
function eline(s,X,Y,pts,col,w,da,dots){const q=pts.filter(p=>p[1]!==null);
 E('path',{d:q.map((p,i)=>(i?'L':'M')+X(p[0])+' '+Y(p[1])).join(' '),fill:'none',stroke:col,'stroke-width':w,'stroke-dasharray':da},s);
 if(dots)q.forEach(p=>E('circle',{cx:X(p[0]),cy:Y(p[1]),r:2.5,fill:col},s))}
function elabels(s,ends,x,ymax){ends.sort((a,b)=>a.y-b.y);for(let i=1;i<ends.length;i++)ends[i].y=Math.max(ends[i].y,ends[i-1].y+14);
 const over=ends[ends.length-1].y-ymax;if(over>0)ends.forEach(e=>e.y-=over);
 for(let i=ends.length-2;i>=0;i--)ends[i].y=Math.min(ends[i].y,ends[i+1].y-14);
 ends.forEach(e=>E('text',{x,y:e.y+4,style:`fill:${e.col}`,text:e.t},s))}
function plate8(){
 const W=900,host=$('#p8');
 const norm8=(k,v)=>k==='1a'&&v!==null?v/0.5:v;
 if(P8.t==='olmo'){const O=D.emergence.olmo,l=56,r=W-180,H=420,s=svg(host,W,H),xs=O.pts.map(p=>p.x),X=logx(xs,l,r);
  const band=E('rect',{x:X(5),y:24,width:X(21)-X(5),height:350,fill:C.tint},s);
  E('text',{x:(X(5)+X(21))/2,y:46,'text-anchor':'middle',class:'m',text:'5B–21B'},s);
  const Yi=epanel(s,X,l,r,34,104,1,[0,.5,1]),Y=epanel(s,X,l,r,134,374,1.15,[0,.5,1]);
  E('text',{x:l,y:16,text:`Copying heads appear (score on English text, L${O.slice[0]}–${O.slice[1]})`},s);
  E('text',{x:l,y:128,text:'normalized error (1.0 = guess zero for all tasks; lower is better)'},s);
  E('line',{x1:l,x2:r,y1:Y(1),y2:Y(1),stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  eline(s,X,Yi,O.pts.map(p=>[p.x,p.ind]),C.ink,1.5,'',true);
  const ends=[],ie=O.pts[O.pts.length-1];E('text',{x:r+12,y:Yi(ie.ind)+4,class:'k',text:`induction  ${f(ie.ind)}`},s);
  O.series.forEach(([k,name,sty])=>{const [col,w,da]=ESTY[sty];eline(s,X,Y,O.pts.map(p=>[p.x,norm8(k,p.v[k])]),col,w,da,k==='c1a'||k==='o2q');
   ends.push({y:Y(norm8(k,ie.v[k])),t:`${name}  ${f(ie.v[k])}`,col})});
  elabels(s,ends,r+12,374);
  xs.forEach(v=>E('text',{x:X(v),y:392,'text-anchor':'middle',class:'m',text:tok(v)},s));
  E('text',{x:r,y:414,'text-anchor':'end',text:'OLMo-2-7B pretraining tokens (log; 0 = random init)'},s);
  O.pts.forEach((p,i)=>{const a=i?(X(xs[i-1])+X(p.x))/2:l-10,b=i<xs.length-1?(X(p.x)+X(xs[i+1]))/2:r+4;
   E('rect',{x:a,y:24,width:b-a,height:350,fill:'transparent'},s).onmouseenter=()=>{$('#r8').textContent=`${tok(p.x)} tokens (${p.rev})   induction ${p.ind===null?'not probed':f(p.ind)}   `+O.series.map(([k,n])=>`${n} ${f(p.v[k])}`).join('   ')}});
  s.onmouseleave=()=>{$('#r8').textContent=''};
  $('#r8b').textContent=`MSE, second half, L=64 (guess zero: C1a ${f(D.emergence.zero.c1a)}, L4-B ${f(D.emergence.zero.l4b)})  ·  1A bit error (L=60) plotted ÷0.5 so guess zero = 1.0`;
 }else{const P=D.emergence.pythia,l=56,gw=(W-170-l)/3,H=380,s=svg(host,W,H);let ends=[];
  P.models.forEach((m,j)=>{const a=l+j*gw+(j?24:0),b=l+(j+1)*gw-12,xs=m.pts.map(p=>p.x),X=logx(xs,a,b);
   E('text',{x:a,y:12,class:'k',text:`${m.name}  L${m.lay[0]}–${m.lay[m.lay.length-1]}`},s);
   const Yi=epanel(s,X,a,b,40,96,1,j?[]:[0,1],'copying heads (English)'),Y=epanel(s,X,a,b,126,326,1.15,j?[]:[0,.5,1],'error (1.0 = guess zero)');
   if(j){[0,1].forEach(v=>E('line',{x1:a,x2:b,y1:Yi(v),y2:Yi(v),stroke:C.rule,'stroke-width':.5},s));[0,.5,1].forEach(v=>E('line',{x1:a,x2:b,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s))}
   E('line',{x1:a,x2:b,y1:Y(1),y2:Y(1),stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
   eline(s,X,Yi,m.pts.map(p=>[p.x,p.ind]),C.ink,1.5,'',true);
   P.series.forEach(([k,name,sty])=>{const [col,w,da]=ESTY[sty];eline(s,X,Y,m.pts.map(p=>[p.x,norm8(k,p.v[k])]),col,w,da,k==='c1a');
    m.pts.forEach(p=>{if(p.s43[k]!==undefined)E('circle',{cx:X(p.x),cy:Y(norm8(k,p.s43[k])),r:3,fill:'#F7F5F0',stroke:col,'stroke-width':1},s)});
    if(j===P.models.length-1)ends.push({y:Y(norm8(k,m.pts[m.pts.length-1].v[k])),t:name,col})});
   if(j===P.models.length-1)ends.push({y:Yi(m.pts[m.pts.length-1].ind),t:'induction',col:C.ink});
   xs.forEach(v=>{E('line',{x1:X(v),x2:X(v),y1:326,y2:331,stroke:C.ctrl},s);if([0,256,1000,8000,143000].includes(v))E('text',{x:X(v),y:345,'text-anchor':'middle',class:'m',text:stp(v)},s)});
   m.pts.forEach((p,i)=>{const lo=i?(X(xs[i-1])+X(p.x))/2:a-6,hi=i<xs.length-1?(X(p.x)+X(xs[i+1]))/2:b+6;
    E('rect',{x:lo,y:40,width:hi-lo,height:286,fill:'transparent'},s).onmouseenter=()=>{$('#r8').textContent=`${m.name} step ${p.x}   induction ${f(p.ind)}   `+
     P.series.map(([k,n])=>`${n} ${f(p.v[k])}${p.s43[k]!==undefined?' / '+f(p.s43[k]):''}`).join('   ')}})});
  elabels(s,ends,W-170+12,326);
  E('text',{x:W-170,y:372,'text-anchor':'end',text:'training step (log; 0 = random init)'},s);
  s.onmouseleave=()=>{$('#r8').textContent=''};
  $('#r8b').textContent='filled: seed 42  ·  hollow: seed 43  ·  C1a, L4-B: MSE, second half, L=64  ·  1A bit error (L=60) plotted ÷0.5 so guess zero = 1.0';
 }}
tabs($('#c8'),'',[['olmo','OLMo-2-7B (0B → 3.9T tokens)'],['pythia','Pythia (410M / 1.4B / 6.9B)']],()=>P8.t,v=>{P8.t=v;plate8()});

/* ---------- IX ---------- */
function plate9(){
 const U=D.univ,W=900,l=232,cw=(W-l)/U.cols.length,rh=42,t=40,H=t+U.rows.length*rh+30,s=svg($('#p9'),W,H),mx=1.3;
 U.cols.forEach((c,j)=>{const a=l+j*cw+10,b=a+cw-30,X=v=>a+(b-a)*Math.min(v,mx)/mx;
  E('text',{x:a,y:12,class:'k',text:c.title},s);
  E('line',{x1:X(c.zero),x2:X(c.zero),y1:t-14,y2:H-30,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  E('text',{x:a,y:H-12,class:'m',text:'0'},s);E('text',{x:X(c.zero),y:H-12,'text-anchor':'middle',class:'m k',text:'guess 0'},s);
  U.rows.forEach((r,i)=>{const y=t+i*rh+8,q=r.cells[c.key];E('line',{x1:a,x2:b,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
   if(!q){E('text',{x:a,y:y-8,class:'m',style:'fill:'+C.ctrl,text:'not run'},s);return}
   const lab=E('text',{x:a,y:y-8,class:'m k',text:f(q.v)},s);
   if(q.rs!==null){E('tspan',{style:'fill:'+C.gr,text:'  shuf '+f(q.rs)},lab);
    E('line',{x1:X(q.v),x2:X(q.rs),y1:y,y2:y,stroke:C.ctrl},s);E('circle',{cx:X(q.rs),cy:y,r:3.5,fill:'#F7F5F0',stroke:C.ctrl,'stroke-width':1.25},s)}
   E('circle',{cx:X(q.v),cy:y,r:4,fill:C.blue},s);
   if(q.v>mx||(q.rs||0)>mx)E('path',{d:`M${b+3} ${y-4} L${b+8} ${y} L${b+3} ${y+4}Z`,fill:C.ctrl},s);
   E('rect',{x:a-6,y:y-rh/2,width:cw-8,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r9').textContent=
    `${r.name}  ${c.title}   frozen ${f(q.v)}   shuffled weights ${q.rs===null?'not run':f(q.rs)}   guess zero ${f(c.zero)}   L${r.slice[0]}–${r.slice[1]}   ${q.arm}`}})});
 U.rows.forEach((r,i)=>{const y=t+i*rh+8;E('text',{x:0,y:y-2,class:'k',text:r.name},s);E('text',{x:0,y:y+12,class:'m',text:r.kind},s)});
 s.onmouseleave=()=>{$('#r9').textContent=''};
 $('#r9b').textContent='MSE, second half, L=64  ·  filled: frozen  ·  hollow: shuffled weights  ·  ▸ past 1.3\nNote: ProtGPT2 & GPT-2-large fail on L4-B (1.017); Falcon-Mamba L4-B (0.300) is close to shuffled weights (0.320).';
}
/* ---------- X ---------- */
const P10={v:'lorenz',c:'intact',t:72,raf:0};
const KCOL={frozen:C.blue,cut:C.red,control:C.gr};
let draw10=()=>{};
function plate10(){
 if(P10.v==='scale'){stop10();plate10s();return}
 const Z=D.physics.lorenz,q=Z.circuits.find(c=>c.key===P10.c),col=KCOL[q.kind],W=900,fw=640,fh=400,y0=430,y1=510,s=svg($('#p10'),W,536);
 const X=v=>fw*(v+26)/52,Y=v=>fh-fh*(v-2)/48,T=t=>fw*t/(Z.T-1),R=e=>y1-(y1-y0)*Math.min(e,3)/3;
 const at=(a,t)=>{const i=Math.min(Math.floor(t),Z.T-2),u=t-i;return [0,1].map(k=>a[2*i+k]*(1-u)+a[2*i+2+k]*u)};
 const line=(a,t)=>{let d='';for(let i=0;i<=Math.floor(t);i++)d+=(i?'L':'M')+X(a[2*i]).toFixed(1)+' '+Y(a[2*i+1]).toFixed(1);const p=at(a,t);return d+`L${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`};
 E('rect',{x:0,y:0,width:fw,height:fh,fill:'#FCFBF8',stroke:C.rule},s);
 E('rect',{width:fw,height:fh},E('clipPath',{id:'clip10'},s));E('rect',{y:y0,width:fw,height:y1-y0},E('clipPath',{id:'clip10e'},s));
 const g=E('g',{'clip-path':'url(#clip10)'},s),dot={r:4.5,'stroke-width':1.25};
 E('path',{d:line(Z.true,Z.T-1),fill:'none',stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'3 3'},g);
 const path=E('path',{fill:'none',stroke:col,'stroke-width':2,'stroke-linejoin':'round'},g);
 const dt=E('circle',{...dot,fill:'#FCFBF8',stroke:C.ink},g),dp=E('circle',{...dot,fill:col,stroke:col},g);
 E('text',{x:fw-12,y:fh-12,'text-anchor':'end',class:'m',text:'x–z plane'},s);
 const tx=fw+36,vptFrames=Math.round(q.vpt/(Z.dt*0.9056));
 E('text',{x:tx,y:42,style:'font:400 40px var(--mono);letter-spacing:-.02em;fill:'+col,text:f(q.mean)},s);
 [['mean error over rollout',64],[q.status,98,1],[`tracks truth for ${vptFrames} of ${Z.T} frames`,118],[`wing changes ${q.wings}, true ${Z.wings}`,138]].forEach(([t,y,k])=>E('text',{x:tx,y,class:k?'k':'',text:t},s));
 E('line',{x1:tx,x2:tx+26,y1:178,y2:178,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'3 3'},s);E('text',{x:tx+36,y:182,text:'true Lorenz-63'},s);
 E('line',{x1:tx,x2:tx+26,y1:200,y2:200,stroke:col,'stroke-width':2},s);E('text',{x:tx+36,y:204,text:'model, fed its own output'},s);
 [0,1,3].forEach(v=>{E('line',{x1:0,x2:fw,y1:R(v),y2:R(v),stroke:C.rule,'stroke-width':v?.5:1},s);if(v)E('text',{x:fw+8,y:R(v)+4,class:'m',text:v},s)});
 E('text',{x:tx,y:y1+4,text:'error (1 = attractor spread)'},s);
 const ge=E('g',{'clip-path':'url(#clip10e)'},s),ep=e=>e.map((v,i)=>(i?'L':'M')+T(i).toFixed(1)+' '+(y1-(y1-y0)*Math.min(v,3.2)/3).toFixed(1)).join('');
 Z.circuits.filter(c=>c!==q).forEach(c=>E('path',{d:ep(c.err),fill:'none',stroke:C.ctrl,'stroke-width':.5,opacity:.6},ge));
 E('path',{d:ep(q.err),fill:'none',stroke:col,'stroke-width':1.5},ge);
 const cur=E('line',{y1:y0,y2:y1,stroke:C.ink,'stroke-width':.75},s),kn=E('circle',{r:4,fill:C.ink},s);
 [0,1,2,3,4].forEach(v=>E('text',{x:T(v/Z.dt),y:y1+20,'text-anchor':v?'middle':'start',class:'m',text:v},s));E('text',{x:fw,y:y1+20,'text-anchor':'end',text:'time'},s);
 draw10=()=>{const t=P10.t,i=Math.floor(t),a=at(Z.true,t),b=at(q.xz,t),e=i<Z.T-1?q.err[i]*(1-t+i)+q.err[i+1]*(t-i):q.err[i];
  path.setAttribute('d',line(q.xz,t));dt.setAttribute('cx',X(a[0]));dt.setAttribute('cy',Y(a[1]));dp.setAttribute('cx',X(b[0]));dp.setAttribute('cy',Y(b[1]));
  cur.setAttribute('x1',T(t));cur.setAttribute('x2',T(t));kn.setAttribute('cx',T(t));kn.setAttribute('cy',R(e));
  $('#r10').textContent=`t ${f(t*Z.dt,2)}   error ${f(e)}`+(b[0]<-26||b[0]>26||b[1]<2||b[1]>50?'   out of frame':'')};
 const ov=E('rect',{x:0,y:y0-8,width:fw,height:y1-y0+16,fill:'transparent',class:'scrub'},s);
 const seek=ev=>{const p=s.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;P10.t=Math.max(0,Math.min(Z.T-1,p.matrixTransform(s.getScreenCTM().inverse()).x/fw*(Z.T-1)));draw10()};
 ov.onpointerdown=ev=>{stop10();ov.setPointerCapture(ev.pointerId);seek(ev)};ov.onpointermove=ev=>{if(ov.hasPointerCapture(ev.pointerId))seek(ev)};
 draw10();
 $('#r10b').textContent=`one seed  ·  32 noisy context pairs, then fed its own output  ·  tracks truth while error < ${Z.vptErr}`;
}
function plate10s(){
 const F=D.physics,W=900,l=112,cw=(W-l)/3,rh=42,t=44,nr=F.models.length,ry=t+nr*rh+14,H=ry+4*20+34,s=svg($('#p10'),W,H),lo=Math.log(.004),hi=Math.log(5);
 F.models.forEach((m,i)=>{E('text',{x:0,y:t+i*rh-2,class:'k',text:m.name},s);E('text',{x:0,y:t+i*rh+12,class:'m',text:`L${m.slice[0]}–${m.slice[1]}`},s)});
 F.tasks[0].refs.forEach((q,i)=>E('text',{x:0,y:ry+i*20+4,text:q.name},s));
 F.tasks.forEach((k,j)=>{const a=l+j*cw+10,b=a+cw-30,X=v=>a+(b-a)*(Math.log(v)-lo)/(hi-lo),yb=H-28;
  E('text',{x:a,y:12,class:'k',text:k.title},s);
  E('line',{x1:X(k.zero),x2:X(k.zero),y1:22,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  E('text',{x:X(k.zero),y:12,'text-anchor':'middle',class:'k',text:'guess zero'},s);
  E('line',{x1:a,x2:b,y1:yb,y2:yb,stroke:C.rule},s);[.01,.1,1].forEach(v=>E('text',{x:X(v),y:yb+16,'text-anchor':'middle',class:'m',text:v},s));
  k.refs.forEach((q,i)=>{const y=ry+i*20,col=STY[q.kind][0];E('line',{x1:X(q.v),x2:X(q.v),y1:22,y2:y,stroke:col,'stroke-width':.5,'stroke-dasharray':STY[q.kind][2]},s);
   E('circle',{cx:X(q.v),cy:y,r:3,fill:col},s);const right=X(q.v)<b-50;E('text',{x:X(q.v)+(right?8:-8),y:y+4,'text-anchor':right?'start':'end',class:'m',style:HALO,text:f(q.v)},s)});
  k.rows.forEach((q,i)=>{const y=t+i*rh+8,hol=(v,c)=>E('circle',{cx:X(v),cy:y,r:3.75,fill:'#F7F5F0',stroke:c,'stroke-width':1.25},s);
   E('line',{x1:a,x2:b,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);E('line',{x1:X(q.v),x2:X(q.bus),y1:y,y2:y,stroke:C.blue},s);
   if(q.rs!==null)E('circle',{cx:X(q.rs),cy:y,r:3,fill:C.ctrl},s);hol(q.busrs,C.ctrl);hol(q.bus,C.blue);E('circle',{cx:X(q.v),cy:y,r:4,fill:C.blue},s);
   const n=E('text',{x:a,y:y-9,class:'m k',style:HALO,text:f(q.v)},s);E('tspan',{style:'fill:'+C.blue,text:'  shared '+f(q.bus)},n);E('tspan',{style:'fill:'+C.gr,text:'  shuf '+f(q.busrs)},n);
   E('rect',{x:a-6,y:y-rh/2,width:cw-8,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r10').textContent=
    `${F.models[i].name}  ${k.title}   slice ${f(q.v)}, shuffled weights ${q.rs===null?'not run':f(q.rs)}   shared map ${f(q.bus)}, shuffled ${f(q.busrs)}`}})});
 s.onmouseleave=()=>{$('#r10').textContent=''};$('#r10').textContent='';
 $('#r10b').textContent='MSE, second half, L=64 (4× OOD), log scale  ·  filled: task-specific map  ·  hollow: shared input map\ngrey: shuffled weights  ·  shared map: trained on recall, C1a and L4-B, then fixed; physics fits only a linear readout';
}
const HALO='stroke:#F7F5F0;stroke-width:3px;paint-order:stroke';
function stop10(){cancelAnimationFrame(P10.raf);P10.raf=0;const b=$('#play10');if(b)b.textContent='Play'}
function play10(){if(P10.raf){stop10();return}
 $('#play10').textContent='Pause';const n=D.physics.lorenz.T-1;if(P10.t>=n)P10.t=0;let last=null;
 const step=now=>{if(last!==null)P10.t=Math.min(n,P10.t+(now-last)*.012);last=now;draw10();if(P10.t>=n)stop10();else P10.raf=requestAnimationFrame(step)};
 P10.raf=requestAnimationFrame(step)}
function ctl10(){const h=$('#c10');h.innerHTML='';
 tabs(h,'',[['lorenz','Chaotic Lorenz-63 (Live Rollout)'],['scale','Shared Input Map & Physics Scale (0.5B → 72B)']],()=>P10.v,v=>{P10.v=v;stop10();ctl10();plate10()});
 if(P10.v!=='lorenz')return;
 tabs(h,'',D.physics.lorenz.circuits.map(c=>[c.key,c.label]),()=>P10.c,v=>{P10.c=v;plate10()});
 const b=document.createElement('button');b.id='play10';b.className='on';b.textContent=P10.raf?'Pause':'Play';b.onclick=play10;h.insertBefore(b,h.lastChild)}
ctl10();
/* ---------- XI ---------- */
const P11={t:'c1a',e:0};
const MARK={'bypass 1st half':['o',C.red],'bypass 2nd half':['f',C.red],'episode-shuffled':['f',C.ctrl],'row-shuffled':['o',C.ctrl],'random-init Mamba':['d',C.ink]};
const CTL_LBL={'bypass 1st half':'skip 1st','bypass 2nd half':'skip 2nd','episode-shuffled':'mismatched pairs','row-shuffled':'shuffled weights','random-init Mamba':'random Mamba'};
const PROBE_LBL={query_x:'current input',hebbian:'sum of x·y',gram_vech:'input covariance',bayes_w:'ideal weights',lag1_pair:'prev (x,y)',lag1_x:'prev state',bayes_pred:'ideal pred',query_quad:'quadratic terms'};
const plbl=k=>PROBE_LBL[k]||k;
function mark(s,x,y,[k,col]){k==='d'?E('path',{d:`M${x} ${y-5} L${x+5} ${y} L${x} ${y+5} L${x-5} ${y}Z`,fill:'none',stroke:col,'stroke-width':1.25},s):
 E('circle',{cx:x,cy:y,r:3.25,fill:k==='o'?'#F7F5F0':col,stroke:col,'stroke-width':1.25},s)}
const sgn=v=>(v<0?'−':'+')+f(Math.abs(v));
function plate11(){
 const Q=D.cross,rows=Q.tasks[P11.t].rows,W=900,H=318,s=svg($('#p11'),W,H),t=52,rh=28,x0=536,x1=716,X=v=>x0+(x1-x0)*v/1.25,yb=t+8*rh-8;
 const N={mamba:[170,52,170,34,'middle','state space'],prot:[30,212,0,236,'start','protein'],qwen:[290,176,302,174,'start','text + code'],gpt2:[290,270,302,268,'start','text']};
 [['prot','gpt2',.6],['prot','qwen',.56],['prot','mamba',.5],['mamba','qwen',.5]].forEach(([a,b,u])=>{
  const p=N[a],q=N[b],m=rows.find(r=>r.src===a&&r.dst===b),n=rows.find(r=>r.src===b&&r.dst===a),ok=m&&m.margin>0&&n.margin>0;
  E('line',{x1:p[0],y1:p[1],x2:q[0],y2:q[1],stroke:m?C.blue:C.rule,'stroke-width':m?1.5:1,'stroke-dasharray':m&&!ok?'4 4':''},s);
  if(!m)return;const x=p[0]+(q[0]-p[0])*u,y=p[1]+(q[1]-p[1])*u;
  [[m,-3],[n,11]].forEach(([r,dy])=>E('text',{x,y:y+dy,'text-anchor':'middle',class:'m k',style:HALO,text:(N[r.dst][0]>N[r.src][0]?'→ ':'← ')+f(r.v)},s))});
 for(const k in N){const [x,y,tx,ty,an,w]=N[k];E('rect',{x:x-4.5,y:y-4.5,width:9,height:9,fill:C.ink},s);
  E('text',{x:tx,y:k==='mamba'?ty-14:ty,'text-anchor':an,class:'k',text:Q.world[k]},s);E('text',{x:tx,y:k==='mamba'?ty:ty+14,'text-anchor':an,text:w},s)}
 let lx=368;[['stitched',['f',C.blue]],...Object.entries(MARK)].forEach(([k,m])=>{mark(s,lx+4,8,m);const e=E('text',{x:lx+12,y:12,text:CTL_LBL[k]||k},s);lx+=e.getBBox().width+18});
 E('text',{x:390,y:36,text:'cut'},s);E('text',{x:x0,y:36,text:'MSE, L=64'},s);
 [[786,'stitched'],[832,'skill'],[900,'vs best ctrl']].forEach(([x,k])=>E('text',{x,y:36,'text-anchor':'end',text:k},s));
 E('line',{x1:X(1),x2:X(1),y1:42,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);E('text',{x:X(1),y:36,'text-anchor':'middle',class:'k',text:'guess zero'},s);
 [0,.5,1].forEach(v=>E('text',{x:X(v),y:yb+16,'text-anchor':'middle',class:'m',text:v},s));
 const SH={prot:'ProtGPT2',gpt2:'GPT-2-L',qwen:'Qwen',mamba:'Mamba'};
 rows.forEach((r,i)=>{const y=t+i*rh+6;
  E('text',{x:390,y:y+4,class:'m',text:r.cut.join('|')},s);E('text',{x:418,y:y+4,class:'k',text:`${SH[r.src]} → ${SH[r.dst]}`},s);
  E('line',{x1:x0,x2:x1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  for(const k in MARK)if(r.ctl[k]!==undefined)mark(s,X(r.ctl[k]),y,MARK[k]);
  E('circle',{cx:X(r.v),cy:y,r:4,fill:C.blue},s);
  [[786,f(r.v),C.ink],[832,Math.round(100*r.skill)+'%',C.gr],[900,sgn(r.margin),r.margin>0?C.ink:C.red]].forEach(([x,k,c])=>E('text',{x,y:y+4,'text-anchor':'end',class:'m',style:'fill:'+c,text:k},s));
  E('rect',{x:386,y:y-rh/2,width:W-386,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r11').textContent=
   `${Q.world[r.src]} → ${Q.world[r.dst]}   stitched ${f(r.v)}   intact ${r.intact.map(v=>f(v)).join(' / ')}${r.mid===null?'':`   at cut 4|4 ${f(r.mid)}`}\n`+Object.entries(r.ctl).map(([k,v])=>`${CTL_LBL[k]||k} ${f(v)}`).join('   ')}});
 s.onmouseleave=()=>{$('#r11').textContent=''};
}
const SUB=[['stitch',C.blue],['PCA',C.ctrl],['Haar',C.red],['other dims',C.ink]];
function plate11t(){
 const T=D.cross.tomo,q=T[P11.e],W=900,H=282,s=svg($('#p11t'),W,H),l=34,r=330,xf=378,y0=34,y1=236,X=i=>l+12+(r-l-12)*i/6,Y=v=>y1-(y1-y0)*v/1.6;
 [0,.5,1,1.5].forEach(v=>{E('line',{x1:l,x2:xf+8,y1:Y(v),y2:Y(v),stroke:v===1?C.ink:C.rule,'stroke-width':v===1?.75:.5,'stroke-dasharray':v===1?'4 3':''},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 E('text',{x:l,y:12,text:'MSE, stitch map cut to its top ranks'},s);
 const draw=(o,col,w)=>{E('path',{d:o.mse.map((v,i)=>(i?'L':'M')+X(i)+' '+Y(v)).join(''),fill:'none',stroke:col,'stroke-width':w},s);E('line',{x1:X(6),y1:Y(o.mse[6]),x2:xf,y2:Y(o.full),stroke:col,'stroke-width':w,'stroke-dasharray':'2 3'},s)};
 T.filter(o=>o!==q).forEach(o=>draw(o,C.rule,1));draw(q,C.blue,2);
 q.mse.forEach((v,i)=>E('circle',{cx:X(i),cy:Y(v),r:3,fill:C.blue},s));E('circle',{cx:xf,cy:Y(q.full),r:4,fill:C.blue},s);
 E('text',{x:xf+10,y:Y(q.full)+4,class:'m k',text:f(q.full)},s);
 q.ranks.forEach((v,i)=>E('text',{x:X(i),y:y1+18,'text-anchor':'middle',class:'m',text:v},s));E('text',{x:xf,y:y1+18,'text-anchor':'middle',class:'m',text:'full'},s);
 E('text',{x:l,y:y1+42,class:'m',text:`effective rank ${int(Math.round(q.erank))} of ${int(q.maxrank)}  ·  full-map skill ${Math.round(100*q.skill)}%`},s);
 const a=562,b=684,cx=[730,778,826,900],R=v=>a+(b-a)*Math.max(0,v);
 E('text',{x:450,y:12,text:'R², 32 dims'},s);SUB.forEach(([k,c],j)=>E('text',{x:cx[j],y:12,'text-anchor':'end',style:'fill:'+c,text:k},s));
 q.stats.forEach((k,i)=>{const y=y0+i*38,top=k.v[0]>Math.max(k.v[1],k.v[2])+.05;
  E('text',{x:450,y:y+14,class:'k',style:top?'font-weight:600':'',text:plbl(k.name)},s);E('line',{x1:a,x2:a,y1:y-4,y2:y+26,stroke:C.ctrl,'stroke-width':.5},s);
  k.v.forEach((v,j)=>{E('rect',{x:a,y:y-2+j*7,width:R(v)-a,height:4,fill:SUB[j][1]},s);
   E('text',{x:cx[j],y:y+14,'text-anchor':'end',class:'m',style:`fill:${SUB[j][1]}${top&&!j?';font-weight:600':''}`,text:f(v).replace('-','−').replace('−0.000','0.000')},s)});
  E('rect',{x:446,y:y-6,width:W-446,height:36,fill:'transparent'},s).onmouseenter=()=>{$('#r11t').textContent=
   `${q.label}   ${plbl(k.name)}   stitch ${f(k.v[0])}   PCA ${f(k.v[1])}   Haar ${f(k.v[2])} ± ${f(k.sd)}   other ${int(q.dim-32)} dims ${f(k.v[3])}`}});
 E('rect',{x:0,y:y0,width:440,height:y1-y0,fill:'transparent'},s).onmouseenter=()=>{$('#r11t').textContent=q.ranks.map((v,i)=>`${v}: ${f(q.mse[i])}`).join('   ')+`   full: ${f(q.full)}`};
 s.onmouseleave=()=>{$('#r11t').textContent=''};
}
function plate11r(){
 const Q=D.cross,W=900,x0=190,x1=790,rh=34,t=40,H=t+5*rh+22,s=svg($('#p11r'),W,H),X=v=>x0+(x1-x0)*v/2.5,yb=t+5*rh-8;
 let lx=x0;[['intact source',C.blue,1],['English-fitted map',C.red,1],['random map',C.ctrl,0],['task-fitted stitch',C.ink,1]].forEach(([k,c,fl])=>{
  E('circle',{cx:lx+4,cy:8,r:3,fill:fl?c:'#F7F5F0',stroke:c},s);const e=E('text',{x:lx+13,y:12,text:k},s);lx+=e.getBBox().width+28});
 E('line',{x1:X(1),x2:X(1),y1:32,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);E('text',{x:X(1),y:27,'text-anchor':'middle',class:'k',text:'guess zero'},s);E('line',{x1:x0,x2:x1,y1:yb,y2:yb,stroke:C.rule},s);
 [0,.5,1,1.5,2,2.5].forEach(v=>E('text',{x:X(v),y:yb+16,'text-anchor':'middle',class:'m',text:v},s));E('text',{x:W,y:yb+16,'text-anchor':'end',text:'MSE, L=64'},s);
 const dot=(v,y,c,fl,txt)=>{E('circle',{cx:X(v),cy:y,r:3,fill:fl?c:'#F7F5F0',stroke:c,'stroke-width':1,'fill-opacity':fl?.55:1},s).onmouseenter=()=>{$('#r11r').textContent=txt}};
 const rng=(a,y,c)=>E('text',{x:W,y:y+4,'text-anchor':'end',class:'m',style:'fill:'+c,text:`${f(Math.min(...a))}–${f(Math.max(...a))}`},s);
 Q.rosetta.forEach((p,i)=>{const y=t+i*rh;E('text',{x:0,y:y+4,class:'k',text:p.label},s);
  p.runs.forEach(r=>{const h=`${r.name}   intact ${f(r.intact)}   English-fitted ${r.tele.map(v=>f(v)).join(' / ')}   random map ${r.rand.map(v=>f(v)).join(' / ')}`;
   r.rand.forEach(v=>dot(v,y+8,C.ctrl,0,h));dot(r.intact,y,C.blue,1,h);r.tele.forEach(v=>dot(v,y,C.red,1,h))});
  rng(p.runs.flatMap(r=>r.tele),y,C.red)});
 const y=t+4*rh,all=Object.values(Q.tasks).flatMap(k=>k.rows.map(r=>[r,k.title]));E('text',{x:0,y:y+4,class:'k',text:'Triangle, all edges'},s);
 all.forEach(([r,k])=>dot(r.v,y,C.ink,1,`${Q.world[r.src]} → ${Q.world[r.dst]}   ${k}   task-fitted ${f(r.v)}`));rng(all.map(([r])=>r.v),y,C.ink);
}
tabs($('#c11'),'',Object.entries(D.cross.tasks).map(([k,c])=>[k,c.title]),()=>P11.t,v=>{P11.t=v;plate11()});
tabs($('#c11t'),'',D.cross.tomo.map((c,i)=>[i,c.label]),()=>P11.e,v=>{P11.e=v;plate11t()});
plate11();plate11t();plate11r();
/* ---------- XII ---------- */
const P12={k:'c1a',env:'quad2d',ep:0,t:0,raf:0};
const MARK12={'bypass 1st half':MARK['bypass 1st half'],'bypass 2nd half':MARK['bypass 2nd half'],'episode-shuffled':MARK['episode-shuffled'],'row-shuffled':MARK['row-shuffled']},REV=['d',C.ink];
const SYNTH_LBL={ar_bursty:'next-token, bursty repeats',mlm_bursty:'masked, bursty repeats',ar_hmm:'next-token, HMM',ar_markov1:'next-token, Markov-1',ar_iid:'next-token, i.i.d.',rand_init:'random init'};
function plate12(){
 const Q=D.compiler,W=900,t=78,rh=36,yb=t+Q.rows.length*rh-10,s=svg($('#p12'),W,yb+20),pw=274,X=(j,v)=>[284,616][j]+pw*v/1.05;
 let lx=0;[['synthetic → target',['f',C.blue]],...Object.entries(MARK12),['target → synthetic',REV]].forEach(([k,m])=>{mark(s,lx+4,8,m);
  const e=E('text',{x:lx+13,y:12,text:CTL_LBL[k]||k},s);lx+=e.getBBox().width+24});
 [[198,'Stage 1','prev-token'],[254,'Stage 2','induction']].forEach(([x,a,b])=>{E('text',{x,y:40,'text-anchor':'end',text:a},s);E('text',{x,y:54,'text-anchor':'end',text:b},s)});
 Q.targets.forEach(([tg,name],j)=>{const [syn,tar]=Q.rows[0].cells[P12.k][tg].intact;
  [[tar,40,C.blue,'intact '+name],[syn,54,C.ink,'synthetic alone']].forEach(([v,y,c,l])=>{E('line',{x1:X(j,v),x2:X(j,v),y1:y+4,y2:yb,stroke:c,'stroke-width':.75,'stroke-dasharray':'3 3'},s);
   E('text',{x:v>.8?X(j,1.05):Math.max(X(j,v),X(j,0)+58),y,'text-anchor':v>.8?'end':'middle',class:'m',style:HALO+';fill:'+c,text:l+' '+f(v)},s)});
  [0,.5,1].forEach(v=>E('text',{x:X(j,v),y:yb+16,'text-anchor':'middle',class:'m',text:v},s))});
 E('text',{x:0,y:yb+16,text:'MSE, L=64'},s);
 Q.rows.forEach((r,i)=>{const y=t+i*rh+6,b=i?'':'font-weight:600;',rn=SYNTH_LBL[r.name]||r.name;
  E('text',{x:0,y:y+4,class:'k',style:b,text:rn},s);
  [[198,r.prev],[254,r.ind]].forEach(([x,h])=>E('text',{x,y:y+4,'text-anchor':'end',class:'m'+(i?'':' k'),style:b,text:h?f(h[0]):'–'},s));
  Q.targets.forEach(([tg,name],j)=>{const q=r.cells[P12.k][tg];
   E('line',{x1:X(j,0),x2:X(j,1.05),y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
   for(const k in MARK12)if(q.ctl[k]!==undefined)mark(s,X(j,q.ctl[k]),k.startsWith('bypass')?y-8:y,MARK12[k]);
   mark(s,X(j,q.rev),y+9,REV);E('circle',{cx:X(j,q.v),cy:y,r:4,fill:C.blue},s);
   E('text',{x:X(j,q.v)-9,y:y+4,'text-anchor':'end',class:'m k',style:HALO+';'+b,text:f(q.v)},s);
   E('rect',{x:X(j,0)-4,y:y-rh/2,width:pw+8,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r12').textContent=
    `${rn} → ${name}   cut ${q.cut.join('|')}   stitched ${f(q.v)}   reverse ${f(q.rev)}   intact ${q.intact.map(v=>f(v)).join(' / ')}\n`+
    Object.entries(q.ctl).map(([k,v])=>`${CTL_LBL[k]||k} ${f(v)}`).join('   ')+`   alone ${f(r.alone[P12.k])}`}})});
 s.onmouseleave=()=>{$('#r12').textContent=''};
}
const DRAWN=[['Fixed controller',C.ctrl],['Adaptive LS 0.85',C.ink],['Frozen Qwen2.5-7B',C.blue],['Frozen ProtGPT2',C.forest]];
const PW=213,PG=16,EW=860,ECAP=.5,ENV={quad2d:['Quadrotor (CL-Quad2D)',3],arm2link:['2-Link Arm (CL-Arm2Link)',2]};
let draw12=()=>{};
const sg2=v=>(v<0?'−':'+')+f(Math.abs(v),2);
function plate12f(){
 const F=D.closed.envs[P12.env],ep=F.eps[P12.ep],quad=P12.env==='quad2d',n=ENV[P12.env][1],p=ep.post,last=F.T-1;
 const at=(a,m,t)=>{const i=Math.min(Math.floor(t),last-1),u=t-i;return Array.from({length:m},(_,k)=>a[m*i+k]*(1-u)+a[m*(i+1)+k]*u)};
 const joints=q=>{const e=[p.l1*Math.cos(q[0]),p.l1*Math.sin(q[0])];return [[0,0],e,[e[0]+p.l2*Math.cos(q[0]+q[1]),e[1]+p.l2*Math.sin(q[0]+q[1])]]};
 const pos=q=>quad?q:joints(q)[2],path=(a,m)=>Array.from({length:F.T},(_,i)=>pos(a.slice(m*i,m*i+m)));
 const ref=path(ep.ref,2),trails=ep.ctl.map(c=>path(c.s,n)),pad=quad?p.L+.1:.15;
 const pts=[ref,...trails,quad?[]:[[0,0]],...(quad?[]:ep.ctl.map(c=>Array.from({length:F.T},(_,i)=>joints(c.s.slice(2*i,2*i+2))[1])))].flat();
 const lim=k=>[Math.min(...pts.map(q=>q[k]))-pad,Math.max(...pts.map(q=>q[k]))+pad],[xa,xb]=lim(0),[ya,yb]=lim(1),z=PW/Math.max(xb-xa,yb-ya);
 const X=v=>PW/2+(v-(xa+xb)/2)*z,Y=v=>PW/2-(v-(ya+yb)/2)*z;
 const h=svg($('#p12h'),900,34),errs=DRAWN.map(([name,c],i)=>{const x=i*(PW+PG);E('circle',{cx:x+4,cy:8,r:4,fill:c},h);E('text',{x:x+15,y:12,class:'k',text:name},h);
  return E('text',{x:x+15,y:27,class:'m'},h)});
 const cv=$('#p12c'),g=cv.getContext('2d'),k=cv.clientWidth/900*devicePixelRatio;cv.width=Math.round(900*k);cv.height=Math.round(PW*k);
 const line=(a,col,w,dash=[])=>{g.beginPath();a.forEach((q,i)=>g[i?'lineTo':'moveTo'](X(q[0]),Y(q[1])));g.strokeStyle=col;g.lineWidth=w;g.setLineDash(dash);g.stroke();g.setLineDash([])};
 const disc=(x,y,r,fill,stroke)=>{g.beginPath();g.arc(x,y,r,0,7);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.lineWidth=1.25;g.stroke()}};
 const e0=26,e1=116,T=t=>EW*t/last,R=v=>e1-(e1-e0)*Math.min(v,ECAP)/ECAP,s=svg($('#p12e'),900,140);
 [0,D.closed.settle,ECAP].forEach((v,i)=>{E('line',{x1:0,x2:EW,y1:R(v),y2:R(v),stroke:i===1?C.forest:C.rule,'stroke-width':i?.75:1,'stroke-dasharray':i===1?'1 3':''},s);E('text',{x:EW+8,y:R(v)+4,class:'m',text:v},s)});
 E('text',{x:0,y:12,text:'tracking error, m'},s);E('text',{x:112,y:12,style:'fill:'+C.forest,text:'dotted: settle threshold'},s);
 E('rect',{y:e0,width:EW,height:e1-e0},E('clipPath',{id:'clip12'},s));const ge=E('g',{'clip-path':'url(#clip12)'},s),px=(e1-e0)/ECAP;
 ep.ctl.forEach((c,i)=>E('path',{d:c.e.map((v,j)=>(j?'L':'M')+T(j).toFixed(1)+' '+(e1-px*v).toFixed(1)).join(''),fill:'none',stroke:DRAWN[i][1],'stroke-width':1.5},ge));
 E('line',{x1:T(ep.shock),x2:T(ep.shock),y1:4,y2:e1,stroke:C.red},s);
 E('text',{x:T(ep.shock)+7,y:12,class:'m',style:'fill:'+C.red,text:`shock ${f(ep.shock*F.dt,2)} s  ·  `+(quad?`left rotor −${Math.round(100*(1-p.eta1))}%  ·  mass ${f(ep.pre.m,2)} → ${f(p.m,2)} kg  ·  gust ${sg2(p.F_w)} N`:
  `payload +${f(p.m_p,2)} kg  ·  friction ×${f(p.b1/ep.pre.b1,1)}, ×${f(p.b2/ep.pre.b2,1)}`)},s);
 for(let v=0;v<=last*F.dt;v++)E('text',{x:T(v/F.dt),y:e1+18,'text-anchor':v?'middle':'start',class:'m',text:v},s);E('text',{x:EW,y:e1+18,'text-anchor':'end',text:'s'},s);
 const cur=E('line',{y1:e0,y2:e1,stroke:C.ink,'stroke-width':.75},s),kn=E('circle',{cy:e1,r:4.5,fill:C.ink},s);
 draw12=()=>{const t=P12.t,hit=t>=ep.shock;g.setTransform(k,0,0,k,0,0);g.clearRect(0,0,900,PW);g.lineJoin='round';g.lineCap='butt';
  ep.ctl.forEach((c,i)=>{const col=DRAWN[i][1],q=at(c.s,n,t),a=pos(q),b=pos(at(ep.ref,2,t));
   g.save();g.translate(i*(PW+PG),0);g.beginPath();g.rect(0,0,PW,PW);g.fillStyle='#FCFBF8';g.fill();g.clip();
   line(ref,C.ink,.75,[3,3]);line([...trails[i].slice(0,Math.floor(t)+1),a],col,1.75);
   if(hit){const o=trails[i][ep.shock];disc(X(o[0]),Y(o[1]),3.5,'#FCFBF8',C.red)}
   if(quad){const u=Math.cos(q[2]),w=-Math.sin(q[2]),L=p.L,rot=(d,c2)=>{const x=X(a[0]+d*L*u),y=Y(a[1]+d*L*w),nx=-w*z*.07,ny=-u*z*.07;
     g.strokeStyle=c2;g.lineWidth=2;g.beginPath();g.moveTo(x,y);g.lineTo(x+nx,y+ny);g.moveTo(x+nx-u*7,y+ny+w*7);g.lineTo(x+nx+u*7,y+ny-w*7);g.stroke()};
    line([[a[0]-L*u,a[1]-L*w],[a[0]+L*u,a[1]+L*w]],C.ink,2.5);rot(-1,hit?C.red:C.ink);rot(1,C.ink);disc(X(a[0]),Y(a[1]),3.5,col);
    if(hit){const d=p.F_w*8,y=14,m=PW/2,r=Math.sign(d);g.strokeStyle=C.red;g.lineWidth=1.25;g.beginPath();g.moveTo(m-d/2,y);g.lineTo(m+d/2,y);g.moveTo(m+d/2-4*r,y-3);g.lineTo(m+d/2,y);g.lineTo(m+d/2-4*r,y+3);g.stroke()}
   }else{const J=joints(q);line(J,C.ink,2.5);g.fillStyle=C.ink;g.fillRect(X(0)-4,Y(0)-4,8,8);disc(X(J[1][0]),Y(J[1][1]),3,'#FCFBF8',C.ink);disc(X(a[0]),Y(a[1]),hit?6:3.5,hit?C.red:col)}
   disc(X(b[0]),Y(b[1]),4.5,null,C.ink);
   g.restore();g.strokeStyle=C.rule;g.lineWidth=1;g.strokeRect(i*(PW+PG)+.5,.5,PW-1,PW-1);
   const j=Math.min(Math.floor(t),last-1);errs[i].textContent=`error ${f(c.e[j]*(1-t+j)+c.e[j+1]*(t-j))} m`});
  cur.setAttribute('x1',T(t));cur.setAttribute('x2',T(t));kn.setAttribute('cx',T(t))};
 const ov=E('rect',{x:0,y:e0-8,width:EW,height:e1-e0+20,fill:'transparent',class:'scrub'},s);
 const seek=ev=>{const q=s.createSVGPoint();q.x=ev.clientX;q.y=ev.clientY;P12.t=Math.max(0,Math.min(last,q.matrixTransform(s.getScreenCTM().inverse()).x/EW*last));draw12()};
 ov.onpointerdown=ev=>{stop12();ov.setPointerCapture(ev.pointerId);seek(ev)};ov.onpointermove=ev=>{if(ov.hasPointerCapture(ev.pointerId))seek(ev)};
 draw12();
}
function plate12t(){
 const R=D.closed.table,W=900,t=66,rh=21,s=svg($('#p12t'),W,t+R.length*rh),cols={quad2d:[330,398,466,540],arm2link:[690,758,826,900]};
 E('text',{x:0,y:32,text:'64 episodes'},s);
 for(const e in cols){const on=e===P12.env,a=cols[e];E('text',{x:a[0]-46,y:12,class:on?'k':'',text:ENV[e][0]},s);
  E('line',{x1:a[0]-46,x2:a[3],y1:18,y2:18,stroke:on?C.ink:C.rule},s);
  ['RMSE, m','peak, m','settle','crash'].forEach((h,j)=>E('text',{x:a[j],y:32,'text-anchor':'end',text:h},s));E('text',{x:a[2],y:44,'text-anchor':'end',text:'steps'},s);
  const best=[0,1,2].map(j=>Math.min(...R.filter(r=>r.kind!=='oracle').map(r=>r.v[e][j])));
  R.forEach((r,i)=>r.v[e].forEach((v,j)=>E('text',{x:a[j],y:t+i*rh,'text-anchor':'end',class:'m',
   style:(on?'fill:'+C.ink:'')+(v===best[j]?';font-weight:600':''),text:j===3?pct(v):f(v,j===2?1:3)},s)))}
 R.forEach((r,i)=>{const y=t+i*rh,sub=r.kind==='ctl';E('text',{x:sub?14:0,y,class:sub?'':'k',style:r.kind==='qwen'?'fill:'+C.blue:r.kind==='prot'?'fill:'+C.forest:'',text:r.name},s);
  if(i&&!sub&&r.kind!=='base')E('line',{x1:0,x2:W,y1:y-14.5,y2:y-14.5,stroke:C.rule,'stroke-width':.5},s)});
}
function stop12(){cancelAnimationFrame(P12.raf);P12.raf=0;$('#play12').textContent='Play'}
function play12(){if(P12.raf){stop12();return}
 $('#play12').textContent='Pause';const F=D.closed.envs[P12.env],n=F.T-1;if(P12.t>=n)P12.t=0;let last=null;
 const step=now=>{if(last!==null)P12.t=Math.min(n,P12.t+(now-last)/1000/F.dt);last=now;draw12();if(P12.t>=n)stop12();else P12.raf=requestAnimationFrame(step)};
 P12.raf=requestAnimationFrame(step)}
function pick12(env,ep){Object.assign(P12,{env,ep,t:D.closed.envs[env].eps[ep].shock+16});plate12f();plate12t()}
tabs($('#c12'),'',Object.entries(D.compiler.tasks),()=>P12.k,v=>{P12.k=v;plate12()});
{const h=$('#c12f');tabs(h,'',Object.entries(ENV).map(([k,v])=>[k,v[0]]),()=>P12.env,v=>pick12(v,P12.ep));
 tabs(h,'demo',[[0,'Episode 1'],[1,'Episode 2']],()=>P12.ep,v=>pick12(P12.env,v));
 const b=document.createElement('button');b.id='play12';b.className='on';b.textContent='Play';b.onclick=play12;h.appendChild(b)}
plate12();pick12('quad2d',0);addEventListener('resize',plate12f);
/* ---------- XIII ---------- */
const P13={tk:'p2',dir:'qwen7b_to_moe',cm:'ar_uniform_span_copy',stk:'c2'};
function plate13a(){
 const Q=D.crystal13,rows=Q.carve[P13.tk],T=Q.tomo[P13.tk][P13.dir],W=900,H=306,s=svg($('#p13a'),W,H);
 const mx=P13.tk==='c1a'?1.0:0.45,x0=152,x1=404,X=v=>x0+(x1-x0)*Math.min(v,mx)/mx,t0=40,rh=26;
 E('text',{x:0,y:14,class:'k',text:`Qwen3-30B-A3B L${Q.slice[0]}–${Q.slice[1]} (${(100*Q.moe_frac).toFixed(1)}% routed MoE)`},s);
 E('text',{x:x0,y:30,text:`MSE, L=64`},s);
 const intactV=rows[0].v;
 E('line',{x1:X(intactV),x2:X(intactV),y1:t0-6,y2:t0+rows.length*rh-8,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'2 3'},s);
 [0,mx/2,mx].forEach(v=>E('text',{x:X(v),y:t0+rows.length*rh+10,'text-anchor':'middle',class:'m',text:f(v,2)},s));
 rows.forEach((r,i)=>{const y=t0+i*rh+6,isA=r.kind==='attn',isR=r.kind==='rs',col=isA?C.blue:isR?C.ctrl:r.kind==='core'?C.forest:r.kind==='intact'?C.ink:C.ctrl;
  E('text',{x:0,y:y+4,class:isA||r.kind==='intact'?'k':'',style:isA?'fill:'+C.blue+';font-weight:600':'',text:r.label},s);
  E('line',{x1:x0,x2:x1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('line',{x1:x0,x2:X(r.v),y1:y,y2:y,stroke:col,'stroke-width':isA?3:1.5},s);
  E('circle',{cx:X(r.v),cy:y,r:isA?4.5:3.25,fill:col},s);
  E('text',{x:X(r.v)+(r.v>mx*.78?-8:8),y:y+4,'text-anchor':r.v>mx*.78?'end':'start',class:'m',style:HALO+';fill:'+col+(isA?';font-weight:600':''),text:f(r.v,4)},s);
  E('rect',{x:0,y:y-rh/2,width:430,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r13a').textContent=
   `${r.label}  ${P13.tk.toUpperCase()}   L16 ${f(r.l16,4)}   L32 ${f(r.l32,4)}   L64 ${f(r.v,4)}   vs intact ${(r.v-intactV>=0?'+':'−')+f(Math.abs(r.v-intactV),4)}`}});
 // Right: SVD erank compression + Sufficient-Statistic Unmasking
 const rx0=460,rx1=836,eMax=T.conds.intact.full_rank,EX=v=>rx0+104+(rx1-rx0-104)*v/eMax;
 E('text',{x:rx0,y:14,class:'k',text:`SVD erank compression (${(100*T.erank_delta).toFixed(1)}%)`},s);
 [['intact','Intact',C.ink],['core_chol','Core-Chol 3%',C.forest],['attn_only','Attn-Only 0%',C.blue]].forEach(([k,lab,col],i)=>{
  const y=36+i*20,er=T.conds[k].erank;
  E('text',{x:rx0,y:y+4,class:k==='attn_only'?'k':'',style:k==='attn_only'?'fill:'+C.blue:'',text:lab},s);
  E('rect',{x:rx0+104,y:y-4,width:EX(er)-(rx0+104),height:8,fill:col,opacity:k==='intact'?.45:1},s);
  E('text',{x:EX(er)+7,y:y+4,class:'m',style:'fill:'+col,text:`${er.toFixed(0)}`},s);
 });
 const sy0=118,sr=28,sx0=rx0+104,sx1=816,SX=v=>sx0+(sx1-sx0)*Math.max(0,Math.min(1,v));
 E('text',{x:rx0,y:sy0-8,class:'k',text:'Sufficient-statistic unmasking (top-32 R²)'},s);
 E('text',{x:852,y:sy0-8,'text-anchor':'end',style:'fill:'+C.ctrl,text:'Intact'},s);
 E('text',{x:900,y:sy0-8,'text-anchor':'end',style:'fill:'+C.blue,text:'Attn'},s);
 T.stat_keys.forEach((sk,i)=>{const y=sy0+14+i*sr,v0=T.conds.intact.stats[sk],v1=T.conds.attn_only.stats[sk],jump=v1-v0>.15;
  E('text',{x:rx0,y:y+4,class:jump?'k':'',style:jump?'font-weight:600':'',text:plbl(sk)},s);
  E('line',{x1:sx0,x2:sx1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('rect',{x:sx0,y:y-5,width:Math.max(0,SX(v0)-sx0),height:4,fill:C.ctrl},s);
  E('rect',{x:sx0,y:y+1,width:Math.max(0,SX(v1)-sx0),height:4,fill:jump?C.blue:C.ink},s);
  E('text',{x:852,y:y+4,'text-anchor':'end',class:'m',style:'fill:'+C.gr,text:f(v0,3).replace('-','−')},s);
  E('text',{x:900,y:y+4,'text-anchor':'end',class:'m',style:'fill:'+(jump?C.blue:C.ink)+(jump?';font-weight:600':''),text:f(v1,3).replace('-','−')},s);
  E('rect',{x:rx0,y:y-12,width:W-rx0,height:sr,fill:'transparent'},s).onmouseenter=()=>{$('#r13a').textContent=
   `${P13.dir.replace('_to_',' → ')}  ${plbl(sk)}   Intact ${f(v0,3)}   Core-Chol ${f(T.conds.core_chol.stats[sk],3)}   Attn-Only ${f(v1,3)}`}});
 s.onmouseleave=()=>{$('#r13a').textContent=''};
}
function plate13b(){
 const Q=D.crystal13,pts=Q.curves[P13.cm],W=900,H=276,s=svg($('#p13b'),W,H);
 // Left: Olsson phase snap curve
 const lx0=38,lx1=320,ly0=42,ly1=224,sMin=pts[0].step,sMax=pts[pts.length-1].step;
 const LX=st=>lx0+(lx1-lx0)*(st-sMin)/(sMax-sMin),LY=v=>ly1-(ly1-ly0)*v;
 E('text',{x:0,y:14,class:'k',text:`25.3M Pure-Integer Compiler · ${P13.cm}`},s);
 E('text',{x:lx0,y:30,style:'fill:'+C.gr,text:'dashed: prev-token  ·  solid: induction'},s);
 [0,.5,1].forEach(v=>{E('line',{x1:lx0,x2:lx1,y1:LY(v),y2:LY(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:lx0-6,y:LY(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 const lp=(k,col,w,da)=>{E('path',{d:pts.map((p,i)=>(i?'L':'M')+LX(p.step).toFixed(1)+' '+LY(p[k]).toFixed(1)).join(''),fill:'none',stroke:col,'stroke-width':w,'stroke-dasharray':da},s);
  pts.forEach(p=>E('circle',{cx:LX(p.step),cy:LY(p[k]),r:k==='ind'?3.5:2.5,fill:col},s))};
 lp('prev',C.ink,1.25,'3 3');lp('ind',C.blue,2,'');
 const lastP=pts[pts.length-1];
 E('text',{x:LX(lastP.step),y:LY(lastP.ind)-9,'text-anchor':'end',class:'m',style:HALO+';fill:'+C.blue+';font-weight:600',text:`ind ${f(lastP.ind,3)}`},s);
 [300,900,1200,1832].forEach((st,i)=>E('text',{x:LX(st),y:ly1+20,'text-anchor':i?'middle':'start',class:'m',text:st},s));
 E('text',{x:lx1,y:ly1+36,'text-anchor':'end',text:'pretraining step (60M tokens)'},s);
 pts.forEach((p,i)=>{const a=i?(LX(pts[i-1].step)+LX(p.step))/2:lx0-8,b=i<pts.length-1?(LX(p.step)+LX(pts[i+1].step))/2:lx1+8;
  E('rect',{x:a,y:ly0,width:b-a,height:ly1-ly0,fill:'transparent'},s).onmouseenter=()=>{$('#r13b').textContent=
   `${P13.cm}  step ${p.step} (${(p.tok/1e6).toFixed(1)}M tok)   prev ${f(p.prev,3)}   ind ${f(p.ind,3)}   loss ${f(p.loss,2)}   OV Δloss +${f(p.ov,2)}`}});
 // Right: Stage-2 bidirectional zero-shot stitch into Qwen2.5-7B and ProtGPT2
 const rx0=370,t0=56,rh=30,pw=174,SX=(j,v)=>[512,718][j]+pw*Math.min(v,1.15)/1.15;
 E('text',{x:rx0,y:14,class:'k',text:`Bidirectional Stitch (${P13.stk.toUpperCase()}, L=64)`},s);
 [['● synth → target',C.blue,590],['◇ target → synth',C.ink,726]].forEach(([t,c,x])=>E('text',{x,y:14,style:'fill:'+c,text:t},s));
 Q.targets.forEach(([tg,name],j)=>{const y=36,tar=Q.stitch[0].cells[P13.stk][tg].intact[1];
  E('text',{x:SX(j,0),y,class:'k',text:name},s);
  E('line',{x1:SX(j,tar),x2:SX(j,tar),y1:t0-6,y2:t0+Q.stitch.length*rh-8,stroke:C.blue,'stroke-width':.75,'stroke-dasharray':'2 3'},s);
  [0,.5,1].forEach(v=>E('text',{x:SX(j,v),y:t0+Q.stitch.length*rh+10,'text-anchor':'middle',class:'m',text:v},s))});
 Q.stitch.forEach((r,i)=>{const y=t0+i*rh+8,hi=r.name==='ar_assoc_recall';
  E('text',{x:rx0,y:y+4,class:'m'+(hi?' k':''),style:hi?'font-weight:600':'',text:r.name.replace('ar_uniform_span_copy','ar_span_copy').replace('_compiler','').replace('ar_hybrid_row_shuffle','shuffled_wts')},s);
  Q.targets.forEach(([tg,name],j)=>{const q=r.cells[P13.stk][tg];
   E('line',{x1:SX(j,0),x2:SX(j,1.15),y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
   E('line',{x1:SX(j,q.ab),x2:SX(j,q.ba),y1:y,y2:y,stroke:hi?C.blue:C.ctrl,'stroke-width':hi?1.5:.75},s);
   mark(s,SX(j,q.ba),y,['d',hi?C.ink:C.ctrl]);
   E('circle',{cx:SX(j,q.ab),cy:y,r:hi?4.5:3.25,fill:hi?C.blue:C.gr},s);
   if(hi){const right=Math.max(q.ab,q.ba)<.68;
    E('text',{x:right?SX(j,Math.max(q.ab,q.ba))+8:SX(j,Math.min(q.ab,q.ba))-8,y:y+4,'text-anchor':right?'start':'end',class:'m k',style:HALO+';font-weight:600',text:`${f(q.ab,3)} / ${f(q.ba,3)}`},s)}
   E('rect',{x:SX(j,0)-4,y:y-rh/2,width:pw+8,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r13b').textContent=
    `${r.name} ↔ ${name} (${P13.stk.toUpperCase()})   cut ${q.cut.join('|')}   synth→tar ${f(q.ab,3)}   tar→synth ${f(q.ba,3)}   intact ${q.intact.map(v=>f(v,3)).join(' / ')}`}})});
 s.onmouseleave=()=>{$('#r13b').textContent=''};
}
{const h=$('#c13a');tabs(h,'task',[['c1a','Linear Regression (C1a)'],['p2','Lorenz-63 (P2)']],()=>P13.tk,v=>{P13.tk=v;plate13a()});
 tabs(h,'tomography',[['moe_to_qwen7b','Qwen3 → Qwen-7B'],['qwen7b_to_moe','Qwen-7B → Qwen3']],()=>P13.dir,v=>{P13.dir=v;plate13a()})}
{const h=$('#c13b');tabs(h,'phase snap',[['ar_uniform_span_copy','ar_uniform_span_copy'],['ar_assoc_recall','ar_assoc_recall']],()=>P13.cm,v=>{P13.cm=v;plate13b()});
 tabs(h,'stitch task',[['c2','Dynamics (C2)'],['c1a','Regression (C1a)']],()=>P13.stk,v=>{P13.stk=v;plate13b()})}

/* ---------- XIV ---------- */
function plate14a(){
 const Q=D.pure14,W=900,H=258,s=svg($('#p14a'),W,H);
 // Left: Symmetric WikiText-2 PPL explosion (log scale)
 const px0=0,px1=200,pTop=44,pRh=58,LP=v=>px0+(px1-px0)*Math.log10(Math.max(1,v))/4;
 E('text',{x:0,y:14,class:'k',text:'WikiText-2 PPL Explosion (0% MLP)'},s);
 [1,10,100,1000,10000].forEach((v,i)=>{E('line',{x1:LP(v),x2:LP(v),y1:pTop-8,y2:pTop+3*pRh-16,stroke:C.rule,'stroke-width':.5},s);
  E('text',{x:LP(v),y:pTop+3*pRh-2,'text-anchor':i===0?'start':i===4?'end':'middle',class:'m',text:v===1?'1×':v===1000?'1k×':v===10000?'10k×':v+'×'},s)});
 Q.ppl.forEach((p,i)=>{const y=pTop+i*pRh+10;
  E('text',{x:0,y:y-6,class:'k',text:`${p.label}  (−${p.removed_b.toFixed(2)}B MLP)`},s);
  E('rect',{x:px0,y:y+2,width:LP(p.ratio)-px0,height:10,fill:C.red},s);
  E('text',{x:LP(p.ratio)+6,y:y+11,'text-anchor':'start',class:'m',
   style:HALO+';fill:'+C.red+';font-weight:600',text:p.ratio>100?`${int(Math.round(p.ratio))}×`:`${p.ratio.toFixed(p.ratio>10?1:2)}×`},s);
  E('text',{x:0,y:y+26,class:'m',text:`PPL ${p.intact.toFixed(1)} → ${p.ablated>1000?int(Math.round(p.ablated)):p.ablated.toFixed(1)}`},s);
  E('rect',{x:0,y:y-18,width:240,height:pRh,fill:'transparent'},s).onmouseenter=()=>{$('#r14a').textContent=
   `${p.label}   intact PPL ${p.intact.toFixed(2)}   0% MLP PPL ${p.ablated.toFixed(1)}   explosion ${p.ratio.toFixed(1)}×   removed ${p.removed_b.toFixed(2)}B MLP params`}});
 // Middle: Preserved continuous transfer
 const tx0=364,tx1=566,tTop=44,tRh=31,TX=v=>tx0+(tx1-tx0)*Math.min(v,1.25)/1.25;
 E('text',{x:274,y:14,class:'k',text:'Continuous Transfer (L=64)'},s);
 E('text',{x:274,y:28,text:'○ Intact · ● Attn · ◇ Shuf · '},s);
 const lg=E('text',{x:428,y:28,style:'fill:'+C.red,text:'● No refit'},s);
 [0,.5,1].forEach(v=>{E('line',{x1:TX(v),x2:TX(v),y1:tTop-6,y2:tTop+Q.transfer.length*tRh-8,stroke:v===1?C.ink:C.rule,'stroke-width':v===1?.75:.5,'stroke-dasharray':v===1?'4 3':''},s);
  E('text',{x:TX(v),y:tTop+Q.transfer.length*tRh+8,'text-anchor':'middle',class:'m',text:v},s)});
 Q.transfer.forEach((r,i)=>{const y=tTop+i*tRh+8;
  E('text',{x:274,y:y+4,class:'k',text:r.label},s);
  E('line',{x1:tx0,x2:tx1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('line',{x1:TX(r.intact),x2:TX(r.attn),y1:y,y2:y,stroke:C.blue,'stroke-width':1.5},s);
  mark(s,TX(r.rs),y,['d',C.ctrl]);
  if(r.zs!==null){E('circle',{cx:TX(r.zs),cy:y,r:3.5,fill:C.red},s);
   if(r.zs>1.25)E('path',{d:`M${tx1+3} ${y-3} L${tx1+8} ${y} L${tx1+3} ${y+3}Z`,fill:C.red},s)}
  E('circle',{cx:TX(r.intact),cy:y,r:3.25,fill:'#F7F5F0',stroke:C.ink,'stroke-width':1.25},s);
  E('circle',{cx:TX(r.attn),cy:y,r:4,fill:C.blue},s);
  if(r.rs>1.25&&!(r.zs!==null&&r.zs>1.25))E('path',{d:`M${tx1+3} ${y-3} L${tx1+8} ${y} L${tx1+3} ${y+3}Z`,fill:C.ctrl},s);
  E('rect',{x:274,y:y-tRh/2,width:305,height:tRh,fill:'transparent'},s).onmouseenter=()=>{$('#r14a').textContent=
   `${r.label}   Intact ${f(r.intact,3)}   Attn-Only ${f(r.attn,3)}   Shuffled weights ${f(r.rs,3)}`+(r.zs!==null?`   No refit (zero-shot) ${f(r.zs,3)}`:'')}});
 // Right: Zero-MLP <-> Zero-MLP Stitch
 const sx0=610,sx1=890,sTop=48,sRh=46,SX=v=>sx0+(sx1-sx0)*Math.min(v,1.2)/1.2;
 E('text',{x:sx0,y:14,class:'k',text:'Zero-MLP ↔ Zero-MLP Stitch (L=64)'},s);
 E('text',{x:sx0,y:28,text:'● a→b · ◇ b→a · red: skip · grey: mismatched'},s);
 [0,.5,1].forEach(v=>{E('line',{x1:SX(v),x2:SX(v),y1:sTop-6,y2:sTop+Q.stitch.length*sRh-10,stroke:v===1?C.ink:C.rule,'stroke-width':v===1?.75:.5,'stroke-dasharray':v===1?'4 3':''},s);
  E('text',{x:SX(v),y:sTop+Q.stitch.length*sRh+6,'text-anchor':'middle',class:'m',text:v},s)});
 Q.stitch.forEach((r,i)=>{const y=sTop+i*sRh+14,hi=i===0;
  E('text',{x:sx0,y:y-10,class:hi?'k':'',style:hi?'font-weight:600;fill:'+C.blue:'',text:r.label},s);
  E('line',{x1:sx0,x2:sx1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  mark(s,SX(r.ctl_ab['bypass 1st half']),y,['o',C.red]);mark(s,SX(r.ctl_ab['bypass 2nd half']),y,['f',C.red]);
  mark(s,SX(r.ctl_ab['episode-shuffled']),y,['f',C.ctrl]);
  mark(s,SX(r.ba),y,['d',C.ink]);E('circle',{cx:SX(r.ab),cy:y,r:hi?4.5:3.5,fill:C.blue},s);
  E('text',{x:sx1,y:y-10,'text-anchor':'end',class:'m'+(hi?' k':''),text:`${f(r.ab,3)} / ${f(r.ba,3)}`},s);
  E('rect',{x:sx0,y:y-22,width:sx1-sx0,height:sRh,fill:'transparent'},s).onmouseenter=()=>{$('#r14a').textContent=
   `${r.label}   a→b ${f(r.ab,3)}   b→a ${f(r.ba,3)}   intact ${r.intact.map(v=>f(v,3)).join(' / ')}   skip 1st ${f(r.ctl_ab['bypass 1st half'],3)}   skip 2nd ${f(r.ctl_ab['bypass 2nd half'],3)}`}});
 s.onmouseleave=()=>{$('#r14a').textContent=''};
}
function plate14b(){
 const R=D.pure14.robo,W=900,t0=40,rh=26,H=t0+R.length*rh+12,s=svg($('#p14b'),W,H);
 const bx0=210,bx1=430,BX=v=>bx0+(bx1-bx0)*Math.min(v,1.7)/1.7;
 const cols=[500,582,664,740,816,900];
 E('text',{x:0,y:14,class:'k',text:'CL-Arm2Link Closed-Loop Robotics (64 episodes · 0% MLP Skeleton)'},s);
 [['post-shock RMSE',bx0,'start'],['Size',cols[0],'end'],['Speed',cols[1],'end'],['RMSE, m',cols[2],'end'],['Peak, m',cols[3],'end'],['Settle',cols[4],'end'],['Crash',cols[5],'end']].forEach(([h,x,an])=>E('text',{x,y:28,'text-anchor':an,text:h},s));
 E('line',{x1:0,x2:W,y1:34,y2:34,stroke:C.rule},s);
 R.forEach((r,i)=>{const y=t0+i*rh+10,hi=r.kind==='attn',col=hi?C.blue:r.kind==='oracle'?C.forest:C.ctrl;
  E('text',{x:0,y:y+4,class:hi||r.kind==='oracle'?'k':'',style:hi?'fill:'+C.blue+';font-weight:600':'',text:r.label},s);
  E('line',{x1:bx0,x2:bx1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('line',{x1:bx0,x2:BX(r.rmse),y1:y,y2:y,stroke:col,'stroke-width':hi?3:1.5},s);
  E('circle',{cx:BX(r.rmse),cy:y,r:hi?4.5:3.25,fill:col},s);
  const vals=[r.mb===null?'—':`${r.mb.toFixed(1)} MB`,r.hz===null?'—':`${r.hz.toFixed(1)} Hz`,f(r.rmse,4),f(r.peak,3),f(r.settle,1),pct(r.crash)];
  vals.forEach((v,j)=>E('text',{x:cols[j],y:y+4,'text-anchor':'end',class:'m',style:(hi?'fill:'+C.blue+';font-weight:600':'fill:'+C.ink),text:v},s));
  if(i===3)E('line',{x1:0,x2:W,y1:y-14,y2:y-14,stroke:C.rule,'stroke-width':.5},s);
 });
}
const DRAWN14=[['Fixed controller (PD)','fixed PD',C.ctrl],['Adaptive LS 0.92','adaptive RLS',C.ink],['Qwen3-30B 0% MLP','288 MB · 129.5 Hz',C.blue],['Shuffled weights 0% MLP','288 MB · shuffled','#7A766E']];
const P14={ep:0,t:0,raf:0};
let draw14=()=>{};
function plate14r(){
 const F=D.pure14.robo_runs,ep=F.eps[P14.ep],p=ep.post,last=F.T-1;
 const at=(a,m,t)=>{const i=Math.min(Math.floor(t),last-1),u=t-i;return Array.from({length:m},(_,k)=>a[m*i+k]*(1-u)+a[m*(i+1)+k]*u)};
 const joints=q=>{const e=[p.l1*Math.cos(q[0]),p.l1*Math.sin(q[0])];return [[0,0],e,[e[0]+p.l2*Math.cos(q[0]+q[1]),e[1]+p.l2*Math.sin(q[0]+q[1])]]};
 const pos=q=>joints(q)[2],path=a=>Array.from({length:F.T},(_,i)=>pos(a.slice(2*i,2*i+2)));
 const ref=path(ep.ref),trails=ep.ctl.map(c=>path(c.s)),pad=.15;
 const pts=[ref,...trails,[[0,0]],...ep.ctl.map(c=>Array.from({length:F.T},(_,i)=>joints(c.s.slice(2*i,2*i+2))[1]))].flat();
 const lim=k=>[Math.min(...pts.map(q=>q[k]))-pad,Math.max(...pts.map(q=>q[k]))+pad],[xa,xb]=lim(0),[ya,yb]=lim(1),z=PW/Math.max(xb-xa,yb-ya);
 const X=v=>PW/2+(v-(xa+xb)/2)*z,Y=v=>PW/2-(v-(ya+yb)/2)*z;
 const h=svg($('#p14h'),900,46),errs=DRAWN14.map(([name,sub,c],i)=>{const x=i*(PW+PG);
  E('circle',{cx:x+4,cy:8,r:4,fill:c},h);E('text',{x:x+15,y:12,class:'k',style:i===2?'fill:'+C.blue+';font-weight:600':'',text:name},h);
  E('text',{x:x+15,y:26,class:'m',style:'fill:'+(i===2?C.blue:C.gr),text:sub},h);
  return E('text',{x:x+15,y:41,class:'m'},h)});
 const cv=$('#p14rv'),g=cv.getContext('2d'),k=cv.clientWidth/900*devicePixelRatio;cv.width=Math.round(900*k);cv.height=Math.round(PW*k);
 const line=(a,col,w,dash=[])=>{g.beginPath();a.forEach((q,i)=>g[i?'lineTo':'moveTo'](X(q[0]),Y(q[1])));g.strokeStyle=col;g.lineWidth=w;g.setLineDash(dash);g.stroke();g.setLineDash([])};
 const disc=(x,y,r,fill,stroke)=>{g.beginPath();g.arc(x,y,r,0,7);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.lineWidth=1.25;g.stroke()}};
 const e0=26,e1=116,T=t=>EW*t/last,R=v=>e1-(e1-e0)*Math.min(v,ECAP)/ECAP,s=svg($('#p14e'),900,140);
 [0,F.settle,ECAP].forEach((v,i)=>{E('line',{x1:0,x2:EW,y1:R(v),y2:R(v),stroke:i===1?C.forest:C.rule,'stroke-width':i?.75:1,'stroke-dasharray':i===1?'1 3':''},s);E('text',{x:EW+8,y:R(v)+4,class:'m',text:v},s)});
 E('text',{x:0,y:12,text:'tracking error, m'},s);E('text',{x:112,y:12,style:'fill:'+C.forest,text:'dotted: settle threshold'},s);
 E('rect',{y:e0,width:EW,height:e1-e0},E('clipPath',{id:'clip14'},s));const ge=E('g',{'clip-path':'url(#clip14)'},s),px=(e1-e0)/ECAP;
 ep.ctl.forEach((c,i)=>E('path',{d:c.e.map((v,j)=>(j?'L':'M')+T(j).toFixed(1)+' '+(e1-px*v).toFixed(1)).join(''),fill:'none',stroke:DRAWN14[i][2],'stroke-width':i===2?2:1.5,'stroke-dasharray':i===0?'4 2.5':''},ge));
 E('line',{x1:T(ep.shock),x2:T(ep.shock),y1:4,y2:e1,stroke:C.red},s);
 E('text',{x:T(ep.shock)+7,y:12,class:'m',style:'fill:'+C.red,text:`shock ${f(ep.shock*F.dt,2)} s  ·  payload +${f(p.m_p,2)} kg  ·  friction ×${f(p.b1/ep.pre.b1,1)}, ×${f(p.b2/ep.pre.b2,1)}`},s);
 for(let v=0;v<=last*F.dt;v++)E('text',{x:T(v/F.dt),y:e1+18,'text-anchor':v?'middle':'start',class:'m',text:v},s);E('text',{x:EW,y:e1+18,'text-anchor':'end',text:'s'},s);
 const cur=E('line',{y1:e0,y2:e1,stroke:C.ink,'stroke-width':.75},s),kn=E('circle',{cy:e1,r:4.5,fill:C.ink},s);
 draw14=()=>{const t=P14.t,hit=t>=ep.shock,flash=hit&&t<ep.shock+8;g.setTransform(k,0,0,k,0,0);g.clearRect(0,0,900,PW);g.lineJoin='round';g.lineCap='butt';
  ep.ctl.forEach((c,i)=>{const col=DRAWN14[i][2],q=at(c.s,2,t),a=pos(q),b=pos(at(ep.ref,2,t));
   g.save();g.translate(i*(PW+PG),0);g.beginPath();g.rect(0,0,PW,PW);g.fillStyle='#FCFBF8';g.fill();g.clip();
   line(ref,C.ink,.75,[3,3]);line([...trails[i].slice(0,Math.floor(t)+1),a],col,1.75);
   if(hit){const o=trails[i][ep.shock];disc(X(o[0]),Y(o[1]),3.5,'#FCFBF8',C.red)}
   const J=joints(q);line(J,C.ink,2.5);g.fillStyle=C.ink;g.fillRect(X(0)-4,Y(0)-4,8,8);disc(X(J[1][0]),Y(J[1][1]),3,'#FCFBF8',C.ink);disc(X(a[0]),Y(a[1]),hit?6:3.5,hit?C.red:col);
   disc(X(b[0]),Y(b[1]),4.5,null,C.ink);
   g.restore();g.strokeStyle=flash?C.red:C.rule;g.lineWidth=flash?1.5:1;g.strokeRect(i*(PW+PG)+.5,.5,PW-1,PW-1);
   const j=Math.min(Math.floor(t),last-1);errs[i].textContent=`error ${f(c.e[j]*(1-t+j)+c.e[j+1]*(t-j))} m`});
  cur.setAttribute('x1',T(t));cur.setAttribute('x2',T(t));kn.setAttribute('cx',T(t))};
 const ov=E('rect',{x:0,y:e0-8,width:EW,height:e1-e0+20,fill:'transparent',class:'scrub'},s);
 const seek=ev=>{const q=s.createSVGPoint();q.x=ev.clientX;q.y=ev.clientY;P14.t=Math.max(0,Math.min(last,q.matrixTransform(s.getScreenCTM().inverse()).x/EW*last));draw14()};
 ov.onpointerdown=ev=>{stop14();ov.setPointerCapture(ev.pointerId);seek(ev)};ov.onpointermove=ev=>{if(ov.hasPointerCapture(ev.pointerId))seek(ev)};
 draw14();
}
function stop14(){cancelAnimationFrame(P14.raf);P14.raf=0;$('#play14').textContent='Play'}
function play14(){if(P14.raf){stop14();return}
 $('#play14').textContent='Pause';const F=D.pure14.robo_runs,n=F.T-1;if(P14.t>=n)P14.t=0;let last=null;
 const step=now=>{if(last!==null)P14.t=Math.min(n,P14.t+(now-last)/1000/F.dt);last=now;draw14();if(P14.t>=n)stop14();else P14.raf=requestAnimationFrame(step)};
 P14.raf=requestAnimationFrame(step)}
function pick14(ep){stop14();Object.assign(P14,{ep,t:D.pure14.robo_runs.eps[ep].shock+16});plate14r()}
function plate14c(){
 const K=D.pure14.ko,W=900,H=232,s=svg($('#p14c'),W,H);
 // Left: 8x8 induction head heatmap for ar_assoc_d512
 const gx0=28,gy0=42,cw=24,ch=19;
 E('text',{x:0,y:14,class:'k',text:`ar_assoc_d512 Induction Heads (C1a ${f(K.c1a,4)} · C2 ${f(K.c2,4)})`},s);
 for(let h=0;h<8;h++)E('text',{x:gx0+h*cw+cw/2,y:gy0-6,'text-anchor':'middle',class:'m',text:'H'+h},s);
 K.scores.forEach((row,l)=>{E('text',{x:gx0-6,y:gy0+l*ch+ch/2+4,'text-anchor':'end',class:'m',text:'L'+l},s);
  row.forEach((sc,h)=>{const top=l===2&&(h===0||h===1),x=gx0+h*cw,y=gy0+l*ch;
   const fill=top?C.red:sc>0.1?C.blue:C.tint;
   const op=top?1:sc>0.1?0.35+0.65*sc:0.25+0.75*Math.min(1,sc*15);
   const cell=E('rect',{x:x+1,y:y+1,width:cw-2,height:ch-2,fill,opacity:op,stroke:top?C.ink:C.rule,'stroke-width':top?1:.5,class:'cell'},s);
   cell.onmouseenter=()=>{$('#r14c').textContent=`ar_assoc_d512  L${l}H${h}   induction score ${f(sc,4)}`+(top?'   [CAUSAL CIRCUIT HEAD]':'')}})});
 E('text',{x:gx0,y:gy0+8*ch+16,class:'m',style:'fill:'+C.red,text:'L2.H1 0.969 · L2.H0 0.967'},s);
 // Right: Zero-shot causal head knockout curve on C2
 const rx0=340,rx1=856,ry0=38,ry1=196,ks=[0,1,2,4],RX=i=>rx0+26+(rx1-rx0-52)*i/3,RY=v=>ry1-(ry1-ry0)*Math.min(v,1.4)/1.4;
 E('text',{x:rx0,y:14,class:'k',text:'Removing 2 heads: 0.35 → 1.18; removing 2 random heads: 0.39'},s);
 [0,.5,1,1.4].forEach(v=>{E('line',{x1:rx0,x2:rx1,y1:RY(v),y2:RY(v),stroke:v===1?C.ink:C.rule,'stroke-width':v===1?.75:.5,'stroke-dasharray':v===1?'4 3':''},s);
  E('text',{x:rx0-8,y:RY(v)+4,'text-anchor':'end',class:'m',text:v===1.4?'1.4':v},s)});
 E('text',{x:rx1,y:RY(1)-5,'text-anchor':'end',class:'k',text:'guess zero (1.0)'},s);
 // Random baseline band + line
 E('path',{d:K.ks.map((q,i)=>(i?'L':'M')+RX(i)+' '+RY(q.rand_mean)).join(''),fill:'none',stroke:C.ctrl,'stroke-width':1.5,'stroke-dasharray':'3 3'},s);
 K.ks.forEach((q,i)=>{q.rand_draws.forEach(d=>E('circle',{cx:RX(i),cy:RY(d),r:2.25,fill:'none',stroke:C.ctrl,'stroke-width':1},s));
  E('circle',{cx:RX(i),cy:RY(q.rand_mean),r:3.5,fill:'#F7F5F0',stroke:C.gr,'stroke-width':1.25},s)});
 // Top induction head knockout line
 E('path',{d:K.ks.map((q,i)=>(i?'L':'M')+RX(i)+' '+RY(q.mse)).join(''),fill:'none',stroke:C.red,'stroke-width':2.25},s);
 K.ks.forEach((q,i)=>{const x=RX(i),y=RY(q.mse);
  E('circle',{cx:x,cy:y,r:4.5,fill:i?C.red:C.blue},s);
  const tag=i===0?`k=0: ${f(q.mse,3)}`:i===1?`${f(q.mse,3)} (+${q.z.toFixed(1)}σ)`:i===2?`${f(q.mse,3)} (+${q.z.toFixed(1)}σ)`:`${f(q.mse,3)}`;
  E('text',{x:i===3?x-8:x+8,y:i===0?y-10:y+(i===2?-10:4),'text-anchor':i===3?'end':'start',class:'m',style:HALO+';fill:'+(i?C.red:C.blue)+';font-weight:600',text:tag},s);
  if(i===2)E('text',{x:x+8,y:RY(q.rand_mean)+14,class:'m',style:HALO+';fill:'+C.gr,text:`rand ${f(q.rand_mean,3)} ± ${f(q.rand_std,3)}`},s);
  E('text',{x,y:ry1+18,'text-anchor':'middle',class:'m',text:i===0?'k=0 (intact)':i===1?'k=1 (L2.H1)':i===2?'k=2 (+L2.H0)':'k=4'},s);
  E('rect',{x:x-55,y:ry0,width:110,height:ry1-ry0,fill:'transparent'},s).onmouseenter=()=>{$('#r14c').textContent=
   `k=${q.k}   ablated MSE ${f(q.mse,4)}   random ${f(q.rand_mean,4)} ± ${f(q.rand_std,4)}`+(q.z?`   z = +${q.z.toFixed(1)}σ`:'')+(q.heads.length?`   heads ${q.heads.map(([l,h])=>`L${l}H${h}`).join(', ')}`:'')}});
 s.onmouseleave=()=>{$('#r14c').textContent=''};
}
{const h=$('#c14r');tabs(h,'episode',D.pure14.robo_runs.eps.map((e,i)=>[i,e.label]),()=>P14.ep,v=>pick14(v));
 const b=document.createElement('button');b.id='play14';b.className='on';b.textContent='Play';b.onclick=play14;h.appendChild(b)}
plate13a();plate13b();plate14a();plate14b();pick14(0);plate14c();addEventListener('resize',plate14r);
plate1();plate2();plate3();plate4();plate5();plate6();plate7();plate8();plate9();plate10();

/* ---------- XV: Task Specimens ---------- */
const P15={g:'all',ep:0};
// Strict color grammar: CH15 = non-red data channels; C.red = shocks/impacts/corners ONLY; C.blue = learned model
const CH15=[C.ink,'#5B6B7C','#2B6E6E','#9A6B26',C.forest,'#6E5B7B'];
// Slate (#3D5A73) <-> Paper (#FCFBF8) <-> Ochre (#B5762A) so blue/red keep strict semantic meaning
function divCol(v,lim){const t=Math.max(-1,Math.min(1,v/lim));
 if(t>=0){const r=Math.round(252-t*71),g=Math.round(251-t*133),b=Math.round(248-t*206);return `rgb(${r},${g},${b})`}
 const a=-t,r=Math.round(252-a*191),g=Math.round(251-a*161),b=Math.round(248-a*133);return `rgb(${r},${g},${b})`}
function spPath(pts){return pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join('')}
function spPathBreak(xs,ys,jump){let d='',brk=true;for(let i=0;i<xs.length;i++){if(i>0&&Math.abs(ys[i]-ys[i-1])>jump)brk=true;
 d+=(brk?'M':'L')+xs[i].toFixed(1)+' '+ys[i].toFixed(1);brk=false}return d}
function spExtent(arr,pad=.08){let lo=Infinity,hi=-Infinity;for(const v of arr){if(v<lo)lo=v;if(v>hi)hi=v}const d=Math.max(1e-4,hi-lo);return [lo-d*pad,hi+d*pad]}
function placePairLabels(s,x,y1,t1,c1,y2,t2,c2,ymin,ymax){
 let a=Math.max(ymin,Math.min(ymax,y1)),b=Math.max(ymin,Math.min(ymax,y2));
 if(Math.abs(a-b)<11){const mid=(a+b)/2;if(a<=b){a=Math.max(ymin,mid-6);b=Math.min(ymax,a+12)}else{b=Math.max(ymin,mid-6);a=Math.min(ymax,b+12)}}
 E('text',{x,y:a+3,class:'m',style:'font-size:9.5px;fill:'+c1,text:t1},s);
 E('text',{x,y:b+3,class:'m',style:'font-size:9.5px;fill:'+c2,text:t2},s);
}
function drawContours2D(s,Z,rx0,ry0,pw,ph,levels){
 const N=Z.length,cw=pw/(N-1),ch=ph/(N-1);
 levels.forEach(([lvl,dash])=>{let d='';
  for(let i=0;i<N-1;i++)for(let j=0;j<N-1;j++){
   const v00=Z[i][j],v10=Z[i+1][j],v11=Z[i+1][j+1],v01=Z[i][j+1];
   const pts=[];
   const edge=(a,b,x1,y1,x2,y2)=>{if((a<lvl&&b>=lvl)||(b<lvl&&a>=lvl)){const t=(lvl-a)/(b-a);pts.push([x1+t*(x2-x1),y1+t*(y2-y1)])}};
   const xa=rx0+i*cw,xb=xa+cw,yb=ry0+ph-j*ch,ya=yb-ch;
   edge(v00,v10,xa,yb,xb,yb);edge(v10,v11,xb,yb,xb,ya);edge(v11,v01,xb,ya,xa,ya);edge(v01,v00,xa,ya,xa,yb);
   if(pts.length>=2)d+=`M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}L${pts[1][0].toFixed(1)} ${pts[1][1].toFixed(1)}`;
  }
  if(d)E('path',{d,fill:'none',stroke:C.ink,'stroke-width':dash?.6:.95,'stroke-opacity':dash?.45:.7,'stroke-dasharray':dash},s);
 });
}
const P15_DESC={
 c1a:'Predict a number from an 8-D vector using one hidden linear weight vector.',
 c1c:'Predict a number from a 4-D vector using a hidden 2-layer ReLU neural network.',
 l4b:'Predict the product (u·x)(v·x) of two hidden directions; no linear rule can fit it.',
 t3_tropical:'Predict a sum of 4 sharp V-shaped folds (|w·x − b|); red ticks mark the corners.',
 c2:'6 coupled numbers evolving via s_{t+1} = A·s_t + noise. Plotting channel 1 of 6: Truth vs Model.',
 l4a:'4 coupled numbers that randomly switch between two hidden linear rules (A₀, A₁). Plotting channel 1 of 4: Truth vs Model.',
 p1:'2-link robot arm with a sudden mid-trajectory payload pickup. Given joint angles, predict Joint 1 motor torque: Truth vs Model.',
 p2:'Chaotic 3D Lorenz butterfly rotated into random coordinates. Given rotated state u, predict its velocity du₁/dt: Truth vs Model.',
 p3:'Chaotic double pendulum. Given joint angles, predict Joint 1 angular acceleration θ̈₁: Truth vs Model.',
 ks_pde:'Kuramoto–Sivashinsky PDE: a 1D chaotic fluid/flame wave u(x,t) over space and time (slate = trough, ochre = crest). Predict next-step wave mode 1: Truth vs Model.',
 t1_billiards:'1D bouncing ball hitting walls at x=0 and x=W (restitution e). Predict next velocity after bounces: Truth vs Model.',
 t2_stick_slip:'Block dragged with dry Coulomb friction (sticks when force < μ, then slips). Predict next velocity: Truth vs Model.',
 ecg:'Synthetic 2-lead heartbeat waveform (offline dry-test, not real patient data). Task: predict next voltage.',
 cl_arm:'Closed-loop 2-link robot arm control under a sudden mid-trajectory payload shock. Tracking error (lower is better): Qwen3-30B 0%-MLP vs Fixed PD.',
 cl_quad:'Closed-loop 2D quadrotor flying through a mid-flight shock. Reference path vs Oracle (knows true physics) vs Fixed PD.',
 cl_hopper:'Closed-loop 1-legged hopping robot suffering a mid-flight actuator fault over ground (z=0). Foot height: Oracle vs Fixed PD.',
 ar:'Associative recall: given 6 random 8-bit key→value pairs and a query key, copy back its matching 8-bit value.',
 multihop:'Two-hop lookup: follow query k₁ through table 1 to key k₂, then look up k₂ in shuffled table 2 to return value v.',
 s5:'Permutation state tracking (group S₅): start from 5 ordered items h₀ and apply 8 consecutive swaps, predicting the full ordering after each step.',
 exp15c:'Natural-language Von Neumann test: 4 in-context rule families (copy, cipher, 2-hop syllogism, contradiction) plus 1 stored-fact ROM query.',
};
function p15Pred(id){
 const t=D.plate15_preds&&D.plate15_preds.tasks&&D.plate15_preds.tasks[id];
 return t&&t.episodes&&t.episodes[P15.ep]?t.episodes[P15.ep]:null;
}
function p15Badge(spec){
 if(spec.id==='cl_arm'||p15Pred(spec.id))return ['REAL MODEL · QWEN3-30B 0%-MLP','real'];
 if(spec.id==='cl_quad'||spec.id==='cl_hopper')return ['ORACLE VS FIXED PD · NO LEARNED MODEL','nomodel'];
 return ['NO MODEL SHOWN · TASK DATA ONLY','nomodel'];
}
function drawPredSeries(s,x0,x1,y0,y1,pred,opts={}){
 const yt=pred.y_true,ya=pred.y_pred_attn,yr=pred.y_pred_rs,L=yt.length;
 const [tLo,tHi]=spExtent([...yt,...ya],.14);
 const tSpan=Math.max(1e-3,tHi-tLo),lo=Math.max(tLo-0.45*tSpan,Math.min(tLo,...yr)),hi=Math.min(tHi+0.45*tSpan,Math.max(tHi,...yr));
 const X=t=>x0+(x1-x0)*t/(L-1);
 const Y=v=>y1-(y1-y0)*(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo);
 // Optional shaded bands (e.g., A1 regime or stick steps)
 if(opts.shadeMask){
  for(let t=0;t<L-1;t++)if(opts.shadeMask[t]){
   E('rect',{x:X(t),y:y0,width:Math.max(1,X(t+1)-X(t)),height:y1-y0,fill:C.tint},s)}
  if(opts.shadeLabel){
   const runs=[];let cur=opts.shadeMask[0]?1:0,st=0;
   for(let t=1;t<L-1;t++){const v=opts.shadeMask[t]?1:0;if(v!==cur){runs.push([cur,st,t]);cur=v;st=t}}
   runs.push([cur,st,L-1]);
   const best=runs.filter(r=>r[0]===1).sort((a,b)=>(b[2]-b[1])-(a[2]-a[1]))[0];
   if(best&&X(best[2])-X(best[1])>=22)E('text',{x:(X(best[1])+X(best[2]))/2,y:y0+11,'text-anchor':'middle',class:'m',style:'font-size:8.5px;fill:'+C.gr,text:opts.shadeLabel},s);
  }
 }
 if(lo<0&&hi>0)E('line',{x1:x0,x2:x1,y1:Y(0),y2:Y(0),stroke:C.rule,'stroke-dasharray':'2 2'},s);
 E('rect',{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:'none',stroke:C.rule,'stroke-width':.75},s);
 if(opts.shockIdx!=null){
  const sx=X(opts.shockIdx);
  E('line',{x1:sx,x2:sx,y1:y0,y2:y1,stroke:C.red,'stroke-width':1.2},s);
  if(opts.shockLabel){
   const onLeft=sx>(x0+x1)/2+16;
   E('text',{x:onLeft?sx-4:sx+4,y:y0+11,'text-anchor':onLeft?'end':'start',class:'m',style:HALO+';font-size:8.5px;fill:'+C.red,text:opts.shockLabel},s);
  }
 }
 // Grey dashed: Shuffled weights baseline
 E('path',{d:spPath(yr.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.ctrl,'stroke-width':1.25,'stroke-dasharray':'3.5 2.5'},s);
 // Black solid: Ground Truth
 E('path',{d:spPath(yt.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.ink,'stroke-width':1.55},s);
 // Blue solid: Qwen3-30B 0%-MLP prediction
 E('path',{d:spPath(ya.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.blue,'stroke-width':1.7},s);
 // Optional red markers on Truth curve (impacts / stick-slip breakaways)
 if(opts.redMask){
  opts.redMask.forEach((flag,t)=>{if(flag&&t<L)E('circle',{cx:X(t),cy:Y(yt[t]),r:2.8,fill:C.red,stroke:'#FCFBF8','stroke-width':.65},s)});
 }
 E('text',{x:x0,y:y0-8,class:'k',style:'font-size:9.5px',text:opts.title||'Truth (black) vs Model (blue)'},s);
 const mseTxt=opts.compactMse?`A:${f(pred.mse_attn,2)} · S:${f(pred.mse_rs,2)}`:`Attn MSE ${f(pred.mse_attn,2)} · Shuf ${f(pred.mse_rs,2)}`;
 E('text',{x:x1,y:y0-8,'text-anchor':'end',class:'m',style:'font-size:9px;fill:'+C.blue,text:mseTxt},s);
 E('text',{x:x0-4,y:y0+7,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(hi,1)},s);
 E('text',{x:x0-4,y:y1,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(lo,1)},s);
 E('text',{x:x0,y:y1+13,class:'m',style:'font-size:9px',text:'t=0'},s);
 E('text',{x:x1,y:y1+13,'text-anchor':'end',class:'m',style:'font-size:9px',text:`t=${L-1}`},s);
}
function renderRegression(host,sub,spec,ep){
 const W=420,H=166,s=svg(host,W,H),pred=p15Pred(spec.id);
 // Left panel: THE HIDDEN RULE
 const lx0=30,lx1=194,ly0=24,ly1=136,lw=lx1-lx0,lh=ly1-ly0;
 E('text',{x:lx0,y:13,class:'k',text:'THE HIDDEN RULE'},s);
 if(spec.id==='c1a'){
  const xs=[ep.line[0][0],ep.line[1][0],...ep.proj],ys=[ep.line[0][1],ep.line[1][1],...ep.y];
  const [xlo,xhi]=spExtent(xs,.08),[ylo,yhi]=spExtent(ys,.1);
  const X=v=>lx0+lw*(v-xlo)/(xhi-xlo),Y=v=>ly1-lh*(v-ylo)/(yhi-ylo);
  E('rect',{x:lx0,y:ly0,width:lw,height:lh,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
  if(ylo<0&&yhi>0)E('line',{x1:lx0,x2:lx1,y1:Y(0),y2:Y(0),stroke:C.rule,'stroke-dasharray':'2 2'},s);
  E('line',{x1:X(ep.line[0][0]),y1:Y(ep.line[0][1]),x2:X(ep.line[1][0]),y2:Y(ep.line[1][1]),stroke:C.ink,'stroke-width':1.5},s);
  ep.proj.forEach((p,t)=>E('circle',{cx:X(p),cy:Y(ep.y[t]),r:2.2,fill:'#FCFBF8',stroke:C.ink,'stroke-width':1.1},s));
  E('text',{x:lx0-4,y:ly0+7,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(yhi,1)},s);
  E('text',{x:lx0-4,y:ly1,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(ylo,1)},s);
  E('text',{x:(lx0+lx1)/2,y:152,'text-anchor':'middle',class:'m',style:'font-size:9px',text:'1D slice along w·x'},s);
 } else if(spec.id==='l4b'){
  const sq=Math.min(lw,lh),sx0=lx0+Math.round((lw-sq)/2),sy0=ly0,span=ep.surf_span||2.5;
  const Z=ep.surf,N=Z.length,zlim=Math.max(1e-4,...Z.flat().map(Math.abs)),pcw=sq/N,pch=sq/N;
  for(let i=0;i<N;i++)for(let j=0;j<N;j++)
   E('rect',{x:(sx0+i*pcw).toFixed(1),y:(sy0+sq-(j+1)*pch).toFixed(1),width:(pcw+.35).toFixed(1),height:(pch+.35).toFixed(1),fill:divCol(Z[i][j],zlim)},s);
  E('line',{x1:sx0,x2:sx0+sq,y1:sy0+sq/2,y2:sy0+sq/2,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'2 2',opacity:.6},s);
  E('line',{x1:sx0+sq/2,x2:sx0+sq/2,y1:sy0,y2:sy0+sq,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'2 2',opacity:.6},s);
  [[sx0+sq-11,sy0+13,'+'],[sx0+11,sy0+sq-6,'+'],[sx0+11,sy0+13,'−'],[sx0+sq-11,sy0+sq-6,'−']].forEach(([x,y,t])=>
   E('text',{x,y,'text-anchor':'middle',class:'m k',style:'font-size:11px;font-weight:700',text:t},s));
  const X=v=>sx0+sq*(Math.max(-span,Math.min(span,v))+span)/(2*span);
  const Y=v=>sy0+sq-sq*(Math.max(-span,Math.min(span,v))+span)/(2*span);
  ep.u_proj.forEach((u,t)=>E('circle',{cx:X(u),cy:Y(ep.v_proj[t]),r:2.2,fill:'#FCFBF8',stroke:C.ink,'stroke-width':1.1},s));
  E('rect',{x:sx0,y:sy0,width:sq,height:sq,fill:'none',stroke:C.rule,'stroke-width':.75},s);
  E('text',{x:sx0-4,y:sy0+sq/2+3,'text-anchor':'end',class:'m',style:'font-size:9px',text:'v·x'},s);
  E('text',{x:sx0+sq/2,y:152,'text-anchor':'middle',class:'m',style:'font-size:9px',text:'u·x (2D saddle)'},s);
 } else {
  const [ylo,yhi]=spExtent(ep.cut_y,.14);
  const X=v=>lx0+lw*(v+2.5)/5,Y=v=>ly1-lh*(v-ylo)/(yhi-ylo);
  E('rect',{x:lx0,y:ly0,width:lw,height:lh,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
  if(ylo<0&&yhi>0)E('line',{x1:lx0,x2:lx1,y1:Y(0),y2:Y(0),stroke:C.rule,'stroke-dasharray':'2 2'},s);
  E('path',{d:spPath(ep.cut_s.map((sv,i)=>[X(sv),Y(ep.cut_y[i])])),fill:'none',stroke:C.ink,'stroke-width':1.6},s);
  if(spec.id==='t3_tropical'&&ep.cut_kinks){
   ep.cut_kinks.forEach(([sk,yk])=>{const kx=X(sk),ky=Y(yk);
    E('line',{x1:kx,x2:kx,y1:Math.max(ly0+2,ky-7),y2:Math.min(ly1-2,ky+7),stroke:C.red,'stroke-width':1.25},s);
    E('circle',{cx:kx,cy:ky,r:2.4,fill:C.red},s)});
  }
  E('text',{x:lx0-4,y:ly0+7,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(yhi,1)},s);
  E('text',{x:lx0-4,y:ly1,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(ylo,1)},s);
  E('text',{x:(lx0+lx1)/2,y:152,'text-anchor':'middle',class:'m',style:'font-size:9px',text:spec.id==='t3_tropical'?'1D slice; red = corners':'1D slice of true function'},s);
 }
 // Right panel: PREDICTION vs TRUTH (Blue filled = Qwen3-30B 0%-MLP, Grey hollow = Shuffled weights)
 const rx0=244,rx1=408,ry0=24,ry1=136,rw=rx1-rx0,rh=ry1-ry0;
 E('text',{x:rx0,y:13,class:'k',text:'PREDICTION vs TRUTH'},s);
 if(pred){
  const yt=pred.y_true,ya=pred.y_pred_attn,yr=pred.y_pred_rs;
  const [tLo,tHi]=spExtent([...yt,...ya],.16);
  const tSp=Math.max(1e-3,tHi-tLo);
  const lo=Math.max(tLo-0.4*tSp,Math.min(tLo,...yr)),hi=Math.min(tHi+0.4*tSp,Math.max(tHi,...yr));
  const RX=v=>rx0+rw*(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo);
  const RY=v=>ry1-rh*(Math.max(lo,Math.min(hi,v))-lo)/(hi-lo);
  E('rect',{x:rx0,y:ry0,width:rw,height:rh,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
  E('line',{x1:RX(lo),y1:RY(lo),x2:RX(hi),y2:RY(hi),stroke:C.ink,'stroke-width':.9,'stroke-dasharray':'3 2'},s);
  E('text',{x:rx1-4,y:ry0+10,'text-anchor':'end',class:'m k',style:'font-size:8.5px',text:'perfect'},s);
  // Grey hollow circles = Shuffled weights
  yt.forEach((yv,t)=>E('circle',{cx:RX(yv),cy:RY(yr[t]),r:t>=8?2.7:1.8,fill:'#FCFBF8',stroke:C.ctrl,'stroke-width':t>=8?1.2:.9},s));
  // Blue filled dots = Qwen3-30B 0%-MLP
  yt.forEach((yv,t)=>E('circle',{cx:RX(yv),cy:RY(ya[t]),r:t>=8?3.0:2.0,fill:C.blue,opacity:t>=8?.95:.55},s));
  E('text',{x:rx0-4,y:ry0+7,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(hi,1)},s);
  E('text',{x:rx0-4,y:ry1,'text-anchor':'end',class:'m',style:'font-size:9px',text:f(lo,1)},s);
  E('text',{x:(rx0+rx1)/2,y:152,'text-anchor':'middle',class:'m',style:'font-size:9px',text:'True value (x) vs Pred (y)'},s);
  sub.textContent=`Qwen3-30B 0%-MLP MSE ${f(pred.mse_attn,3)} (blue dots) · Shuffled MSE ${f(pred.mse_rs,3)} (grey rings) · 2nd half (t≥8) enlarged`;
 } else {
  const vals=[...ep.y_clean,...ep.y_ridge];
  const [lo,hi]=spExtent(vals,.14);
  const RX=v=>rx0+rw*(v-lo)/(hi-lo),RY=v=>ry1-rh*(v-lo)/(hi-lo);
  E('rect',{x:rx0,y:ry0,width:rw,height:rh,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
  E('line',{x1:RX(lo),y1:RY(lo),x2:RX(hi),y2:RY(hi),stroke:C.ink,'stroke-width':.85,'stroke-dasharray':'3 2'},s);
  ep.y_clean.forEach((yc,t)=>E('circle',{cx:RX(yc),cy:RY(ep.y_ridge[t]),r:t>=8?2.6:1.9,fill:'#FCFBF8',stroke:t>=8?C.gr:C.ctrl,'stroke-width':1.1},s));
  E('text',{x:(rx0+rx1)/2,y:152,'text-anchor':'middle',class:'m',style:'font-size:9px',text:'True value (x) vs Pred (y)'},s);
  sub.textContent=`Causal ridge MSE ${f(ep.ridge_mse,3)}`;
 }
}
function renderDynamics(host,sub,spec,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred(spec.id);
 if(pred){
  drawPredSeries(s,34,408,22,134,pred,{
   title:spec.id==='c2'?'Channel 1 of 6 (s₁): Truth vs Model':'Channel 1 of 4 (s₁): Truth vs Model',
   shadeMask:ep.z||null,
   shadeLabel:ep.z?'A₁':null,
  });
  const nSw=ep.z?ep.z.slice(1).filter((v,i)=>v!==ep.z[i]).length:0;
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half)`+(ep.z?` · ${nSw} regime switches (white A₀, shaded A₁)`:' · d=6 linear rotation');
  return;
 }
 const S=ep.S,L=S.length,d=S[0].length,x0=34,x1=408,y0=24,y1=134,[lo,hi]=spExtent(S.flat(),.1);
 const X=t=>x0+(x1-x0)*t/(L-1),Y=v=>y1-(y1-y0)*(v-lo)/(hi-lo);
 E('rect',{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:'none',stroke:C.rule,'stroke-width':.75},s);
 E('path',{d:spPath(S.map((r,t)=>[X(t),Y(r[0])])),fill:'none',stroke:C.ink,'stroke-width':1.6},s);
 sub.textContent=`d=${d} · L=${L}`;
}
function renderP1(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred('p1');
 if(pred){
  drawPredSeries(s,34,408,22,134,pred,{
   title:'Joint 1 torque τ₁: Truth vs Model',
   shockIdx:ep.s_pick,
   shockLabel:`+${ep.m_p} kg`,
  });
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · payload shock +${ep.m_p} kg at t=${ep.s_pick}`;
  return;
 }
 sub.textContent=`payload shock +${ep.m_p} kg at t=${ep.s_pick}`;
}
function renderP2(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred('p2');
 // Left mini butterfly thumbnail (NO blue dots — ink/slate only!)
 const xa=24,xb=142,ya=22,yb=134;
 const all=[...ep.xz,...ep.xz_fine];
 const [xlo,xhi]=spExtent(all.map(p=>p[0]),.08),[ylo,yhi]=spExtent(all.map(p=>p[1]),.08);
 const LX=v=>xa+(xb-xa)*(v-xlo)/(xhi-xlo),LY=v=>yb-(yb-ya)*(v-ylo)/(yhi-ylo);
 E('rect',{x:xa,y:ya,width:xb-xa,height:yb-ya,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
 E('path',{d:spPath(ep.xz_fine.map(p=>[LX(p[0]),LY(p[1])])),fill:'none',stroke:CH15[1],'stroke-width':.85,opacity:.75},s);
 ep.xz.forEach(p=>E('circle',{cx:LX(p[0]),cy:LY(p[1]),r:1.25,fill:C.ink,opacity:.75},s));
 E('circle',{cx:LX(ep.xz[0][0]),cy:LY(ep.xz[0][1]),r:2.6,fill:C.forest},s);
 E('text',{x:xa,y:14,class:'k',style:'font-size:9.5px',text:'Hidden 3D attractor'},s);
 E('text',{x:(xa+xb)/2,y:147,'text-anchor':'middle',class:'m',style:'font-size:8.5px',text:`Lorenz (x,z) · ρ=${ep.rho}`},s);
 // Right: Truth vs Qwen3-30B Prediction of du1/dt
 if(pred){
  drawPredSeries(s,178,408,22,134,pred,{
   title:'Predict du₁/dt',
   compactMse:true,
  });
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · green dot = start · L=64`;
 } else {
  sub.textContent=`ρ=${ep.rho} · L=64`;
 }
}
function renderP3(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred('p3');
 // Left mini bob trail thumbnail (NO blue dots — ink/slate only!)
 const xa=24,xb=142,ya=22,yb=134,R=ep.reach*1.08,cx=(xa+xb)/2,cy=(ya+yb)/2,sc=Math.min(xb-xa,yb-ya)/(2*R);
 E('rect',{x:xa,y:ya,width:xb-xa,height:yb-ya,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
 E('circle',{cx,cy,r:ep.reach*sc,fill:'none',stroke:C.rule,'stroke-dasharray':'2 2'},s);
 E('path',{d:spPath(ep.bob_fine.map(p=>[cx+p[0]*sc,cy-p[1]*sc])),fill:'none',stroke:CH15[1],'stroke-width':.85,opacity:.75},s);
 ep.bob.forEach(p=>E('circle',{cx:cx+p[0]*sc,cy:cy-p[1]*sc,r:1.25,fill:C.ink,opacity:.75},s));
 E('circle',{cx:cx+ep.bob[0][0]*sc,cy:cy-ep.bob[0][1]*sc,r:2.6,fill:C.forest},s);
 E('text',{x:xa,y:14,class:'k',style:'font-size:9.5px',text:'Double-arm bob'},s);
 E('text',{x:(xa+xb)/2,y:147,'text-anchor':'middle',class:'m',style:'font-size:8.5px',text:`reach ±${ep.reach} m`},s);
 // Right: Truth vs Qwen3-30B Prediction of ddtheta1
 if(pred){
  drawPredSeries(s,178,408,22,134,pred,{
   title:'Predict θ̈₁',
   compactMse:true,
  });
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · green dot = start · L=48`;
 } else {
  sub.textContent=`reach=${ep.reach} m · L=48`;
 }
}
function renderKS(host,sub,ep){
 host.innerHTML='';
 const pred=p15Pred('ks_pde');
 // Top: compact spacetime heatmap u(x,t)
 const cv=document.createElement('canvas'),W=420,Hc=66;
 const dpr=Math.min(2,window.devicePixelRatio||1);cv.width=W*dpr;cv.height=Hc*dpr;cv.style.aspectRatio=`${W}/${Hc}`;
 host.appendChild(cv);const g=cv.getContext('2d');g.scale(dpr,dpr);
 g.fillStyle='#FCFBF8';g.fillRect(0,0,W,Hc);
 const U=ep.u,T=U.length,N=U[0].length,x0=34,y0=16,pw=W-46,ph=Hc-20;
 const lim=Math.max(1.2,...U.flat().map(Math.abs));
 const cw=pw/T,ch=ph/N;
 for(let t=0;t<T;t++)for(let i=0;i<N;i++){g.fillStyle=divCol(U[t][i],lim);g.fillRect(x0+t*cw,y0+i*ch,cw+.4,ch+.4)}
 const sx=x0+ep.t_shock*cw;
 g.strokeStyle=C.red;g.lineWidth=1.35;g.beginPath();g.moveTo(sx,y0);g.lineTo(sx,y0+ph);g.stroke();
 g.strokeStyle=C.rule;g.lineWidth=1;g.strokeRect(x0+.5,y0+.5,pw-1,ph-1);
 g.fillStyle=C.ink;g.font='10px -apple-system,Helvetica,sans-serif';g.textAlign='left';
 g.fillText('Wave field u(x,t): slate = trough, ochre = crest',x0,11);
 g.fillStyle=C.red;g.font='9.5px ui-monospace,monospace';g.textAlign='right';g.fillText(`ν shock t=${ep.t_shock}`,x0+pw,11);
 g.fillStyle=C.gr;g.font='9px ui-monospace,monospace';g.textAlign='right';g.fillText('x=0',x0-4,y0+8);g.fillText('63',x0-4,y0+ph);
 // Bottom: SVG Truth vs Model on wave mode 1
 if(pred){
  const s=E('svg',{viewBox:`0 0 ${W} 102`,style:'margin-top:4px;display:block'},host);
  drawPredSeries(s,34,408,18,86,pred,{
   title:'Next-step wave mode 1: Truth vs Model',
   shockIdx:ep.t_shock,
   shockLabel:'ν shock',
  });
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · ν shock at t=${ep.t_shock} · N=64`;
 } else {
  sub.textContent=`KS-PDE u(x,t) · ν shock at t=${ep.t_shock}`;
 }
}
function renderECG(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),L=ep.lead1.length,x0=28,x1=382;
 const X=t=>x0+(x1-x0)*t/(L-1);
 [0,45,90,135,179].forEach(t=>E('line',{x1:X(t),x2:X(t),y1:22,y2:136,stroke:C.rule,'stroke-width':.5},s));
 const [lo1,hi1]=spExtent(ep.lead1,.08),[lo2,hi2]=spExtent(ep.lead2,.08);
 const span=Math.max(1.1,hi1-lo1,hi2-lo2),bandH=52;
 const draw=(ya,yb,arr,lo,hi,col,lbl)=>{const mid=(lo+hi)/2,ym=(ya+yb)/2,pxPerMv=bandH/span;
  const Y=v=>ym-(v-mid)*pxPerMv;
  E('path',{d:spPath(arr.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:col,'stroke-width':1.3},s);
  E('text',{x:x0-5,y:ym+3,'text-anchor':'end',class:'m',style:'fill:'+col,text:lbl},s)};
 draw(22,74,ep.lead1,lo1,hi1,CH15[0],'I');
 draw(82,134,ep.lead2,lo2,hi2,CH15[2],'II');
 E('rect',{x:x0,y:22,width:x1-x0,height:114,fill:'none',stroke:C.rule,'stroke-width':.75},s);
 const barH=bandH/span,bx=390,by1=130,by0=by1-barH;
 E('line',{x1:bx,x2:bx,y1:by0,y2:by1,stroke:C.ink,'stroke-width':1.5},s);
 E('line',{x1:bx-2.5,x2:bx+2.5,y1:by0,y2:by0,stroke:C.ink,'stroke-width':1.2},s);
 E('line',{x1:bx-2.5,x2:bx+2.5,y1:by1,y2:by1,stroke:C.ink,'stroke-width':1.2},s);
 E('text',{x:bx+4,y:(by0+by1)/2+3,class:'m',style:'font-size:9px;fill:'+C.ink,text:'1mV'},s);
 E('text',{x:x0,y:13,class:'k',text:'Synthetic 2-lead ECG (raw task data)'},s);
 E('text',{x:x0,y:149,class:'m',text:'0.0 s'},s);E('text',{x:x1,y:149,'text-anchor':'end',class:'m',text:'2.0 s'},s);
 sub.textContent=`Lead I (black), Lead II (teal) · 90 Hz synthetic waveform · shared 1 mV scale · no model shown`;
}
function renderBilliards(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred('t1_billiards');
 if(pred){
  drawPredSeries(s,34,408,22,134,pred,{
   title:`Next velocity v (e=${ep.e}): Truth vs Model`,
   redMask:ep.contact,
  });
  const nHit=ep.contact.filter(Boolean).length;
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · red dots = ${nHit} wall impacts (W=${ep.W}, e=${ep.e})`;
  return;
 }
 sub.textContent=`W=${ep.W} · e=${ep.e}`;
}
function renderStickSlip(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),pred=p15Pred('t2_stick_slip');
 if(pred){
  drawPredSeries(s,34,408,22,134,pred,{
   title:`Next velocity v (μ=${ep.mu}): Truth vs Model`,
   shadeMask:ep.stick,
   shadeLabel:'stick',
   redMask:ep.flip,
  });
  sub.textContent=`Attn MSE ${f(pred.mse_attn,3)} · Shuf MSE ${f(pred.mse_rs,3)} (2nd half) · shaded = stick · red dots = slip/sign flips`;
  return;
 }
 sub.textContent=`Coulomb μ=${ep.mu}`;
}
function renderRobotics(host,sub,spec,ep){
 const W=420,H=156,s=svg(host,W,H),x0=36,x1=406,y0=24,y1=134;
 if(spec.id==='cl_arm'){
  const L=ep.nom_err.length,[lo,hi]=[0,Math.max(1.2,...ep.nom_err,...ep.attn_err)*1.08];
  const X=t=>x0+(x1-x0)*t/(L-1),Y=v=>y1-(y1-y0)*(v-lo)/(hi-lo);
  E('rect',{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:'none',stroke:C.rule,'stroke-width':.75},s);
  E('line',{x1:X(ep.t_shock),x2:X(ep.t_shock),y1:y0,y2:y1,stroke:C.red,'stroke-width':1.25},s);
  E('path',{d:spPath(ep.nom_err.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.ctrl,'stroke-width':1.4,'stroke-dasharray':'4 2.5'},s);
  E('path',{d:spPath(ep.attn_err.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.blue,'stroke-width':1.8},s);
  E('text',{x:X(ep.t_shock)-4,y:y0+12,'text-anchor':'end',class:'m',style:HALO+';font-size:9.5px;fill:'+C.red,text:'payload added'},s);
  E('text',{x:x0,y:13,class:'k',text:'Tracking error (m): Qwen3-30B (blue) vs Fixed PD (grey)'},s);
  E('text',{x:x0-5,y:y0+7,'text-anchor':'end',class:'m',text:f(hi,1)},s);
  E('text',{x:x0-5,y:y1,'text-anchor':'end',class:'m',text:'0'},s);
  E('text',{x:x0,y:149,class:'m',text:'0.0 s'},s);E('text',{x:x1,y:149,'text-anchor':'end',class:'m',text:`${f((L-1)*ep.dt,1)} s`},s);
  sub.textContent=`Exp 11A closed-loop ep ${ep.ep_idx} · payload +${ep.m_p} kg at step ${ep.t_shock_step} · lower error = better`;
 } else if(spec.id==='cl_quad'){
  const all=[...ep.ref,...ep.nom,...ep.ora];
  const [xlo,xhi]=spExtent(all.map(p=>p[0]),.12),[zlo,zhi]=spExtent(all.map(p=>p[1]),.12);
  const X=v=>x0+(x1-x0)*(v-xlo)/(xhi-xlo),Y=v=>y1-(y1-y0)*(v-zlo)/(zhi-zlo);
  E('rect',{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:C.paper,stroke:C.rule,'stroke-width':.75},s);
  E('path',{d:spPath(ep.nom.map(p=>[X(p[0]),Y(p[1])])),fill:'none',stroke:C.ctrl,'stroke-width':1.4,'stroke-dasharray':'4 2.5'},s);
  E('path',{d:spPath(ep.ora.map(p=>[X(p[0]),Y(p[1])])),fill:'none',stroke:C.ink,'stroke-width':1.45},s);
  E('path',{d:spPath(ep.ref.map(p=>[X(p[0]),Y(p[1])])),fill:'none',stroke:CH15[1],'stroke-width':1.15,'stroke-dasharray':'2 2'},s);
  E('circle',{cx:X(ep.ora[0][0]),cy:Y(ep.ora[0][1]),r:3.2,fill:C.forest},s);
  const sho=ep.ora[ep.t_shock],shn=ep.nom[ep.t_shock];
  E('circle',{cx:X(shn[0]),cy:Y(shn[1]),r:3.5,fill:C.red,stroke:'#FCFBF8','stroke-width':.8},s);
  E('circle',{cx:X(sho[0]),cy:Y(sho[1]),r:3.5,fill:C.red,stroke:'#FCFBF8','stroke-width':.8},s);
  E('text',{x:x0,y:13,class:'k',text:'2D path (x,z): Oracle (black) vs Fixed PD (grey dash)'},s);
  E('text',{x:x0-5,y:y0+7,'text-anchor':'end',class:'m',text:f(zhi,1)},s);
  E('text',{x:x0-5,y:y1,'text-anchor':'end',class:'m',text:f(zlo,1)},s);
  E('text',{x:x0,y:149,class:'m',text:`x=${f(xlo,1)}`},s);E('text',{x:x1,y:149,'text-anchor':'end',class:'m',text:`${f(xhi,1)} m`},s);
  sub.textContent=`Oracle (knows true params) vs Fixed PD · dotted = ref · green = start · red = shock (step ${ep.t_shock*2})`;
 } else {
  const L=ep.nom.length,lo=Math.min(-0.08,...ep.ref,...ep.nom,...ep.ora)*1.15;
  const hi=Math.max(0.8,...ep.ref,...ep.nom,...ep.ora)*1.08;
  const X=t=>x0+(x1-x0)*t/(L-1),Y=v=>y1-(y1-y0)*(v-lo)/(hi-lo);
  E('rect',{x:x0,y:y0,width:x1-x0,height:y1-y0,fill:'none',stroke:C.rule,'stroke-width':.75},s);
  E('line',{x1:x0,x2:x1,y1:Y(0),y2:Y(0),stroke:C.ink,'stroke-width':1.4},s);
  E('line',{x1:X(ep.t_shock),x2:X(ep.t_shock),y1:y0,y2:y1,stroke:C.red,'stroke-width':1.2},s);
  E('text',{x:X(ep.t_shock)+4,y:y0+11,class:'m',style:'font-size:9.5px;fill:'+C.red,text:`fault ${(ep.t_shock*ep.dt).toFixed(1)} s`},s);
  E('path',{d:spPath(ep.ref.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:CH15[1],'stroke-width':1,'stroke-dasharray':'2 2'},s);
  E('path',{d:spPath(ep.nom.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.ctrl,'stroke-width':1.4,'stroke-dasharray':'4 2.5'},s);
  E('path',{d:spPath(ep.ora.map((v,t)=>[X(t),Y(v)])),fill:'none',stroke:C.ink,'stroke-width':1.45},s);
  E('text',{x:x0,y:13,class:'k',text:'Foot height z (m): Oracle (black) vs Fixed PD (grey dash)'},s);
  E('text',{x:x0-5,y:y0+7,'text-anchor':'end',class:'m',text:f(hi,2)},s);
  E('text',{x:x0-5,y:Y(0)+3,'text-anchor':'end',class:'m',text:'0'},s);
  E('text',{x:x0,y:149,class:'m',text:'0.0 s'},s);E('text',{x:x1,y:149,'text-anchor':'end',class:'m',text:`${f((L-1)*ep.dt,1)} s`},s);
  sub.textContent=`Oracle vs Fixed PD · dotted = ref · ground z=0 · ${ep.dt} s/step · no learned model shown`;
 }
}
function bitStrip(s,x,y,bits,cw,ch,col){
 bits.forEach((b,i)=>E('rect',{x:x+i*cw,y,width:cw-1.2,height:ch,fill:b?col:C.paper,stroke:C.rule,'stroke-width':.55},s));
}
function renderAR(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),cw=14,ch=11,rh=16,TEAL=CH15[2];
 E('text',{x:16,y:13,class:'k',text:'INPUT key (8-bit)'},s);E('text',{x:162,y:13,class:'k',text:'value (8-bit)'},s);
 E('text',{x:304,y:13,class:'k',text:'QUERY → TARGET'},s);
 ep.keys.forEach((k,i)=>{const y=22+i*rh,hi=i===ep.q_idx;
  if(hi)E('rect',{x:12,y:y-2,width:266,height:ch+4,fill:C.tint,stroke:TEAL,'stroke-width':.95},s);
  bitStrip(s,16,y,k,cw,ch,hi?TEAL:C.ink);
  E('text',{x:144,y:y+9,'text-anchor':'middle',class:'m',text:'→'},s);
  bitStrip(s,162,y,ep.vals[i],cw,ch,hi?C.forest:C.gr)});
 E('text',{x:304,y:40,class:'m',style:'fill:'+TEAL,text:'QUERY k'},s);bitStrip(s,304,46,ep.q_key,12,12,TEAL);
 E('text',{x:304,y:82,class:'m',style:'fill:'+C.forest,text:'TARGET v'},s);bitStrip(s,304,88,ep.target,12,12,C.forest);
 E('text',{x:304,y:122,class:'m',style:'fill:'+C.ink,text:`match: row #${ep.q_idx+1}`},s);
 E('text',{x:16,y:149,class:'m',style:'font-size:9.5px',text:'■ = 1 · □ = 0'},s);
 sub.textContent=`6 key-value pairs · QUERY k matches row #${ep.q_idx+1} → TARGET v (${ep.target.join('')}) · task data only`;
}
function renderMultiHop(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),cw=9.5,ch=11,rh=18,TEAL=CH15[2];
 E('text',{x:10,y:13,class:'k',text:'Hop 1: INPUT k₁ → k₂'},s);E('text',{x:226,y:13,class:'k',text:'Hop 2: k₂ → TARGET v'},s);
 ep.k1.forEach((k,i)=>{const y=22+i*rh,hi=i===ep.idx1;
  if(hi)E('rect',{x:7,y:y-2,width:176,height:ch+4,fill:C.tint,stroke:TEAL,'stroke-width':.95},s);
  bitStrip(s,10,y,k,cw,ch,hi?TEAL:C.ink);
  E('text',{x:95,y:y+9,'text-anchor':'middle',class:'m',text:'→'},s);
  bitStrip(s,104,y,ep.k2[i],cw,ch,hi?TEAL:C.gr)});
 ep.k2_shuf.forEach((k,i)=>{const y=22+i*rh,hi=i===ep.idx2;
  if(hi)E('rect',{x:223,y:y-2,width:180,height:ch+4,fill:C.tint,stroke:C.forest,'stroke-width':.95},s);
  bitStrip(s,226,y,k,cw,ch,hi?TEAL:C.gr);
  E('text',{x:312,y:y+9,'text-anchor':'middle',class:'m',text:'→'},s);
  bitStrip(s,322,y,ep.vals[i],cw,ch,hi?C.forest:C.ink)});
 const y1=22+ep.idx1*rh+ch/2,y2=22+ep.idx2*rh+ch/2;
 E('path',{d:`M184 ${y1} C204 ${y1},204 ${y2},222 ${y2}`,fill:'none',stroke:TEAL,'stroke-width':1.8},s);
 E('circle',{cx:222,cy:y2,r:2.8,fill:TEAL},s);
 E('text',{x:10,y:149,class:'m',style:'font-size:9.5px',text:`■ = 1 · QUERY k₁: row #${ep.idx1+1} → TARGET row #${ep.idx2+1}`},s);
 sub.textContent=`2-hop chain: row #${ep.idx1+1} → k₂ → TARGET v at row #${ep.idx2+1} (${ep.target.join('')}) · task data only`;
}
function renderS5(host,sub,ep){
 const W=420,H=156,s=svg(host,W,H),seq=[ep.h0,...ep.states],T=seq.length-1,TEAL=CH15[2];
 const x0=44,x1=394,y0=26,y1=128,X=t=>x0+(x1-x0)*t/T,Y=slot=>y0+(y1-y0)*slot/4;
 E('text',{x:x0,y:13,class:'k',text:'INPUT: h₀ + swaps → TARGET: h₁…h₈'},s);
 for(let slot=0;slot<5;slot++)E('text',{x:x0-8,y:Y(slot)+3,'text-anchor':'end',class:'m',style:'font-size:9px',text:`slot ${slot+1}`},s);
 for(let t=0;t<=T;t++){E('line',{x1:X(t),x2:X(t),y1:y0-4,y2:y1+4,stroke:C.rule,'stroke-width':.6},s);
  E('text',{x:X(t),y:149,'text-anchor':'middle',class:'m',text:t===0?'h₀':'t'+t},s)}
 for(const item of [1,2,3,4,0]){const hi=item===0,col=hi?TEAL:C.ctrl;
  const slots=seq.map(st=>st.indexOf(item));
  let d=`M${X(0).toFixed(1)} ${Y(slots[0]).toFixed(1)}`;
  for(let t=0;t<T;t++){const xa=X(t),xb=X(t+1),xm=(xa+xb)/2,ya=Y(slots[t]),yb=Y(slots[t+1]);
   d+=` C${xm.toFixed(1)} ${ya.toFixed(1)},${xm.toFixed(1)} ${yb.toFixed(1)},${xb.toFixed(1)} ${yb.toFixed(1)}`}
  E('path',{d,fill:'none',stroke:col,'stroke-width':hi?2.3:1.35,opacity:hi?1:.75},s);
  E('circle',{cx:X(0),cy:Y(slots[0]),r:hi?3.4:2.4,fill:col},s);
  E('circle',{cx:X(T),cy:Y(slots[T]),r:hi?3.4:2.4,fill:col},s);
  E('text',{x:x1+8,y:Y(slots[T])+3,class:'m',style:'font-size:9.5px;fill:'+(hi?TEAL:C.gr),text:String(item)},s)}
 sub.textContent=`INPUT h₀=[${ep.h0.join(',')}] → TARGET h₈=[${ep.states[T-1].join(',')}] · strand 0 highlighted in teal · task data only`;
}
function renderExp15C(host,sub,ep){
 const NAMES=[['assoc_copy','Assoc Copy'],['sub_cipher','Sub Cipher'],['two_hop_syllogism','2-Hop Syllogism'],
  ['in_context_contradiction','Contradiction'],['von_neumann_rom','Von Neumann ROM']];
 const g=document.createElement('div');g.className='prompt-grid';
 NAMES.forEach(([k,lbl])=>{const it=ep[k],box=document.createElement('div');box.className='prompt-box';
  const hd=document.createElement('div');hd.className='prompt-lbl';
  hd.innerHTML=`<span>${lbl}</span><span class="prompt-tgt">TARGET → ${it.target}</span>`;
  const bd=document.createElement('div');bd.textContent=it.prompt;
  box.appendChild(hd);box.appendChild(bd);g.appendChild(box)});
 host.innerHTML='';host.appendChild(g);
 sub.textContent='4 in-context rule families + 1 stored-fact ROM (single-token target) · task data only';
}
function plate15(){
 const host=$('#p15');host.innerHTML='';
 const list=D.specimens.specimens.filter(sp=>P15.g==='all'||sp.group===P15.g);
 list.forEach(spec=>{const ep=spec.episodes[P15.ep],card=document.createElement('div');
  const [bTxt,bCls]=p15Badge(spec);
  card.className='spec-card'+(spec.id==='exp15c'?' wide':'');
  card.innerHTML=`<div class="spec-head"><span class="spec-left"><span class="spec-code">${spec.code}</span><span class="spec-title">${spec.title}</span></span><span class="spec-badge ${bCls}">${bTxt}</span></div><p class="spec-desc">${P15_DESC[spec.id]||''}</p><div class="spec-viz"></div><div class="spec-sub"></div>`;
  host.appendChild(card);
  const viz=card.querySelector('.spec-viz'),sub=card.querySelector('.spec-sub');
  if(spec.group==='regression')renderRegression(viz,sub,spec,ep);
  else if(spec.group==='dynamics')renderDynamics(viz,sub,spec,ep);
  else if(spec.id==='p1')renderP1(viz,sub,ep);
  else if(spec.id==='p2')renderP2(viz,sub,ep);
  else if(spec.id==='p3')renderP3(viz,sub,ep);
  else if(spec.id==='ks_pde')renderKS(viz,sub,ep);
  else if(spec.id==='ecg')renderECG(viz,sub,ep);
  else if(spec.id==='t1_billiards')renderBilliards(viz,sub,ep);
  else if(spec.id==='t2_stick_slip')renderStickSlip(viz,sub,ep);
  else if(spec.group==='robotics')renderRobotics(viz,sub,spec,ep);
  else if(spec.id==='ar')renderAR(viz,sub,ep);
  else if(spec.id==='multihop')renderMultiHop(viz,sub,ep);
  else if(spec.id==='s5')renderS5(viz,sub,ep);
  else if(spec.id==='exp15c')renderExp15C(viz,sub,ep);
 });
 $('#r15').textContent=`Showing ${list.length} of ${D.specimens.specimens.length} tasks  ·  Example ${P15.ep+1}  ·  Black = Ground Truth · Blue = Qwen3-30B 0%-MLP · Grey = Baseline · Red = Shock/impact/corner ONLY`;
}
{const h=$('#c15');
 tabs(h,'group',D.specimens.groups,()=>P15.g,v=>{P15.g=v;plate15()});
 tabs(h,'example',D.specimens.seeds.map((_,i)=>[i,`Example ${i+1}`]),()=>P15.ep,v=>{P15.ep=v;plate15()});
}
plate15();

/* ---------- XV: Genesis & Rigid Rotation ---------- */
const P15G={t:'c1a',m:'proc'};
function plate15ga(){
 const G=D.gen15,W=900,H=290,l=56,r=210,tp=24,bt=44,s=svg($('#p15ga'),W,H),x1=W-r;
 if(P15G.t==='beta'){
  const bs=G.beta.betas,lx=Math.log(bs[0]),hx=Math.log(bs[bs.length-1]),X=v=>l+(x1-l)*(Math.log(v)-lx)/(hx-lx);
  const Y=v=>H-bt-(H-bt-tp)*v/0.75;
  E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
  [0,0.25,0.5,0.75].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
  E('text',{x:l,y:12,text:'Error at L=64 vs inverse attention temperature β (log)'},s);
  [0.01,0.1,0.5,1,2,10,30].forEach(v=>E('text',{x:X(v),y:H-bt+18,'text-anchor':'middle',class:'m',text:v},s));
  E('text',{x:x1,y:H-6,'text-anchor':'end',text:'inverse temperature β (sharpness)'},s);
  const ends=[];
  [['c1a','Regression (C1a)',C.blue,2,''],['c2','Dynamics (C2)',C.forest,1.75,'5 3'],['1a','1-Hop Recall (1A)',C.ink,1.25,'2 2']].forEach(([k,name,col,w,da])=>{
   const pts=bs.map((b,i)=>[b,G.beta.tasks[k][i]]);
   eline(s,X,Y,pts,col,w,da,true);
   ends.push({y:Y(pts[pts.length-1][1]),t:`${name}  ${f(pts[pts.length-1][1])}`,col});
  });
  elabels(s,ends,x1+12,H-bt);
  const cr=E('line',{y1:tp,y2:H-bt,stroke:C.ink,'stroke-width':.5,opacity:0},s);
  const ov=E('rect',{x:l,y:tp,width:x1-l,height:H-bt-tp,fill:'transparent'},s);
  ov.onmousemove=ev=>{const p=s.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;const u=p.matrixTransform(s.getScreenCTM().inverse());
   const bi=bs.reduce((best,b,i)=>Math.abs(X(b)-u.x)<Math.abs(X(bs[best])-u.x)?i:best,0);
   cr.setAttribute('x1',X(bs[bi]));cr.setAttribute('x2',X(bs[bi]));cr.setAttribute('opacity',1);
   $('#r15ga').textContent=`β=${bs[bi]}   C1a ${f(G.beta.tasks.c1a[bi])}   C2 ${f(G.beta.tasks.c2[bi])}   1A ${f(G.beta.tasks['1a'][bi])}`};
  ov.onmouseleave=()=>{cr.setAttribute('opacity',0);$('#r15ga').textContent=''};
  return;
 }
 const xs=G.toks,X=logx(xs,l,x1),isOrd=P15G.t==='order';
 const top=isOrd?1.05:1.25,Y=v=>H-bt-(H-bt-tp)*Math.min(v,top)/top;
 E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
 [0,0.5,1].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:v===1&&!isOrd?C.ink:C.rule,'stroke-width':v===1&&!isOrd?.75:.5,'stroke-dasharray':v===1&&!isOrd?'4 3':''},s);
  E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 E('text',{x:l,y:12,text:isOrd?'Circuit order parameters (induction & what the head copies)':'MSE, second half, L=64 (1.0 = guess zero; lower is better)'},s);
 xs.forEach(v=>{if([0,1,10,30,100,300,1000].includes(v))E('text',{x:X(v),y:H-bt+18,'text-anchor':'middle',class:'m',text:v===0?'0':v===1000?'1B':v+'M'},s)});
 E('text',{x:x1,y:H-6,'text-anchor':'end',text:'pretraining tokens (log; 0 = random init)'},s);
 const ends=[];
 if(isOrd){
  [['english','English induction',C.blue,2,'',G.order.english.ind],
   ['english_ov','what the head copies',C.blue,1.25,'4 3',G.order.english.ov],
   ['proteins','Proteins induction',C.forest,1.75,'5 3',G.order.proteins.ind],
   ['integers','Mixed Integers ind',C.ctrl,1.25,'2 2',G.order.integers.ind]].forEach(([k,name,col,w,da,arr])=>{
   eline(s,X,Y,xs.map((v,i)=>[v,arr[i]]),col,w,da,k==='english'||k==='proteins');
   ends.push({y:Y(arr[arr.length-1]),t:`${name}  ${f(arr[arr.length-1])}`,col});
  });
 }else{
  const fv=G.fv2[P15G.t];
  E('line',{x1:l,x2:x1,y1:Y(fv),y2:Y(fv),stroke:C.ink,'stroke-width':1,'stroke-dasharray':'2 3'},s);
  ends.push({y:Y(fv),t:`Feynman v2 (0-train)  ${f(fv)}`,col:C.ink});
  [['english','English 25M',C.blue,2,''],['proteins','Proteins 25M',C.forest,1.75,'5 3'],['integers','Mixed Integers (null)',C.ctrl,1.25,'2 2']].forEach(([dom,name,col,w,da])=>{
   const arr=G.curves[P15G.t][dom];
   eline(s,X,Y,xs.map((v,i)=>[v,Math.min(arr[i],top)]),col,w,da,dom!=='integers');
   ends.push({y:Y(Math.min(arr[arr.length-1],top)),t:`${name}  ${f(arr[arr.length-1])}`,col});
  });
  if(P15G.t==='c1a'){
   const py=Y(G.prot_unlock.b8);
   E('circle',{cx:X(1000),cy:py,r:4.5,fill:C.forest,stroke:'#F7F5F0','stroke-width':1.2},s);
   ends.push({y:py,t:`Proteins (attn 8×)  ${f(G.prot_unlock.b8)}`,col:C.forest});
  }
 }
 elabels(s,ends,x1+12,H-bt);
 const cr=E('line',{y1:tp,y2:H-bt,stroke:C.ink,'stroke-width':.5,opacity:0},s);
 const ov=E('rect',{x:l,y:tp,width:x1-l,height:H-bt-tp,fill:'transparent'},s);
 ov.onmousemove=ev=>{const p=s.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;const u=p.matrixTransform(s.getScreenCTM().inverse());
  const idx=xs.reduce((best,v,i)=>Math.abs(X(v)-u.x)<Math.abs(X(xs[best])-u.x)?i:best,0);
  cr.setAttribute('x1',X(xs[idx]));cr.setAttribute('x2',X(xs[idx]));cr.setAttribute('opacity',1);
  if(isOrd)$('#r15ga').textContent=`${G.steps[idx]}   English ind ${f(G.order.english.ind[idx])} (copying ${f(G.order.english.ov[idx])})   Proteins ind ${f(G.order.proteins.ind[idx])}   Integers ind ${f(G.order.integers.ind[idx])}`;
  else $('#r15ga').textContent=`${G.steps[idx]}   English ${f(G.curves[P15G.t].english[idx])}   Proteins ${f(G.curves[P15G.t].proteins[idx])}   Integers ${f(G.curves[P15G.t].integers[idx])}   Feynman v2 ${f(G.fv2[P15G.t])}`};
 ov.onmouseleave=()=>{cr.setAttribute('opacity',0);$('#r15ga').textContent=''};
}
function plate15gb(){
 const G=D.gen15,mode=P15G.m,W=900,H=276,s=svg($('#p15gb'),W,H);
 const pos={
  english_1000M:[266,64,'middle',0,-22],
  qwen3_30b:[392,126,'start',12,4],
  pythia_410m:[344,236,'start',12,4],
  feynman_v2:[188,236,'end',-12,4],
  proteins_1000M:[140,126,'end',-12,4],
  musicgen_medium:[532,148,'middle',0,22],
 };
 E('text',{x:0,y:12,class:'k',text:mode==='proc'?'Rotation-Only Cross-Domain Graph (no stretching, C1a, L=64)':'Linear Ridge Map Cross-Domain Graph (C1a, L=64)'},s);
 E('text',{x:0,y:26,style:'font-size:10px',text:'thick blue = both ways · thin blue = one way · dashed grey = fail/null'},s);
 G.edges.forEach(e=>{
  const pa=pos[e.a],pb=pos[e.b],da=e.ab[mode],db=e.ba[mode],pass=da.ok||db.ok,both=da.ok&&db.ok;
  if(!pass&&(e.a==='musicgen_medium'||e.b==='musicgen_medium')){
   E('line',{x1:pa[0],y1:pa[1],x2:pb[0],y2:pb[1],stroke:C.rule,'stroke-width':.75,'stroke-dasharray':'2 4'},s);
  }else{
   E('line',{x1:pa[0],y1:pa[1],x2:pb[0],y2:pb[1],stroke:pass?C.blue:C.ctrl,'stroke-width':both?2.8:pass?1.15:1,'stroke-dasharray':pass?'':'4 3',opacity:pass?(both?.95:.75):.65},s);
  }
  const hit=E('line',{x1:pa[0],y1:pa[1],x2:pb[0],y2:pb[1],stroke:'transparent','stroke-width':11,style:'cursor:pointer'},s);
  const na=G.nodes.find(n=>n.id===e.a).name,nb=G.nodes.find(n=>n.id===e.b).name;
  hit.onmouseenter=()=>{$('#r15gb').textContent=
   `${na} → ${nb}: MSE ${f(da.mse)} (${f(da.z,1)} SDs better than shuffled, skip 1st/2nd ${f(da.b1)}/${f(da.b2)}, ${da.ok?'PASS':'FAIL'})  |  `+
   `${nb} → ${na}: MSE ${f(db.mse)} (${f(db.z,1)} SDs better than shuffled, skip 1st/2nd ${f(db.b1)}/${f(db.b2)}, ${db.ok?'PASS':'FAIL'})`};
 });
 G.nodes.forEach(n=>{
  const [x,y,anc,dx,dy]=pos[n.id],isM=n.id==='musicgen_medium';
  E('circle',{cx:x,cy:y,r:6.5,fill:isM?'#F7F5F0':C.blue,stroke:isM?C.ctrl:C.blue,'stroke-width':1.75},s);
  E('text',{x:x+dx,y:y+dy,'text-anchor':anc,class:'k',style:HALO+(isM?';fill:'+C.gr:''),text:n.name},s);
  E('text',{x:x+dx,y:y+dy+13,'text-anchor':anc,class:'m',style:'font-size:9.5px;fill:'+C.gr,text:n.sub},s);
 });
 const rx=620,rw=210,ry=58,rh=56;
 E('line',{x1:594,x2:594,y1:26,y2:H-18,stroke:C.rule,'stroke-width':.75},s);
 E('text',{x:rx,y:12,class:'k',text:'Weight-only circuit score (AUROC)'},s);
 E('text',{x:rx,y:28,style:'font-size:10px',text:'predicting transfer from weights alone (n=56)'},s);
 G.auroc.forEach((a,i)=>{
  const y=ry+i*rh,col=a.kind==='blue'?C.blue:a.kind==='ink'?C.ink:C.ctrl;
  E('text',{x:rx,y:y,class:'k',text:a.label},s);
  E('rect',{x:rx,y:y+8,width:rw,height:12,fill:C.tint},s);
  E('rect',{x:rx,y:y+8,width:rw*a.v,height:12,fill:col},s);
  E('text',{x:rx+rw+8,y:y+18,class:'m k',style:a.kind==='blue'?'font-weight:600;fill:'+C.blue:'',text:f(a.v)},s);
 });
 E('text',{x:rx,y:H-12,class:'m',style:'font-size:9.5px',text:'0.50 = chance · 1.00 = perfect separation'},s);
 s.onmouseleave=()=>{$('#r15gb').textContent=''};
}
tabs($('#c15g'),'panel a',[['c1a','Regression (C1a)'],['c2','Dynamics (C2)'],['p2','Physics (P2)'],['order','Induction & copying'],['beta','Temp β Curve']],()=>P15G.t,v=>{P15G.t=v;plate15ga()});
tabs($('#c15gb'),'panel b map',[['proc','Rotation only (no stretching)'],['ridge','Linear Ridge']],()=>P15G.m,v=>{P15G.m=v;plate15gb()});
plate15ga();plate15gb();

/* ---------- XVI: Temperature & Positional Symmetry ---------- */
const P16={b:'twins'};
function plate16a(){
 const P=D.temp16.pythia,W=900,H=276,l=56,r=196,tp=34,bt=46,s=svg($('#p16a'),W,H),x1=W-r;
 const X=i=>l+34+(x1-l-68)*i/(P.length-1),Y=v=>H-bt-(H-bt-tp)*v/1.18;
 E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
 [0,0.25,0.5,0.75,1.0].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:v===1?C.ink:C.rule,'stroke-width':v===1?.75:.5,'stroke-dasharray':v===1?'4 3':''},s);
  E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
 E('text',{x:l,y:12,class:'k',text:'Pythia 70M → 12B Revival at 300B tokens (C1a MSE at L=64; lower is better)'},s);
 const avgRs=P.reduce((a,p)=>a+p.rs,0)/P.length;
 E('line',{x1:l,x2:x1,y1:Y(avgRs),y2:Y(avgRs),stroke:C.ctrl,'stroke-width':1,'stroke-dasharray':'3 3'},s);
 E('text',{x:x1+12,y:Y(avgRs)+4,style:'fill:'+C.gr,text:`Shuffled ~${f(avgRs,2)}`},s);
 [[tp+58,C.red,'o','300B Unheated (mid50)'],[tp+80,C.blue,'o','300B Circuit slice (β=1)'],[tp+102,C.blue,'f','300B Heated (β=0.25–0.5)'],[tp+124,C.ink,'d','Best early checkpoint']].forEach(([y,col,k,txt])=>{
  if(k==='d')E('path',{d:`M${x1+16} ${y-4.5} L${x1+20.5} ${y} L${x1+16} ${y+4.5} L${x1+11.5} ${y}Z`,fill:'none',stroke:col,'stroke-width':1.4},s);
  else E('circle',{cx:x1+16,cy:y,r:4,fill:k==='o'?'#F7F5F0':col,stroke:col,'stroke-width':1.5},s);
  E('text',{x:x1+26,y:y+4,style:'fill:'+col,text:txt},s);
 });
 P.forEach((p,i)=>{
  const x=X(i);
  E('line',{x1:x,x2:x,y1:Y(p.unheated),y2:Y(p.heated)+6,stroke:C.blue,'stroke-width':1.75},s);
  E('path',{d:`M${x-3.5} ${Y(p.heated)+9} L${x} ${Y(p.heated)+3} L${x+3.5} ${Y(p.heated)+9}Z`,fill:C.blue},s);
  E('circle',{cx:x,cy:Y(p.unheated),r:4.5,fill:'#F7F5F0',stroke:C.red,'stroke-width':1.6},s);
  E('circle',{cx:x,cy:Y(p.circuit),r:4.2,fill:'#F7F5F0',stroke:C.blue,'stroke-width':1.6},s);
  E('path',{d:`M${x} ${Y(p.peak)-4.5} L${x+4.5} ${Y(p.peak)} L${x} ${Y(p.peak)+4.5} L${x-4.5} ${Y(p.peak)}Z`,fill:'#F7F5F0',stroke:C.ink,'stroke-width':1.3},s);
  E('circle',{cx:x,cy:Y(p.heated),r:4.8,fill:C.blue},s);
  E('text',{x,y:Y(p.heated)+17,'text-anchor':'middle',class:'m k',style:HALO+';font-size:10px;fill:'+C.blue,text:f(p.heated)},s);
  E('text',{x,y:Y(p.unheated)-8,'text-anchor':'middle',class:'m',style:HALO+';font-size:10px;fill:'+C.red,text:f(p.unheated)},s);
  E('text',{x,y:H-bt+18,'text-anchor':'middle',class:'k',text:p.scale},s);
  E('text',{x,y:H-bt+32,'text-anchor':'middle',class:'m',style:'font-size:9.5px',text:`β=${p.beta}`},s);
  E('rect',{x:x-36,y:tp,width:72,height:H-bt-tp+34,fill:'transparent'},s).onmouseenter=()=>{$('#r16a').textContent=
   `Pythia-${p.scale}   Best early (${p.peak_tok}B): ${f(p.peak)}   300B mid50: ${f(p.unheated)}   Circuit slice (β=1, L${p.slice[0]}–${p.slice[1]}): ${f(p.circuit)} → Heated (β=${p.beta}): ${f(p.heated)}   Shuffled: ${f(p.rs)}`};
 });
 s.onmouseleave=()=>{$('#r16a').textContent=''};
}
function plate16b(){
 const T=D.temp16,W=900,s=svg($('#p16b'),W,P16.b==='depth'?265:P16.b==='llms'?255:210);
 if(P16.b==='twins'){
  const l=200,x1=710,rh=36,tp=36,X=v=>l+(x1-l)*Math.min(v,1.1)/1.1,yb=tp+4*rh-4;
  E('text',{x:l,y:14,class:'k',text:'Matched 12-Layer Twins (0% MLP, 2 seeds): C1a MSE at L=64'},s);
  E('text',{x:W,y:14,'text-anchor':'end',text:'Intact PPL'},s);
  E('line',{x1:X(1),x2:X(1),y1:22,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  [0,0.5,1].forEach(v=>E('text',{x:X(v),y:yb+18,'text-anchor':'middle',class:'m',text:v},s));
  T.twins.forEach((r,i)=>{
   const y=tp+i*rh+10,col=r.rel?C.blue:C.ctrl;
   E('text',{x:l-12,y:y+4,'text-anchor':'end',class:'k',text:r.label},s);
   E('rect',{x:l,y:y-7,width:X(r.c1a)-l,height:14,fill:col,opacity:r.rel?.9:.75},s);
   E('text',{x:X(r.c1a)+8,y:y+4,class:'m k',style:HALO,text:`${f(r.c1a)} ± ${f(r.c1a_sd,2)} (C2 ${f(r.c2)})`},s);
   E('text',{x:W,y:y+4,'text-anchor':'end',class:'m',text:f(r.ppl,1)},s);
   E('rect',{x:0,y:y-16,width:W,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r16b').textContent=
    `${r.label}   C1a ${f(r.c1a)} ± ${f(r.c1a_sd)}   C2 ${f(r.c2)}   P2-shuf ${f(r.p2)}   Intact PPL ${f(r.ppl,1)}`};
  });
 }else if(P16.b==='llms'){
  const l=175,x1=770,rh=28,tp=32,X=v=>l+(x1-l)*Math.min(v,1.15)/1.15,yb=tp+T.llms.length*rh-4;
  E('text',{x:l,y:14,class:'k',text:'Pretrained LLMs (0% MLP): Relative Position (ALiBi / RoPE) vs Absolute Position (Abs-PE)'},s);
  E('line',{x1:X(1),x2:X(1),y1:22,y2:yb,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'4 3'},s);
  [0,0.5,1].forEach(v=>E('text',{x:X(v),y:yb+18,'text-anchor':'middle',class:'m',text:v},s));
  T.llms.forEach((r,i)=>{
   const y=tp+i*rh+8,col=r.rel?C.blue:C.ctrl;
   E('text',{x:l-12,y:y+4,'text-anchor':'end',class:'k',text:`${r.label} (${r.pe})`},s);
   E('rect',{x:l,y:y-6,width:X(r.c1a)-l,height:12,fill:col,opacity:r.rel?.9:.75},s);
   E('circle',{cx:X(r.rs),cy:y,r:3.2,fill:'#F7F5F0',stroke:C.ctrl,'stroke-width':1.2},s);
   E('text',{x:Math.max(X(r.c1a),X(r.rs))+8,y:y+4,class:'m k',text:f(r.c1a)},s);
   E('rect',{x:0,y:y-12,width:W,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r16b').textContent=
    `${r.label} (${r.pe})   C1a L=64: ${f(r.c1a)}   Shuffled weights: ${f(r.rs)}`};
  });
 }else{
  const Dp=T.depth,l=56,x1=660,tp=30,bt=44,H=265,X=i=>l+(x1-l)*i/11,Y=v=>H-bt-(H-bt-tp)*v/0.7;
  E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
  [0,0.2,0.4,0.6].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:v},s)});
  E('text',{x:l,y:12,class:'k',text:'12-Layer Induction Head Depth Profile (MLPs intact): ALiBi peaks 5 layers earlier than RoPE'},s);
  for(let i=0;i<12;i++)E('text',{x:X(i),y:H-bt+18,'text-anchor':'middle',class:'m',text:'L'+i},s);
  const ends=[];
  [['alibi','ALiBi (peak L4)',C.blue,2.2,''],['rope','RoPE (peak L9)',C.forest,1.75,'5 3'],['abs_learned','Abs-PE',C.ctrl,1.2,'2 2'],['nope','NoPE',C.ctrl,1.2,'3 3']].forEach(([k,name,col,w,da])=>{
   const arr=Dp.curves[k];
   eline(s,X,Y,arr.map((v,i)=>[i,v]),col,w,da,k==='alibi'||k==='rope');
   ends.push({y:Y(arr[11]),t:name,col});
  });
  elabels(s,ends,x1+14,H-bt-58);
  E('rect',{x:x1+14,y:H-bt-44,width:222,height:42,fill:C.tint,stroke:C.rule},s);
  E('text',{x:x1+22,y:H-bt-28,class:'k',style:'font-size:10px',text:'Depth-matched rotation stitch:'},s);
  E('text',{x:x1+22,y:H-bt-12,class:'m',style:'font-size:10px;fill:'+C.blue,text:`ALiBi(L3) ↔ RoPE(L7): ${f(Dp.stitch.a2r)} / ${f(Dp.stitch.r2a)}`},s);
 }
 s.onmouseleave=()=>{$('#r16b').textContent=''};
}
tabs($('#c16b'),'position scheme',[['twins','Matched Twins (0% MLP)'],['llms','Pretrained LLMs'],['depth','12-Layer Induction Depth']],()=>P16.b,v=>{P16.b=v;plate16b()});
plate16a();plate16b();

/* ---------- XVII: Smooth vs. Sharp & 288 MB Coprocessor ---------- */
const P17={w:'ecg'};
function plate17a(){
 const Q=D.coproc17,W=900,H=276,s=svg($('#p17a'),W,H);
 const lx0=180,lx1=448,X=v=>lx0+(lx1-lx0)*Math.min(v,0.25)/0.25;
 E('text',{x:0,y:12,class:'k',text:'A. Smooth vs. Sharp Impacts (MSE, L=64)'},s);
 E('text',{x:0,y:26,style:'font-size:10px',text:'hollow blue: Attn-Only · solid blue: +Sparse Gate · grey: Shuffled'},s);
 Q.tasks.forEach((t,i)=>{
  const y=56+i*48;
  E('text',{x:lx0-10,y:y+4,'text-anchor':'end',class:'k',text:t.label},s);
  E('line',{x1:lx0,x2:lx1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('line',{x1:lx0,x2:X(t.rs),y1:y+12,y2:y+12,stroke:C.ctrl,'stroke-width':4},s);
  E('line',{x1:lx0,x2:X(t.attn),y1:y,y2:y,stroke:C.blue,'stroke-width':1.5,'stroke-dasharray':'3 2'},s);
  E('circle',{cx:X(t.attn),cy:y,r:4,fill:'#F7F5F0',stroke:C.blue,'stroke-width':1.5},s);
  E('rect',{x:lx0,y:y-12,width:Math.max(2,X(t.gate)-lx0),height:7,fill:C.blue},s);
  E('text',{x:X(t.gate)+6,y:y-6,class:'m k',style:'font-size:9.5px;fill:'+C.blue,text:`+Gate ${f(t.gate)}`},s);
  E('text',{x:X(t.attn)+7,y:y+7,class:'m',style:'font-size:9.5px',text:`Attn ${f(t.attn)}`},s);
  E('rect',{x:0,y:y-18,width:470,height:42,fill:'transparent'},s).onmouseenter=()=>{$('#r17a').textContent=
   `${t.label}   Attn-Only ${f(t.attn)}   +Sparse Gate ${f(t.gate)}   Shuffled +Gate ${f(t.rs)}`};
 });
 [0,0.1,0.2].forEach(v=>E('text',{x:X(v),y:202,'text-anchor':'middle',class:'m',text:v},s));
 E('rect',{x:0,y:222,width:458,height:38,fill:C.tint,stroke:C.rule},s);
 E('text',{x:10,y:237,class:'k',style:'font-size:10.5px',text:'Looped Depth (0% MLP, passes through the slice 1 → 2 → 4):'},s);
 E('text',{x:10,y:252,class:'m',style:'font-size:10px;fill:'+C.blue,text:`C1a: ${Q.loop.c1a.map(v=>f(v)).join(' → ')}   ·   Lorenz P2: ${Q.loop.p2.map(v=>f(v)).join(' → ')}`},s);
 const rx0=542,rx1=885,ry0=46,ry1=208;
 E('line',{x1:492,x2:492,y1:16,y2:H-16,stroke:C.rule,'stroke-width':.75},s);
 E('text',{x:rx0,y:12,class:'k',text:'B. Sparse Gate Selectivity (Impact / Smooth, log)'},s);
 E('text',{x:rx0,y:26,style:'font-size:10px',text:'Layer 3 fires 30,945× stronger at wall impacts; P2 self-zeros'},s);
 const LX=i=>rx0+22+(rx1-rx0-44)*i/7,LY=v=>ry1-(ry1-ry0)*(Math.log10(Math.max(0.5,v))-Math.log10(0.5))/(5-Math.log10(0.5));
 [1,10,100,1000,10000].forEach(v=>{
  E('line',{x1:rx0,x2:rx1,y1:LY(v),y2:LY(v),stroke:C.rule,'stroke-width':.5},s);
  E('text',{x:rx0-6,y:LY(v)+4,'text-anchor':'end',class:'m',style:'font-size:9.5px',text:v>=1000?(v/1000)+'k×':v+'×'},s);
 });
 Q.layers.forEach((q,i)=>{
  const x=LX(i),y=LY(q.ratio),hi=q.l===3;
  E('line',{x1:x,x2:x,y1:LY(1),y2:y,stroke:hi?C.red:C.blue,'stroke-width':hi?2.5:1.5},s);
  E('circle',{cx:x,cy:y,r:hi?5:3.5,fill:hi?C.red:C.blue},s);
  if(hi)E('text',{x:x+8,y:y+4,class:'m k',style:'font-weight:600;fill:'+C.red,text:'30,945×'},s);
  E('text',{x,y:ry1+16,'text-anchor':'middle',class:'m',text:'L'+q.l},s);
  E('rect',{x:x-18,y:ry0,width:36,height:ry1-ry0+20,fill:'transparent'},s).onmouseenter=()=>{$('#r17a').textContent=
   `Layer ${q.l}   Selectivity ${q.ratio.toFixed(1)}×   Impact gate ${q.disc.toExponential(2)}   Smooth gate ${q.smooth.toExponential(2)}`};
 });
 E('text',{x:rx0,y:252,class:'m',style:'font-size:10px;fill:'+C.forest,text:`Overall Billiards: ${Q.billiards_ratio.toFixed(1)}×   ·   Smooth P2 gate: ${Q.p2_gate.toExponential(1)}`},s);
 s.onmouseleave=()=>{$('#r17a').textContent=''};
}
function plate17b(){
 const Q=D.coproc17,w=Q.worlds[P17.w],W=900,l=296,x1=800,rh=30,tp=32,H=tp+w.rows.length*rh+30,s=svg($('#p17b'),W,H);
 const mx=Math.max(...w.rows.map(r=>r.v))*1.12,X=v=>l+(x1-l)*v/mx,yb=tp+w.rows.length*rh-4;
 E('text',{x:l,y:14,class:'k',text:`${w.title} — ${w.unit} (lower is better)`},s);
 E('line',{x1:l,x2:x1,y1:yb,y2:yb,stroke:C.rule},s);
 [0,mx/2,mx].map(v=>+v.toPrecision(2)).forEach(v=>E('text',{x:X(v),y:yb+16,'text-anchor':'middle',class:'m',text:v},s));
 const COL={blue:C.blue,blue2:'#5B7AA6',ink:C.ink,ctrl:C.ctrl,forest:C.forest,red:C.red};
 w.rows.forEach((r,i)=>{
  const y=tp+i*rh+8,col=COL[r.kind];
  E('text',{x:l-12,y:y+4,'text-anchor':'end',class:'k',style:r.kind==='blue'?'font-weight:600':'',text:r.name},s);
  E('rect',{x:l,y:y-6,width:Math.max(2,X(r.v)-l),height:12,fill:col},s);
  E('text',{x:X(r.v)+8,y:y+4,class:'m k',style:r.kind==='blue'?'font-weight:600;fill:'+C.blue:'',text:P17.w==='ks'?f(r.v,2):f(r.v)},s);
 });
 const t=Q.telem;
 $('#r17b').textContent=`288 MB Coprocessor Telemetry: ${t.mb.toFixed(1)} MB frozen weights  ·  ${t.vram.toFixed(1)} MB resident VRAM  ·  ${t.swap_us.toFixed(2)} µs hot-swap  ·  ${t.forget.toFixed(1)}% forgetting`;
}
tabs($('#c17b'),'288 mb coprocessor world',[['ecg','Clinical ECG'],['ks','Chaotic PDE'],['hopper','Hopping Robot']],()=>P17.w,v=>{P17.w=v;plate17b()});
plate17a();plate17b();

/* ---------- XVIII: Anatomy of a 30B MoE ---------- */
const P18={a:'carve',b:'nec'};
function plate18a(){
 const M=D.moe18,W=900,H=300,s=svg($('#p18a'),W,H);
 const rx=24,rw=852,ry=14,rh=24;
 const segs=[[0,4,'L0–3 Input',C.ink,'#EAE7DF'],[4,8,'L4–7 1d Mul',C.blue,'#E2E8F2'],[8,36,'L8–35 Stripped Cavity (0% MoE)',C.gr,'#F7F5F0'],[36,40,'L36–39 ALU',C.blue,'#D6E0EF'],[40,48,'L40–47 Trivia Shell',C.forest,'#E3EFE8']];
 segs.forEach(([a,b,lab,col,bg])=>{
  const x0=rx+rw*a/48,w=rw*(b-a)/48;
  E('rect',{x:x0,y:ry,width:w,height:rh,fill:bg,stroke:col,'stroke-width':1},s);
  E('text',{x:x0+w/2,y:ry+16,'text-anchor':'middle',class:'m',style:'font-size:9px;fill:'+col,text:lab},s);
 });
 const l=56,x1=715,tp=78,bt=42;
 if(P18.a==='carve'){
  const C1=M.carving,X=k=>l+(x1-l)*k/40,Y=v=>H-bt-(H-bt-tp)*v;
  E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
  [0,0.5,1].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:Math.round(v*100)+'%'},s)});
  E('text',{x:l,y:62,class:'k',text:'Symmetric Middle-Layer Carving (K=0..40 stripped MoE layers)'},s);
  C1.forEach(c=>E('text',{x:X(c.k),y:H-bt+18,'text-anchor':'middle',class:'m',text:`K=${c.k}`},s));
  E('text',{x:x1,y:H-6,'text-anchor':'end',text:'stripped middle MoE layers (out of 48)'},s);
  const ends=[];
  [['t2','Trivia 2-shot',C.blue,2.2,''],['t0','Trivia 0-shot',C.forest,1.75,'5 3'],['cloze','STEM Cloze',C.ink,1.4,''],['mcq','STEM MCQ',C.ink,1.4,'3 3']].forEach(([k,name,col,w,da])=>{
   eline(s,X,Y,C1.map(c=>[c.k,c[k]]),col,w,da,true);
   ends.push({y:Y(C1[C1.length-1][k]),t:`${name}  ${pct(C1[C1.length-1][k])}`,col});
  });
  elabels(s,ends,x1+12,H-bt);
  C1.forEach(c=>E('rect',{x:X(c.k)-24,y:tp,width:48,height:H-bt-tp,fill:'transparent'},s).onmouseenter=()=>{$('#r18a').textContent=
   `K=${c.k} stripped (${c.gb.toFixed(1)} GB BF16)   Trivia 2-shot ${pct(c.t2)}   Trivia 0-shot ${pct(c.t0)}   STEM Cloze ${pct(c.cloze)}   STEM MCQ ${pct(c.mcq)}`});
 }else if(P18.a==='lens'){
  const LL=M.logit_lens,X=i=>l+(x1-l)*i/47,Y=v=>H-bt-(H-bt-tp)*v;
  E('rect',{x:X(40),y:tp,width:X(47)-X(40),height:H-bt-tp,fill:C.tint},s);
  E('text',{x:(X(40)+X(47))/2,y:tp+14,'text-anchor':'middle',class:'m',style:'font-size:9.5px',text:'L40–47'},s);
  E('line',{x1:l,x2:x1,y1:H-bt,y2:H-bt,stroke:C.rule},s);
  [0,0.5,1].forEach(v=>{E('line',{x1:l,x2:x1,y1:Y(v),y2:Y(v),stroke:C.rule,'stroke-width':.5},s);E('text',{x:l-8,y:Y(v)+4,'text-anchor':'end',class:'m',text:Math.round(v*100)+'%'},s)});
  E('text',{x:l,y:62,class:'k',text:'48-Layer Logit Lens: Trivia ignites inside the final L40–47 shell'},s);
  [0,8,16,24,32,40,47].forEach(i=>E('text',{x:X(i),y:H-bt+18,'text-anchor':'middle',class:'m',text:'L'+i},s));
  const ends=[];
  [['intact_K0','Intact (K=0)',C.ink,1.6,''],['sym_K32','Symmetric K=32',C.blue,2.2,''],['asym_L4_39','Asym L4–39',C.forest,1.4,'5 3'],['asym_L8_43','Asym L8–43 (shell cut)',C.red,1.5,'3 2']].forEach(([k,name,col,w,da])=>{
   const arr=LL[k];eline(s,X,Y,arr.map((v,i)=>[i,v]),col,w,da,false);
   ends.push({y:Y(arr[47]),t:`${name}  ${pct(arr[47])}`,col});
  });
  elabels(s,ends,x1+12,H-bt);
 }else{
  const EN=M.engram,ex0=220,ex1=680,X=v=>ex0+(ex1-ex0)*Math.min(v,3.2)/3.2;
  E('text',{x:ex0,y:68,class:'k',text:'Separate 12-layer toy models: lookup-table memory, all MLPs removed'},s);
  EN.forEach((e,i)=>{
   const y=110+i*52,col=e.kind==='blue'?C.blue:e.kind==='ink'?C.ink:C.ctrl;
   E('text',{x:ex0-12,y:y+4,'text-anchor':'end',class:'k',text:e.label},s);
   E('rect',{x:ex0,y:y-8,width:X(e.ratio)-ex0,height:16,fill:col},s);
   E('text',{x:X(e.ratio)+8,y:y+4,class:'m k',style:e.kind==='blue'?'font-weight:600;fill:'+C.blue:'',text:`${e.ratio.toFixed(2)}× (PPL ${Math.round(e.attn_ppl)}→${Math.round(e.eng_ppl)})`},s);
  });
  E('line',{x1:X(1),x2:X(1),y1:84,y2:250,stroke:C.ink,'stroke-width':.75,'stroke-dasharray':'3 3'},s);
  E('text',{x:X(1),y:266,'text-anchor':'middle',class:'m',text:'1.0× (no gain)'},s);
 }
 s.onmouseleave=()=>{$('#r18a').textContent=''};
}
function plate18b(){
 const rows=D.moe18.alu[P18.b],W=900,l=268,rh=34,tp=36,H=tp+rows.length*rh+24,s=svg($('#p18b'),W,H);
 const ax0=l,ax1=540,px0=620,px1=845;
 const XA=v=>ax0+(ax1-ax0)*v,XP=v=>px0+(px1-px0)*Math.min(v,36)/36;
 E('text',{x:ax0,y:14,class:'k',text:'Multi-Digit Addition Acc (higher = better)'},s);
 E('text',{x:px0,y:14,class:'k',text:'WikiText-2 perplexity (fluency, lower = better)'},s);
 const COL={blue:C.blue,red:C.red,ink:C.ink,ctrl:C.ctrl,forest:C.forest};
 rows.forEach((r,i)=>{
  const y=tp+i*rh+8,col=COL[r.kind];
  E('text',{x:l-12,y:y+4,'text-anchor':'end',class:'k',style:(r.kind==='blue'||r.kind==='red')?'font-weight:600':'',text:r.name},s);
  E('rect',{x:ax0,y:y-7,width:Math.max(2,XA(r.acc)-ax0),height:14,fill:col},s);
  E('text',{x:XA(r.acc)+7,y:y+4,class:'m k',text:pct(r.acc)},s);
  E('rect',{x:px0,y:y-7,width:Math.max(2,XP(r.ppl)-px0),height:14,fill:r.ppl>21.5?C.red:C.ctrl,opacity:.8},s);
  E('text',{x:XP(r.ppl)+7,y:y+4,class:'m',text:r.ppl.toFixed(1)},s);
 });
 $('#r18b').textContent='Orthogonal 2×2 Surgery on 64 / 6,144 experts (1.04%, 16/layer × 4 layers, 604 MB): ALU experts control addition (99% ↔ 25%, 0% → 97%) without touching WikiText-2 perplexity; language experts control perplexity without touching addition.';
}
tabs($('#c18a'),'anatomy view',[['carve','Carving Curve K=0..40'],['lens','48-Layer Trivia Ignition'],['engram','Engram Shell Bypass']],()=>P18.a,v=>{P18.a=v;plate18a()});
tabs($('#c18b'),'1.04% alu surgery',[['nec','Necessity: Kill 64 (16/L × 4, K24 cavity)'],['suff','Sufficiency: Restore 64 on Stripped']],()=>P18.b,v=>{P18.b=v;plate18b()});
plate18a();plate18b();

/* ---------- XIX: The Modular Computer ---------- */
const P19={s:4};
function plate19a(){
 const M=D.mod19,st=M.states[P19.s],W=900,H=276,s=svg($('#p19a'),W,H);
 E('rect',{x:4,y:12,width:264,height:242,fill:'#FCFBF8',stroke:C.ink,'stroke-width':1},s);
 E('text',{x:16,y:32,class:'k',style:'font-weight:600',text:'Stripped Qwen3-30B Backbone'},s);
 E('text',{x:16,y:47,class:'m',style:'font-size:9.5px',text:'L0–7 & L40–47 shells · L8–39 cavity'},s);
 const slotDefs=[
  ['L28–31 · ALU_Sub (12 MB)',st.slots[0],C.blue,'PLUGGED'],
  ['L32–35 · ROM Slot (12 MB)',st.slots[1]!=='off',C.blue,st.slots[1]==='v2'?'ROM v2 (SWAPPED)':st.slots[1]==='v1'?'ROM v1':'EMPTY'],
  ['L36–39 · ALU_Add (12 MB)',st.slots[2],C.blue,'PLUGGED'],
 ];
 slotDefs.forEach(([lab,on,col,tag],i)=>{
  const y=64+i*48;
  E('rect',{x:16,y,width:240,height:38,fill:on?col:C.paper,stroke:on?col:C.ctrl,'stroke-width':1.2,'stroke-dasharray':on?'':'3 2'},s);
  E('text',{x:26,y:y+16,class:'m',style:`font-size:10px;fill:${on?'#FCFBF8':C.gr}`,text:lab},s);
  E('text',{x:26,y:y+31,class:'m',style:`font-size:9.5px;font-weight:600;fill:${on?'#FCFBF8':C.ctrl}`,text:on?tag:'EMPTY'},s);
 });
 E('rect',{x:16,y:216,width:240,height:22,fill:C.tint,stroke:C.rule},s);
 E('text',{x:136,y:231,'text-anchor':'middle',class:'m',style:'font-size:10px;fill:'+C.forest,text:`Unplugged max |Δlogit| = ${M.unplug_diff.toFixed(1)}`},s);
 const bx0=448,bx1=836,X=v=>bx0+(bx1-bx0)*v,rh=25,tp=30;
 E('text',{x:bx0,y:16,class:'k',text:`Live Evaluation — ${st.label}   (WikiText-2 PPL: ${st.ppl.toFixed(2)})`},s);
 const isSwapped=st.key==='cond4_triple_v2_hotswap';
 const bars=[
  ['Unseen Add (carry)',st.add,C.blue],
  ['Unseen Sub (borrow)',st.sub,C.blue],
  ['Direct ROM v2 unseen',st.rom_v2_unseen,C.blue],
  ['Hybrid v1 (Add)',st.hv1_a,C.ink],
  ['Hybrid v1 (Sub)',st.hv1_s,C.ink],
  ['Hybrid v2 (+ / −)',st.hv2,C.forest],
  ['Answers with old v1 fact',st.leak,isSwapped?C.red:C.ink],
  ['1d Multiplication',st.mul,C.gr],
  ['Native Trivia (2-shot)',st.trivia,C.gr],
 ];
 bars.forEach(([lab,v,col],i)=>{
  const y=tp+i*rh+8;
  E('text',{x:bx0-12,y:y+4,'text-anchor':'end',class:'k',text:lab},s);
  E('rect',{x:bx0,y:y-6,width:bx1-bx0,height:12,fill:C.tint},s);
  E('rect',{x:bx0,y:y-6,width:Math.max(0,X(v)-bx0),height:12,fill:col},s);
  E('text',{x:bx1+10,y:y+4,class:'m k',style:v>0&&col===C.red?'fill:'+C.red:'',text:pct(v)},s);
 });
 $('#r19a').textContent=`${st.label}   Direct ROM v2 unseen ${pct(st.rom_v2_unseen)}   Hybrid v1: Add ${pct(st.hv1_a)} / Sub ${pct(st.hv1_s)}   Hybrid v2: Add ${pct(st.hv2_a)} / Sub ${pct(st.hv2_s)}   Old v1 fact ${pct(st.leak)}   WT2 PPL ${st.ppl.toFixed(2)}`;
}
function plate19b(){
 const M=D.mod19,W=900,H=156,l=160,r=140,cw=(W-l-r)/7,rh=34,tp=36,s=svg($('#p19b'),W,H);
 E('text',{x:l,y:12,class:'k',text:'Hardware Isolation Matrix: Mean Cartridge Output ||Δh|| across 7 Domains'},s);
 E('text',{x:W,y:12,'text-anchor':'end',text:'vs. next-highest'},s);
 M.tomo_cols.forEach((c,j)=>E('text',{x:l+j*cw+cw/2,y:28,'text-anchor':'middle',class:'m',style:'font-size:10px',text:c},s));
 M.tomo_rows.forEach((row,i)=>{
  const y=tp+i*rh,mx=Math.max(...row.vals);
  E('text',{x:l-10,y:y+rh/2+4,'text-anchor':'end',class:'k',text:row.label},s);
  row.vals.forEach((v,j)=>{
   const norm=Math.max(0,Math.min(1,(Math.log10(Math.max(v,1e-4))+4)/(Math.log10(mx)+4)));
   const isMax=v===mx;
   const fill=isMax?C.blue:`rgba(27,59,111,${(norm*0.28).toFixed(2)})`;
   E('rect',{x:l+j*cw+1,y:y+1,width:cw-2,height:rh-2,fill,stroke:C.rule,'stroke-width':.5},s);
   E('text',{x:l+j*cw+cw/2,y:y+rh/2+4,'text-anchor':'middle',class:'m',style:`font-size:10px;fill:${isMax?'#FCFBF8':C.ink}`,text:v>=0.01?f(v,3):f(v,4)},s);
  });
  E('text',{x:W,y:y+rh/2+4,'text-anchor':'end',class:'m k',style:'font-weight:600;fill:'+C.blue,text:row.ratio>=20?`${Math.round(row.ratio)}×`:`${row.ratio.toFixed(1)}×`},s);
 });
 $('#r19b').textContent='Each 12 MB cartridge activates strongest on its target domain (diagonal dark blue) and is 8–49× weaker on the next-highest off-target domain.';
}
tabs($('#c19'),'motherboard state',D.mod19.states.map((s,i)=>[i,s.label]),()=>P19.s,v=>{P19.s=v;plate19a()});
plate19a();plate19b();

/* ---------- XX: Zero-Shot Robotics Teleportation ---------- */
const P20={env:'quad2d',pair:'q2l',ep:0,t:120,raf:0};
let draw20=()=>{};
function plate20a(){
 const T=D.tele20,env=P20.env,W=900,l=205,x1=820,rh=34,tp=46,H=tp+T.pairs.length*rh+30,s=svg($('#p20a'),W,H);
 const cap=env==='quad2d'?2.4:2.2,X=v=>l+(x1-l)*Math.min(v,cap)/cap,yb=tp+T.pairs.length*rh-4;
 let lx=115;
 [['Native',C.ink,'f'],['Rotation only (no stretching)',C.blue,'f'],['Linear ridge',C.blue,'o'],['Map fitted on English',C.red,'x'],['Random orth',C.ctrl,'o'],['Shuffled',C.ctrl,'d']].forEach(([k,col,sh])=>{
  if(sh==='x')E('text',{x:lx+3,y:12,style:'font:700 11px var(--mono);fill:'+col,text:'✕'},s);
  else if(sh==='d')E('rect',{x:lx,y:5,width:6,height:6,fill:col},s);
  else E('circle',{cx:lx+3,cy:8,r:3.5,fill:sh==='f'?col:'#F7F5F0',stroke:col,'stroke-width':1.4},s);
  const e=E('text',{x:lx+11,y:12,text:k},s);lx+=e.getBBox().width+18;
 });
 const ora=T.oracle[env];
 E('line',{x1:X(ora),x2:X(ora),y1:26,y2:yb,stroke:C.forest,'stroke-width':1.2,'stroke-dasharray':'2 2'},s);
 E('text',{x:X(ora)+4,y:34,style:'fill:'+C.forest+';font-size:10px',text:`Oracle ${f(ora)}`},s);
 E('line',{x1:l,x2:x1,y1:yb,y2:yb,stroke:C.rule},s);
 [0,0.5,1,1.5,2].forEach(v=>E('text',{x:X(v),y:yb+18,'text-anchor':'middle',class:'m',text:v},s));
 E('text',{x:W,y:yb+18,'text-anchor':'end',text:'Post-shock RMSE, m'},s);
 T.pairs.forEach((p,i)=>{
  const y=tp+i*rh+10,d=p[env];
  E('text',{x:l-12,y:y+4,'text-anchor':'end',class:'k',text:p.label},s);
  E('line',{x1:l,x2:x1,y1:y,y2:y,stroke:C.rule,'stroke-width':.5},s);
  E('rect',{x:X(d.rs)-3,y:y-3,width:6,height:6,fill:C.ctrl},s);
  E('circle',{cx:X(d.rand),cy:y,r:3.5,fill:'#F7F5F0',stroke:C.ctrl,'stroke-width':1.25},s);
  if(d.plato!==null){
   E('text',{x:X(d.plato),y:y+4,'text-anchor':'middle',style:'font:700 12px var(--mono);fill:'+C.red,text:'✕'},s);
   E('text',{x:X(d.plato)-10,y:y-7,'text-anchor':'end',class:'m',style:'font-size:9.5px;fill:'+C.red,text:`fit on English text ${f(p.r2_eng,2)}`},s);
  }
  E('circle',{cx:X(d.ridge),cy:y,r:3.8,fill:'#F7F5F0',stroke:C.blue,'stroke-width':1.5},s);
  E('circle',{cx:X(d.proc),cy:y,r:4.3,fill:C.blue},s);
  E('circle',{cx:X(d.native),cy:y,r:3.5,fill:C.ink},s);
  if(d.rs>cap||d.proc>cap)E('path',{d:`M${x1+4} ${y-4} L${x1+9} ${y} L${x1+4} ${y+4}Z`,fill:C.ctrl},s);
  E('rect',{x:0,y:y-14,width:W,height:rh,fill:'transparent'},s).onmouseenter=()=>{$('#r20a').textContent=
   `${p.label} (${env})   Native ${f(d.native)}   Rotation only (no stretching) ${f(d.proc)}   Ridge ${f(d.ridge)}   `+
   (d.plato!==null?`Map fitted on English ${f(d.plato)} (fit on English text ${f(p.r2_eng)})   `:'')+`Rand Orth ${f(d.rand)}   Shuffled ${f(d.rs)}`};
 });
 s.onmouseleave=()=>{$('#r20a').textContent=''};
}
const DRAWN20=[['Native Target',C.ink,[]],['Zero-Shot Rotation',C.blue,[]],['Fixed PD','#B2AEA4',[4,3]],['Shuffled weights',C.ctrl,[]]];
function plate20b(){
 const F=D.tele20.demos[P20.pair],ep=F.eps[P20.ep],p=ep.post,last=F.T-1;
 const at=(a,m,t)=>{const i=Math.min(Math.floor(t),last-1),u=t-i;return Array.from({length:m},(_,k)=>a[m*i+k]*(1-u)+a[m*(i+1)+k]*u)};
 const path=(a,m)=>Array.from({length:F.T},(_,i)=>a.slice(m*i,m*i+2));
 const ref=path(ep.ref,2),trails=ep.ctl.map(c=>path(c.s,3)),pad=p.L+.15;
 const pts=[ref,...trails].flat();
 const lim=k=>[Math.min(...pts.map(q=>q[k]))-pad,Math.max(...pts.map(q=>q[k]))+pad],[xa,xb]=lim(0),[ya,yb]=lim(1),z=PW/Math.max(xb-xa,yb-ya);
 const X=v=>PW/2+(v-(xa+xb)/2)*z,Y=v=>PW/2-(v-(ya+yb)/2)*z;
 const h=svg($('#p20h'),900,34),errs=DRAWN20.map(([name,c,da],i)=>{const x=i*(PW+PG);
  if(da.length)E('circle',{cx:x+4,cy:8,r:4,fill:'#F7F5F0',stroke:c,'stroke-width':1.5,'stroke-dasharray':'2 2'},h);
  else E('circle',{cx:x+4,cy:8,r:4,fill:c},h);
  E('text',{x:x+15,y:12,class:'k',text:name},h);
  return E('text',{x:x+15,y:27,class:'m'},h)});
 const cv=$('#p20c'),g=cv.getContext('2d'),k=(cv.clientWidth||900)/900*(window.devicePixelRatio||1);cv.width=Math.round(900*k);cv.height=Math.round(PW*k);
 const line=(a,col,w,dash=[])=>{g.beginPath();a.forEach((q,i)=>g[i?'lineTo':'moveTo'](X(q[0]),Y(q[1])));g.strokeStyle=col;g.lineWidth=w;g.setLineDash(dash);g.stroke();g.setLineDash([])};
 const disc=(x,y,r,fill,stroke)=>{g.beginPath();g.arc(x,y,r,0,7);if(fill){g.fillStyle=fill;g.fill()}if(stroke){g.strokeStyle=stroke;g.lineWidth=1.25;g.stroke()}};
 const e0=24,e1=110,T=t=>EW*t/last,EC20=1.2,R=v=>e1-(e1-e0)*Math.min(v,EC20)/EC20,s=svg($('#p20e'),900,132);
 [0,0.6,EC20].forEach((v,i)=>{E('line',{x1:0,x2:EW,y1:R(v),y2:R(v),stroke:C.rule,'stroke-width':i?.5:1},s);E('text',{x:EW+8,y:R(v)+4,class:'m',text:v},s)});
 E('line',{x1:0,x2:EW,y1:R(0.15),y2:R(0.15),stroke:C.forest,'stroke-width':.8,'stroke-dasharray':'1 3'},s);
 E('text',{x:0,y:12,text:'tracking error, m (scrub to inspect · dotted green = 0.15 m settle)'},s);
 E('rect',{y:e0,width:EW,height:e1-e0},E('clipPath',{id:'clip20'},s));const ge=E('g',{'clip-path':'url(#clip20)'},s),px=(e1-e0)/EC20;
 ep.ctl.forEach((c,i)=>E('path',{d:c.e.map((v,j)=>(j?'L':'M')+T(j).toFixed(1)+' '+(e1-px*Math.min(v,EC20*1.05)).toFixed(1)).join(''),fill:'none',stroke:DRAWN20[i][1],'stroke-width':1.5,'stroke-dasharray':DRAWN20[i][2].join(' ')},ge));
 E('line',{x1:T(ep.shock),x2:T(ep.shock),y1:4,y2:e1,stroke:C.red},s);
 E('text',{x:T(ep.shock)+7,y:12,class:'m',style:'fill:'+C.red,text:`shock ${f(ep.shock*F.dt,2)} s  ·  rotor −${Math.round(100*(1-p.eta1))}%  ·  gust ${sg2(p.F_w)} N`},s);
 for(let v=0;v<=last*F.dt;v++)E('text',{x:T(v/F.dt),y:e1+17,'text-anchor':v?'middle':'start',class:'m',text:v},s);E('text',{x:EW,y:e1+17,'text-anchor':'end',text:'s'},s);
 const cur=E('line',{y1:e0,y2:e1,stroke:C.ink,'stroke-width':.75},s),kn=E('circle',{cy:e1,r:4.5,fill:C.ink},s);
 draw20=()=>{const t=P20.t,hit=t>=ep.shock;g.setTransform(k,0,0,k,0,0);g.clearRect(0,0,900,PW);g.lineJoin='round';
  ep.ctl.forEach((c,i)=>{const col=DRAWN20[i][1],da=DRAWN20[i][2],q=at(c.s,3,t),b=at(ep.ref,2,t);
   g.save();g.translate(i*(PW+PG),0);g.beginPath();g.rect(0,0,PW,PW);g.fillStyle='#FCFBF8';g.fill();g.clip();
   line(ref,C.ink,.75,[3,3]);line([...trails[i].slice(0,Math.floor(t)+1),[q[0],q[1]]],col,1.75,da);
   if(hit){const o=trails[i][ep.shock];disc(X(o[0]),Y(o[1]),3.5,'#FCFBF8',C.red)}
   const u=Math.cos(q[2]),w=-Math.sin(q[2]),L=p.L,rot=(d,c2)=>{const x=X(q[0]+d*L*u),y=Y(q[1]+d*L*w),nx=-w*z*.07,ny=-u*z*.07;
    g.strokeStyle=c2;g.lineWidth=2;g.beginPath();g.moveTo(x,y);g.lineTo(x+nx,y+ny);g.moveTo(x+nx-u*7,y+ny+w*7);g.lineTo(x+nx+u*7,y+ny-w*7);g.stroke()};
   line([[q[0]-L*u,q[1]-L*w],[q[0]+L*u,q[1]+L*w]],C.ink,2.5);rot(-1,hit?C.red:C.ink);rot(1,C.ink);disc(X(q[0]),Y(q[1]),3.5,col);
   disc(X(b[0]),Y(b[1]),4.5,null,C.ink);
   g.restore();g.strokeStyle=C.rule;g.lineWidth=1;g.strokeRect(i*(PW+PG)+.5,.5,PW-1,PW-1);
   const j=Math.min(Math.floor(t),last-1);errs[i].textContent=`err ${f(c.e[j]*(1-t+j)+c.e[j+1]*(t-j))} m (RMSE ${f(c.rmse)})`});
  cur.setAttribute('x1',T(t));cur.setAttribute('x2',T(t));kn.setAttribute('cx',T(t))};
 const ov=E('rect',{x:0,y:e0-8,width:EW,height:e1-e0+20,fill:'transparent',class:'scrub'},s);
 const seek=ev=>{const q=s.createSVGPoint();q.x=ev.clientX;q.y=ev.clientY;P20.t=Math.max(0,Math.min(last,q.matrixTransform(s.getScreenCTM().inverse()).x/EW*last));draw20()};
 ov.onpointerdown=ev=>{stop20();ov.setPointerCapture(ev.pointerId);seek(ev)};ov.onpointermove=ev=>{if(ov.hasPointerCapture(ev.pointerId))seek(ev)};
 draw20();
}
function stop20(){cancelAnimationFrame(P20.raf);P20.raf=0;const b=$('#play20');if(b)b.textContent='Play'}
function play20(){if(P20.raf){stop20();return}$('#play20').textContent='Pause';const n=D.tele20.demos[P20.pair].T-1;if(P20.t>=n)P20.t=0;let last=null;
 const step=now=>{if(last!==null)P20.t=Math.min(n,P20.t+(now-last)*.024);last=now;draw20();if(P20.t>=n)stop20();else P20.raf=requestAnimationFrame(step)};
 P20.raf=requestAnimationFrame(step)}
function ctl20b(){const h=$('#c20b');h.innerHTML='';
 tabs(h,'teleport pair',[['q2l','Qwen2.5-7B → Llama-3.1-8B (best rigid pair)'],['f2q','Feynman v2 → Qwen3-30B']],()=>P20.pair,v=>{stop20();P20.pair=v;P20.ep=0;P20.t=80;ctl20b();plate20b()});
 tabs(h,'episode',[[0,'Ep 1'],[1,'Ep 2']],()=>P20.ep,v=>{stop20();P20.ep=v;P20.t=80;plate20b()});
 const b=document.createElement('button');b.id='play20';b.className='on';b.textContent=P20.raf?'Pause':'Play';b.onclick=play20;h.appendChild(b)}
tabs($('#c20a'),'robot environment',[['quad2d','2D Quadrotor'],['arm2link','2-Link Arm']],()=>P20.env,v=>{P20.env=v;plate20a()});
ctl20b();plate20a();plate20b();

/* Layout self-check: open with #check. Renders every state, reports text overlap and clipping in body[data-check]. */
if(location.hash==='#check'){const bad=[];
 const scan=tag=>document.querySelectorAll('svg').forEach((s,si)=>{const vb=s.viewBox.baseVal,ts=[...s.querySelectorAll('text')].map(t=>[t,t.getBBox()]);
  ts.forEach(([t,b])=>{if(b.x<-1||b.y<-14||b.x+b.width>vb.width+1||b.y+b.height>vb.height+1)bad.push(`${tag} clip svg${si} "${t.textContent}"`)});
  for(let i=0;i<ts.length;i++)for(let j=i+1;j<ts.length;j++){const a=ts[i][1],b=ts[j][1];
   if(a.x<b.x+b.width-1&&b.x<a.x+a.width-1&&a.y<b.y+b.height-1&&b.y<a.y+a.height-1)bad.push(`${tag} overlap svg${si} "${ts[i][0].textContent}" / "${ts[j][0].textContent}"`)}});
 for(const t of OP){P1.t=t;plate1();scan('I:'+t)}P1.t='recall';plate1();
 for(const m of Object.keys(D.knock))for(const t of Object.keys(D.knock[m]))for(const mode of ['mean','zero'])for(const g of ['prev','ind'])for(const k of ['0','1','2','4','8','16']){Object.assign(P2,{m,t,mode,g,k});plate2();scan(`II:${m}/${t}/${mode}/${g}/${k}`)}
 P2.view='suff';for(const sm of Object.keys(D.suff))for(const st of Object.keys(D.suff[sm].tasks))for(const sk of Object.keys(D.suff[sm].tasks[st].ks)){Object.assign(P2,{sm,st,sk});plate2();scan(`II:suff/${sm}/${st}/${sk}`)}
 Object.assign(P2,{view:'ko',m:'llama',t:'recall',mode:'mean',g:'prev',k:'1'});plate2();
 D.curves.forEach((c,i)=>{P3.i=i;plate3();scan('III:'+c.key)});P3.i=0;plate3();
 for(const t of Object.keys(D.scale)){P6.t=t;plate6();scan('VI:'+t)}P6.t='c1a';plate6();
 D.stitch.forEach((c,i)=>c.dirs.forEach((d,j)=>{P7.i=i;P7.d=j;plate7();scan(`VII:${c.label}/${d.label}`)}));P7.i=0;P7.d=0;plate7();
 for(const t of ['olmo','pythia']){P8.t=t;plate8();scan('VIII:'+t)}P8.t='olmo';plate8();
 plate9();scan('IX');
 for(const c of D.physics.lorenz.circuits)for(const t of [0,72,D.physics.lorenz.T-1]){Object.assign(P10,{c:c.key,t});plate10();scan(`X:${c.key}/${t}`)}
 P10.v='scale';ctl10();plate10();scan('X:scale');Object.assign(P10,{v:'lorenz',c:'intact',t:72});ctl10();plate10();
 for(const t of Object.keys(D.cross.tasks)){P11.t=t;plate11();scan('XI:'+t)}P11.t='c1a';plate11();
 D.cross.tomo.forEach((c,i)=>{P11.e=i;plate11t();scan('XI:'+c.key)});P11.e=0;plate11t();
 for(const k of Object.keys(D.compiler.tasks)){P12.k=k;plate12();scan('XII:'+k)}P12.k='c1a';plate12();
 for(const e of Object.keys(ENV))for(const i of [0,1])for(const t of [0,D.closed.envs[e].eps[i].shock,D.closed.envs[e].T-1]){pick12(e,i);P12.t=t;draw12();scan(`XII:${e}/${i}/${t}`);
  const cv=$('#p12c'),w=cv.width/900;DRAWN.forEach(([name,col],j)=>{const d=cv.getContext('2d').getImageData(Math.round(j*(PW+PG)*w),0,Math.round(PW*w),cv.height).data;
   let ink=0;for(let q=0;q<d.length;q+=4)ink+=d[q]<80&&d[q+3]===255;if(ink<40)bad.push(`XII:${e}/${i}/${t} canvas ${name} blank`)})}
 pick12('quad2d',0);
 for(const tk of ['c1a','p2'])for(const dir of ['moe_to_qwen7b','qwen7b_to_moe']){Object.assign(P13,{tk,dir});plate13a();scan(`XIII-a:${tk}/${dir}`)}
 Object.assign(P13,{tk:'p2',dir:'qwen7b_to_moe'});plate13a();
 for(const cm of ['ar_uniform_span_copy','ar_assoc_recall'])for(const stk of ['c2','c1a']){Object.assign(P13,{cm,stk});plate13b();scan(`XIII-b:${cm}/${stk}`)}
 Object.assign(P13,{cm:'ar_uniform_span_copy',stk:'c2'});plate13b();
 plate14a();plate14b();plate14c();
 for(let i=0;i<D.pure14.robo_runs.eps.length;i++)for(const t of [0,D.pure14.robo_runs.eps[i].shock,D.pure14.robo_runs.T-1]){pick14(i);P14.t=t;draw14();scan(`XIV-r:${i}/${t}`);
  const cv=$('#p14rv'),w=cv.width/900;DRAWN14.forEach(([name],j)=>{const d=cv.getContext('2d').getImageData(Math.round(j*(PW+PG)*w),0,Math.round(PW*w),cv.height).data;
   let ink=0;for(let q=0;q<d.length;q+=4)ink+=d[q]<80&&d[q+3]===255;if(ink<40)bad.push(`XIV-r:${i}/${t} canvas ${name} blank`)})}
 pick14(0);scan('XIV');
 for(const [g] of D.specimens.groups)for(let ep=0;ep<D.specimens.seeds.length;ep++){Object.assign(P15,{g,ep});plate15();scan(`XV:${g}/ep${ep}`);
  document.querySelectorAll('#p15 canvas').forEach((cv,ci)=>{const d=cv.getContext('2d').getImageData(0,0,cv.width,cv.height).data;
   let ink=0;for(let q=0;q<d.length;q+=4)ink+=(d[q]<220||d[q+1]<220||d[q+2]<220)&&d[q+3]===255;if(ink<40)bad.push(`XV:${g}/ep${ep} canvas${ci} blank`)})}
 Object.assign(P15,{g:'all',ep:0});plate15();
 for(const t of ['c1a','c2','p2','order','beta']){P15G.t=t;plate15ga();scan('XV-a:'+t)}P15G.t='c1a';plate15ga();
 for(const m of ['proc','ridge']){P15G.m=m;plate15gb();scan('XV-b:'+m)}P15G.m='proc';plate15gb();
 plate16a();scan('XVI-a');
 for(const b of ['twins','llms','depth']){P16.b=b;plate16b();scan('XVI-b:'+b)}P16.b='twins';plate16b();
 plate17a();scan('XVII-a');
 for(const w of ['ecg','ks','hopper']){P17.w=w;plate17b();scan('XVII-b:'+w)}P17.w='ecg';plate17b();
 for(const a of ['carve','lens','engram']){P18.a=a;plate18a();scan('XVIII-a:'+a)}P18.a='carve';plate18a();
 for(const b of ['nec','suff']){P18.b=b;plate18b();scan('XVIII-b:'+b)}P18.b='nec';plate18b();
 for(let i=0;i<D.mod19.states.length;i++){P19.s=i;plate19a();scan('XIX-a:'+i)}P19.s=4;plate19a();plate19b();scan('XIX-b');
 for(const env of ['quad2d','arm2link']){P20.env=env;plate20a();scan('XX-a:'+env)}P20.env='quad2d';plate20a();
 for(const pair of ['q2l','f2q'])for(const ep of [0,1])for(const t of [0,80,159]){Object.assign(P20,{pair,ep,t});plate20b();scan(`XX-b:${pair}/${ep}/${t}`);
  const cv=$('#p20c'),w=cv.width/900;DRAWN20.forEach(([name],j)=>{const d=cv.getContext('2d').getImageData(Math.round(j*(PW+PG)*w),0,Math.round(PW*w),cv.height).data;
   let ink=0;for(let q=0;q<d.length;q+=4)ink+=d[q]<80&&d[q+3]===255;if(ink<40)bad.push(`XX-b:${pair}/${ep}/${t} canvas ${name} blank`)})}
 Object.assign(P20,{pair:'q2l',ep:0,t:120});ctl20b();plate20b();
 document.body.dataset.check=bad.length?bad.join(' | '):'OK'}
"""


def plate(n, title, line, body):
    return (f'<section><div><div class="num">{n}</div><h2>{title}</h2><p class="line">{line}</p></div>'
            f'<div>{body}</div></section>')


UNIV_LINE = "Next-token models transfer; masked-token and vision models do no better than guessing zero."
PHYS_LINE = "One-step physics predictions transfer. Free-running Lorenz forecasts lose the true path within six frames."
CROSS_LINE = "Task-fitted maps join proteins, text and SSM; English-fitted maps stay near guess zero."
CROSS_NOTES = ["dashed: a control wins  ·  random-init Mamba is an equally good front half",
               "omitted: Qwen → Llama engpca512, whose source adapter fails"]
assert max(len(x.split()) for x in [UNIV_LINE, PHYS_LINE, CROSS_LINE]) <= 14
assert len([w for x in [CROSS_LINE, *CROSS_NOTES] for w in x.split() if w not in "·→"]) <= 35
COMPILE_LINE = "Bursty next-token pretraining stitches best (alone: 0.954). Frozen and shuffled slices beat adaptive LS on quadrotor; LS wins arm."
COMPILE_NOTE = "Mamba-7B omitted (slow scan)."
assert 15 <= len(f"{COMPILE_LINE} {COMPILE_NOTE}".split()) <= 25
CRYSTAL_LINE = "Remove every MLP from a Qwen3 slice, refit the linear maps, and error falls. A 25M integer-trained model also stitches both ways on dynamics."
PURE_LINE = "Without MLPs, language breaks; the tasks survive once the linear maps are refit. In a small synthetic model, two heads carry the dynamics task."
SPEC_LINE = "What the model sees and what it must predict, one example per task. Black is truth, blue is a frozen model, grey is a baseline."
assert max(len(x.split()) for x in [CRYSTAL_LINE, PURE_LINE, SPEC_LINE]) <= 26
SCALE_LINE = "Bigger is not reliably better. Regression is best at 7B, two-hop recall at 72B."
GLOBAL_KEY = "Error: 0 = perfect, ~1 = guess zero (0.5 for bits) · L: sequence length (trained short, tested long) · Shuffled weights: same numbers, rows scrambled · Blue = frozen model · Black = truth / scratch · Grey = baseline · Red = removed or shock."
HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Borrowed Geometry</title><style>{CSS}</style></head><body><main>
<header><h1>Borrowed Geometry</h1><p class="sub">Take a few layers from a language model and freeze them. Train one linear map in and one linear map out. The frozen layers then solve regression, physics, and lookup tasks they never saw. (A small transformer trained from scratch usually has lower error; the question here is what pretraining already contains.)</p><p class="facts">{facts}</p><p class="key">{GLOBAL_KEY}</p></header>
{plate("I", "The Operator", "Only the two linear maps are trained.",
       '<div class="ctl" id="c1"></div><div id="p1"></div><div id="p1m"></div>')}
{plate("II", "Single-Head Knockout", "Most tasks hinge on one English previous-token head. Nulls: Gemma-31B recall, Mistral L12–17; Qwen-72B regression needs k=4.",
       '<div class="ctl" id="c2"></div><div id="p2"></div><div class="read" id="r2"></div><div id="p2b" style="margin-top:28px"></div><div class="read" id="r2b"></div><div class="read" id="n2"></div>')}
{plate("III", "Extrapolation", "Shaded: training lengths.",
       '<div class="ctl" id="c3"></div><div id="p3"></div><div class="read" id="r3"></div>')}
{plate("IV", "Depth &amp; Order", "Bit error at L=60. Stems run from guess zero.",
       '<div id="p4"></div><div class="read" id="r4"></div>')}
{plate("V", "Matching Input Scale", "Rescaling inputs to the model's usual activation size helps Mistral and Llama and hurts Qwen.",
       '<div id="p5"></div><div class="read" id="r5"></div>')}
{plate("VI", "Scale", SCALE_LINE, '<div class="ctl" id="c6"></div><div id="p6"></div><div class="read" id="r6"></div>')}
{plate("VII", "Cross-Family Stitching", "Cut between prev-token and induction, both directions stitch zero-shot at 4× OOD.",
       '<div class="ctl" id="c7"></div><div id="p7"></div><div class="read" id="r7"></div><div class="read" id="r7b"></div>')}
{plate("VIII", "Pretraining Emergence", "Transfer and cross-family stitchability crystallize together right after induction forms.",
       '<div class="ctl" id="c8"></div><div id="p8"></div><div class="read" id="r8"></div><div class="read" id="r8b"></div>')}
{plate("IX", "Universality Boundary", UNIV_LINE, '<div id="p9"></div><div class="read" id="r9"></div><div class="read" id="r9b"></div>')}
{plate("X", "Borrowed Physics", PHYS_LINE,
       '<div class="ctl" id="c10"></div><div id="p10"></div><div class="read" id="r10"></div><div class="read" id="r10b"></div>')}
{plate("XI", "Cross-World Triangle &amp; Tomography", CROSS_LINE,
       f'<div class="ctl" id="c11"></div><div id="p11"></div><div class="read">{CROSS_NOTES[0]}</div><div class="read" id="r11" style="min-height:34px"></div>'
       '<div class="ctl" id="c11t" style="margin-top:28px"></div><div id="p11t"></div><div class="read" id="r11t"></div>'
       f'<div id="p11r" style="margin-top:36px"></div><div class="read">{CROSS_NOTES[1]}</div><div class="read" id="r11r"></div>')}
{plate("XII", "Synthetic Compiler &amp; Closed-Loop Flight", COMPILE_LINE,
       '<div class="ctl" style="margin-bottom:10px"><span><i>A. Synthetic-trained front half → frozen back half</i></span></div><div class="ctl" id="c12"></div><div id="p12"></div>'
       '<div class="read" id="r12" style="min-height:34px"></div>'
       '<div class="ctl" style="margin:28px 0 10px"><span><i>B. Closed-loop robot control after mid-flight fault</i></span></div><div class="ctl" id="c12f"></div>'
       '<div id="p12h"></div><canvas id="p12c"></canvas><div id="p12e" style="margin-top:18px"></div><div id="p12t" style="margin-top:32px"></div>'
       f'<div class="read">{COMPILE_NOTE}</div>')}
{plate("XIII", "Deleting the MLPs", CRYSTAL_LINE,
       '<div class="ctl" id="c13a"></div><div id="p13a"></div><div class="read" id="r13a"></div>'
       '<div class="ctl" id="c13b" style="margin-top:32px"></div><div id="p13b"></div><div class="read" id="r13b"></div>')}
{plate("XIV", "The Pure-Attention Crystal &amp; Causal Closure", PURE_LINE,
       '<div id="p14a"></div><div class="read" id="r14a"></div>'
       '<div id="p14b" style="margin-top:32px"></div>'
       '<div class="ctl" style="margin:24px 0 10px"><span><i>Live Closed-Loop Replay (0% MLP Skeleton · Real Unseen Episodes)</i></span></div>'
       '<div class="ctl" id="c14r"></div>'
       '<div id="p14h"></div><canvas id="p14rv"></canvas><div id="p14e" style="margin-top:18px"></div>'
       '<div id="p14c" style="margin-top:32px"></div><div class="read" id="r14c"></div>')}
{plate("XV", "Genesis &amp; Rigid Rotation",
       "English and protein models snap into the same geometry during pretraining. A pure rotation aligns some pairs (often one-way) with a zero-training matrix.",
       '<div class="ctl" id="c15g"></div><div id="p15ga"></div><div class="read" id="r15ga"></div>'
       '<div class="ctl" id="c15gb" style="margin-top:26px"></div><div id="p15gb"></div><div class="read" id="r15gb"></div>')}
{plate("XVI", "Temperature &amp; Positional Symmetry",
       "Choosing the right layers recovers most Pythia scales; softer attention clearly helps 70M, 6.9B and 12B. Relative position schemes win regression and linear dynamics.",
       '<div id="p16a"></div><div class="read" id="r16a"></div>'
       '<div class="ctl" id="c16b" style="margin-top:26px"></div><div id="p16b"></div><div class="read" id="r16b"></div>')}
{plate("XVII", "Smooth vs. Sharp &amp; The 288 MB Coprocessor",
       "Pure attention solves smooth physics; a sparse gate cuts billiards error 29%. One frozen 288 MB slice runs three worlds (linear baselines win ECG and PDE).",
       '<div id="p17a"></div><div class="read" id="r17a"></div>'
       '<div class="ctl" id="c17b" style="margin-top:26px"></div><div id="p17b"></div><div class="read" id="r17b"></div>')}
{plate("XVIII", "Anatomy of a 30B MoE: Outer Shells &amp; 1.04% ALU",
       "Trivia survives deleting 32 middle MoE layers; STEM multiple choice does not. 64 of 6,144 experts (1.04%, 16/layer across L36–39) drive multi-digit addition.",
       '<div class="ctl" id="c18a"></div><div id="p18a"></div><div class="read" id="r18a"></div>'
       '<div class="ctl" id="c18b" style="margin-top:26px"></div><div id="p18b"></div><div class="read" id="r18b"></div>')}
{plate("XIX", "The Modular Computer: 3-Cartridge O(1) Hot-Swap",
       "Three 12 MB cartridges compose inside a stripped 30B backbone (8–49× weaker off-target). Swapping the memory cartridge edits two-step reasoning instantly.",
       '<div class="ctl" id="c19"></div><div id="p19a"></div><div class="read" id="r19a"></div>'
       '<div class="read" id="n19">Note: Plate XVIII&#39;s stripped cavity reads 33.1 WikiText-2 PPL (L8–35, 16 chunks) vs. Plate XIX&#39;s unplugged 16.7 (L8–39, 48 chunks).</div>'
       '<div id="p19b" style="margin-top:26px"></div><div class="read" id="r19b"></div>')}
{plate("XX", "Zero-Shot Robotics Teleportation &amp; Dual-Gauge Proof",
       "A linear map fitted on synthetic signals transfers the quadrotor across all six pairs; pure rotation matches native on one. English-fitted maps miss by ~2.2 m.",
       '<div class="ctl" id="c20a"></div><div id="p20a"></div><div class="read" id="r20a"></div>'
       '<div class="ctl" style="margin:26px 0 8px"><span><i>Live Closed-Loop Quadrotor Flight Replay (Zero-Shot Teleported Controller)</i></span></div>'
       '<div class="ctl" id="c20b"></div><div id="p20h"></div><canvas id="p20c"></canvas><div id="p20e" style="margin-top:16px"></div>')}
{plate("XXI", "Task Specimens", SPEC_LINE,
       '<div class="ctl" id="c15"></div>'
       '<div class="spec-legend">'
       '<span class="spec-leg-item"><span class="spec-sw"></span>Ground Truth</span>'
       '<span class="spec-leg-item"><span class="spec-sw blue"></span>Qwen3-30B 0%-MLP (L16–23)</span>'
       '<span class="spec-leg-item"><span class="spec-sw grey"></span>Baseline (Shuffled weights / Fixed PD)</span>'
       '<span class="spec-leg-item"><span class="spec-sw red"></span>Shock / impact / corner ONLY</span>'
       '</div>'
       '<div id="p15" class="spec-grid"></div><div class="read" id="r15"></div>')}
</main><script type="application/json" id="data">{json.dumps(DATA, separators=(",", ":"))}</script>
<script>{JS}</script></body></html>
"""
assert HTML.count("<section>") == int(re.search(r"(\d+) plates", facts)[1]) == 21
copy = re.findall(r'<(?:h1|h2)>(.*?)</h\d>|<p class="(?:sub|facts|line)">(.*?)</p>|<div class="num">(.*?)</div>', HTML)
words = [w for parts in copy for t in parts for w in t.replace("&amp;", "&").split() if w not in "·&"]
print(f"copy: {len(words)} words (masthead + plate numerals, titles, captions)")
OUT.write_text(HTML)
print(f"wrote {OUT} ({len(HTML):,} bytes)")
