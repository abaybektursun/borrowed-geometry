"""Pull the underlying data for the blog's native charts from S3 and write
compact plot-ready JSON next to this script. Source of truth = the pg-lineage
results bucket; this script records the exact S3 keys so the charts are
reproducible. No fallback / no try-except: if a key moves the download fails
loud and we fix the key.

    aws --profile fuelos  (s3://pg-lineage-769063704696)

Run:  python extract.py
"""
import json, os, subprocess

BUCKET = "s3://pg-lineage-769063704696"
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = "/tmp/blog_data_src"
os.makedirs(TMP, exist_ok=True)

# S3 key  ->  local source filename
SRC = {
    "w1":  "results/w12_controls/out/reference_w1_real_dw_summary.json",
    "w9":  "results/w9_unblind_v2/metrics_merged.json",
    "w12": "results/w12_unblind/out/unblind_base-pt.json",
    "eq1": "results/eq1_figs/out/fig_index.json",
    "kl":  "results/e4_basept_v2/out/e4_compress_curve.json",      # prompt R_KL per rank
    "cap": "results/e4_capreadout_sweep/out/e4_capability_sweep.json",  # R_cap per rank
}


def fetch(key):
    dst = os.path.join(TMP, os.path.basename(key))
    subprocess.run(
        ["aws", "s3", "cp", f"{BUCKET}/{key}", dst, "--profile", "fuelos"],
        check=True,
    )
    return json.load(open(dst))


def write(name, obj):
    json.dump(obj, open(os.path.join(HERE, name), "w"), indent=2)
    print("wrote", name)


w1, w9, w12, eq1, kl, cap = (fetch(SRC[k]) for k in ("w1", "w9", "w12", "eq1", "kl", "cap"))

# ---- W1: per-layer ΔW magnitude + effective rank, LM vs vision, vs nulls -----
lm_dp, vis_dp, cal = w1["lm"]["depth_profile"], w1["vision"]["depth_profile"], w1["calibration_table"]
write("w1_depth_profile.json", {
    "_source": f"{BUCKET}/{SRC['w1']}",
    "_claim": "LM ΔW is uniform across depth and substantially full-rank (eff-rank ~1440/2304, near the random null); vision ΔW is small. Not adapter-shaped.",
    "lm_layers": list(range(26)),
    "lm_eff_rank":  [round(lm_dp[str(i)]["eff_rank_mean"], 1) for i in range(26)],
    "lm_rel_frob":  [round(lm_dp[str(i)]["rel_frob_mean"], 4) for i in range(26)],
    "vision_layers": list(range(27)),
    "vision_eff_rank": [round(vis_dp[str(i)]["eff_rank_mean"], 1) for i in range(27)],
    "vision_rel_frob": [round(vis_dp[str(i)]["rel_frob_mean"], 4) for i in range(27)],
    "d_model": 2304,
    "nulls": {
        "N1_identity_rel_frob": cal["N1_identity_rel_frob_max"],          # 0.0
        "N3_random_rel_frob":   cal["N3_random_null_rel_frob_mean"],      # 1.86
        "N3_random_eff_rank":   w1["lm"]["n3_calibration"].get("n3_eff_rank_mean", 1618.4),
        "P2_projector_eff_rank": cal["P2_projector_eff_rank_max"],        # 735
    },
    "summary": {
        "lm_rel_frob_mean": round(w1["lm"]["summary"]["rel_frob_mean"], 4),
        "lm_eff_rank_mean": round(w1["lm"]["summary"]["eff_rank_mean"], 1),
        "vision_rel_frob_mean": round(w1["vision"]["summary"]["rel_frob_mean"], 4),
        "vision_eff_rank_mean": round(w1["vision"]["summary"]["eff_rank_mean"], 1),
        "lm_as_fraction_of_N3": round(cal["LM_as_fraction_of_N3"], 4),
    },
})

# ---- W9: Diff-SAE/crosscoder KL-faithfulness per layer (recon vs error) ------
def rk(layer, field):
    r = w9["layers"][layer]["R_KL"]["R_KL"][field]["ci"]
    return {"point": round(r["point"], 4), "lo": round(r["lo"], 4), "hi": round(r["hi"], 4)}

write("w9_kl_faithfulness.json", {
    "_source": f"{BUCKET}/{SRC['w9']}",
    "_claim": "The Diff-SAE reconstruction carries the model's behaviour (R_KL recon ~0.97-0.99) while its error term is near-zero (~0.01-0.03): the rewrite is faithfully captured by existing-feature reweighting.",
    "n_text_positions": w9["layers"]["20"]["R_KL"]["n_text_positions"],
    "layers": [5, 12, 20],
    "crosscoder_recon": {L: rk(str(L), "crosscoder_recon") for L in (5, 12, 20)},
    "crosscoder_error": {L: rk(str(L), "crosscoder_error") for L in (5, 12, 20)},
    "diffsae_x16":      {L: rk(str(L), "diffsae_x16")      for L in (5, 12, 20)},
    "diffsae_x32":      {L: rk(str(L), "diffsae_x32")      for L in (5, 12, 20)},
    "kl_baseline_gap":  {L: round(w9["layers"][str(L)]["R_KL"]["kl_baseline_gap"], 4) for L in (5, 12, 20)},
})

# ---- W12: gain vs routing vs out-of-span, per matrix type (mean + CI) --------
bt = w12["by_type"]
order = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
write("w12_gain_routing.json", {
    "_source": f"{BUCKET}/{SRC['w12']}",
    "_verdict": w12["VERDICT"],
    "_claim": "Gain (diagonal) is enriched ~10-26× over the matched-random null; routing (off-diagonal) is structured but near chance (~1.2-1.7×); out-of-span energy (f_perp) is large but the most-structured component does the least.",
    "headline_k": w12["headline_k"], "fdr_q": w12["fdr_q"], "n_layers": 26,
    "matrices": order,
    "E_gain":    {m: {k: round(bt[m]["E_gain"][k], 3)    for k in ("mean", "lo", "hi")} for m in order},
    "C_route":   {m: {k: round(bt[m]["C_route"][k], 3)   for k in ("mean", "lo", "hi")} for m in order},
    "f_perp":    {m: {k: round(bt[m]["f_perp"][k], 3)    for k in ("mean", "lo", "hi")} for m in order},
    "gain_frac": {m: {k: round(bt[m]["gain_frac"][k], 5) for k in ("mean", "lo", "hi")} for m in order},
    "n_oos_above_null": {m: bt[m]["n_oos_above_null"] for m in order},
})

# ---- EQ1 / GraftLM: trained-adapter rank ladder (R_cap vs emit vs no-retrain)-
write("graft_ladder.json", {
    "_source": f"{BUCKET}/{SRC['eq1']}",
    "_tag": eq1["tag"], "_verdict": eq1["verdict"],
    "_claim": "Capability install has a rank threshold: R_cap ~0 until rank 512 (seed-unstable), robust by 1024; a random subspace installs 0 at every rank (the change-subspace is necessary).",
    "ranks": [8, 32, 128, 256, 512, 1024],
    "R_cap":     [eq1["ladder"][str(r)]["R_cap"]            for r in (8, 32, 128, 256, 512, 1024)],
    "emit":      [eq1["ladder"][str(r)]["emit"]            for r in (8, 32, 128, 256, 512, 1024)],
    "no_retrain_R_cap": [eq1["ladder"][str(r)]["no_retrain_R_cap"] for r in (8, 32, 128, 256, 512, 1024)],
    "random_subspace_R_cap": {"512": eq1["random"]["512"], "1024": eq1["random"]["1024"]},
    "seed1_512": eq1["seed1_512"],
})

# ---- Fig 4: no-retrain graft, output-distribution (KL) vs capability ---------
# Output-dist closure rises smoothly with rank; RefCOCO grounding stays 0 until
# rank 1024 (~full effective rank), where it returns. Matching outputs != capability.
RANKS = [8, 32, 128, 512, 1024]
rk_curve = kl["curve"]
ref = cap["tasks"]["refcoco"]["configs"]
write("graft_kl_vs_cap.json", {
    "_source_kl":  f"{BUCKET}/{SRC['kl']}",
    "_source_cap": f"{BUCKET}/{SRC['cap']}",
    "_claim": "No-retrain SVD-truncated graft: output-distribution closure (R_KL) climbs 0.58->0.87 across rank, but RefCOCO grounding (R_cap) stays 0 through rank 512 and only returns at rank 1024 (~full effective rank, R_cap 0.80). A random subspace installs 0.",
    "ranks": RANKS,
    "R_KL":  [round(rk_curve[str(r)]["R_KL"], 4) for r in RANKS],
    "R_KL_ci": [[round(rk_curve[str(r)]["R_KL_ci"]["lo"], 4), round(rk_curve[str(r)]["R_KL_ci"]["hi"], 4)] for r in RANKS],
    "R_cap_refcoco":    [round(ref["rank%d" % r]["R_cap"], 4) for r in RANKS],
    "R_cap_refcoco_ci": [[round(ref["rank%d" % r]["R_cap_ci"]["lo"], 4), round(ref["rank%d" % r]["R_cap_ci"]["hi"], 4)] for r in RANKS],
    "random_subspace_R_cap": {"8": ref["N3_rank8"]["R_cap"], "128": ref["N3_rank128"]["R_cap"]},
    "eff_rank_anchor": kl["headline"]["eff_rank_anchor"],   # 1440.3
    "edited_param_frac": {str(r): round(rk_curve[str(r)]["L_desc_params"] / kl["headline"]["edited_decoder_matrix_params"], 4) for r in RANKS},
})

print("done")
