"""Claim 5: tails_2 part C, donor F (and S + P0), from partC_items.jsonl per-item readouts. Shares of the donor's advantage:
mean(r_X - r_host) / mean(r_donor - r_host). Own bootstrap over items, 10000 draws, seed 0."""
import json, collections
import numpy as np

D = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_data/tails/tails_2/out"
OUT = "/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/b3458e25-d857-48e2-876f-9316ae3d86b7/scratchpad/audit2_item6/audit_tails_2.json"
recs = [json.loads(l) for l in open(f"{D}/partC_items.jsonl")]
metrics = json.load(open(f"{D}/metrics.json"))
idx_cache = {}


def boot_ratio(num, den, draws=10000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(num), (draws, len(num)))
    return float(num.mean() / den.mean()), [float(x) for x in np.percentile(num[idx].mean(1) / den[idx].mean(1), [2.5, 97.5])]


def boot_mean(v, draws=10000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(v), (draws, len(v)))
    return float(v.mean()), [float(x) for x in np.percentile(v[idx].mean(1), [2.5, 97.5])]


out = {}
for donor in ("F", "S+P0"):
    rs = [r for r in recs if r["donor"] == donor]
    col = lambda k: np.array([r[k] for r in rs], float)
    r0, rd, ra, r2, r3 = col("readout_host"), col("readout_donor"), col("readout_all"), col("readout_mlp_attn"), col("readout_attn")
    adv = rd - r0
    gold_id = [ord(r["gold_byte"]) + 4 for r in rs]
    cell = {"items": len(rs), "tasks": dict(collections.Counter(r["task"] for r in rs)), "distinct_ids": len({r["id"] for r in rs}),
            "host_pick_wrong_all": all(r["picks"]["host"] != g for r, g in zip(rs, gold_id)),
            "donor_pick_right_all": all(r["picks"]["donor"] == g for r, g in zip(rs, gold_id)),
            "host_mean": float(r0.mean()), "donor_mean": float(rd.mean()), "advantage": boot_mean(adv),
            "share_every_mlp_event": boot_ratio(ra - r0, adv), "share_attn_alone": boot_ratio(r3 - r0, adv), "share_both": boot_ratio(r2 - r0, adv),
            "every_mlp_change": boot_mean(ra - r0),
            "attn_pick_gold": sum(r["picks"]["attn"] == g for r, g in zip(rs, gold_id)),
            "all_pick_gold": sum(r["picks"]["all"] == g for r, g in zip(rs, gold_id)),
            "flips_nonzero": {k: sum(r["flips"][k] > 0 for r in rs) for k in rs[0]["flips"]},
            "metrics_background": metrics["steps"][f"part_c_{donor}"]["background"],
            "j_star_zero_share": sum(r["j_star"] == 0 for r in rs) / len(rs)}
    order = np.argsort(r3 - r0 - adv)
    cell["examples_attn_short"] = [{"id": rs[i]["id"], "tail": rs[i]["prompt_tail"][-70:], "gold": rs[i]["gold"], "j_star": rs[i]["j_star"], "host": rs[i]["readout_host"], "donor": rs[i]["readout_donor"], "attn": rs[i]["readout_attn"], "all_mlp": rs[i]["readout_all"]} for i in order[:5]]
    cell["examples_attn_full"] = [{"id": rs[i]["id"], "tail": rs[i]["prompt_tail"][-70:], "gold": rs[i]["gold"], "j_star": rs[i]["j_star"], "host": rs[i]["readout_host"], "donor": rs[i]["readout_donor"], "attn": rs[i]["readout_attn"], "all_mlp": rs[i]["readout_all"]} for i in order[-5:]]
    out[donor] = cell
json.dump(out, open(OUT, "w"), indent=1)
for d, c in out.items():
    print(d, {k: v for k, v in c.items() if not k.startswith("examples") and k != "metrics_background"})
    print("  metrics share_mlp", c["metrics_background"]["share_mlp"], "share_attn", c["metrics_background"]["share_attn"], "share_mlp_attn", c["metrics_background"]["share_mlp_attn"])
for e in out["F"]["examples_attn_short"] + out["F"]["examples_attn_full"]:
    print(e)
