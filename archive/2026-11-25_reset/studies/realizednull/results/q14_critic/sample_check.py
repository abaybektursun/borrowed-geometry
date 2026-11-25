"""S5d critic, step 4: the four sample-check questions on sample files chosen by the critic, none of them among the
ten files S5b and S5c checked (none, band, em_s3, rt_s0, emt_s0, rthalf_s0, band_mean, em_mean_s0, topenergy32,
topenergy32_mean). Sealed (F = 98-195): rt_s27, spec_s2, haar_mean_s1. Open (D = 64-97): em_s17, anti32, rt_zt_s3.
The 196-window corpus array is not in the repo (corpus196.npy is on S3), so question 2 checks the targets against
the window text instead: the byte-level BPE decoding of the 511 target tokens must equal the tail of the decoded
512-token window, and the target ids must equal those in `none`'s sample file for the same window.

Run from the repository root:  python3 studies/realizednull/results/q14_critic/sample_check.py
Writes studies/realizednull/results/q14_critic/sample_check.json.
"""
import json
import math

import numpy as np

import critic_lib as L

FILES = {"sealed": ["rt_s27", "spec_s2", "haar_mean_s1"], "open": ["em_s17", "anti32", "rt_zt_s3"]}
DIRS = {"sealed": L.RUN / "sealed" / "samples", "open": L.RUN / "samples" / "discovery"}
SPLIT = {"sealed": L.F, "open": L.D}
nll = L.read_nll()
Y = L.per_window_Y(nll)


def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


DEC = byte_decoder()


def tok_bytes(toks):
    return bytes(DEC[ch] for t in toks for ch in t)


def other_files_index(kind, skip):
    """window -> (file, positions) from the first other sample file in the directory that holds that window; the
    before-model fields (target ids, logp_none) must agree across files."""
    idx = {}
    for path in sorted(DIRS[kind].glob("*.json")):
        if path.stem in skip:
            continue
        for w in json.loads(path.read_text())["windows"]:
            idx.setdefault(w["index"], (path.stem, w))
    return idx


report = {"what": __doc__.split("\n\n")[0], "files": {}}
for kind, names in FILES.items():
    none_w = other_files_index(kind, set(names))
    ws = SPLIT[kind]
    for name in names:
        s = json.loads((DIRS[kind] / f"{name}.json").read_text())
        y = Y[name][ws]
        roles = {"max": int(ws[int(np.argmax(y))]), "min": int(ws[int(np.argmin(y))]), "common": ws[0]}
        out = {"arm": name, "op": s["op"], "seed": s["seed"], "after_model": s["after_model"], "windows": []}
        for w in s["windows"]:
            pos = w["positions"]
            lp_a = np.array([p["logp_arm"] for p in pos])
            lp_n = np.array([p["logp_none"] for p in pos])
            pt_a = np.array([p["p_top1_arm"] for p in pos])
            hit_a = np.array([p["top1_arm_is_target"] for p in pos])
            hit_n = np.array([p["top1_none_is_target"] for p in pos])
            x_arm, x_none = nll[name][0][w["index"]], nll["none"][0][w["index"]]
            src, nw = none_w.get(w["index"], (None, None))
            text_b = w["text_seen"].encode("utf-8")
            tgt_b = tok_bytes([p["target_str"] for p in pos])
            first = text_b[: len(text_b) - len(tgt_b)]
            q = {
                "Q1_input": {"n_text": w["n_text"], "ntok": w["ntok"], "image_block": "<image>" in w["text_seen"],
                             "head": w["text_seen"][:70], "tail": w["text_seen"][-40:],
                             "ok": w["n_text"] == 512 and w["ntok"] == 511 and "<image>" not in w["text_seen"]},
                "Q2_targets": {"positions": [pos[0]["pos"], pos[-1]["pos"], len(pos)],
                               "targets_decode_to_window_tail": text_b.endswith(tgt_b),
                               "first_token_bytes": first.decode("utf-8", "replace"),
                               "cross_file": src, "target_ids_equal_other_file": (nw is not None and [p["target_id"] for p in pos]
                                                              == [p["target_id"] for p in nw["positions"]]),
                               "role": w["role"], "role_window_from_jsonl": roles[w["role"]],
                               "first_targets": [p["target_str"] for p in pos[:5]]},
                "Q3_logged_value": {"max_logp": float(max(lp_a.max(), lp_n.max())),
                                    "min_p_top1_minus_p_target": float((pt_a - np.exp(lp_a)).min()),
                                    "max_abs_ln_ptop1_minus_logp_where_hit": float(np.abs(np.log(pt_a[hit_a]) - lp_a[hit_a]).max()),
                                    "sum_neglogp_arm_minus_jsonl": float(-lp_a.sum() - x_arm),
                                    "sum_neglogp_none_minus_jsonl": float(-lp_n.sum() - x_none),
                                    "stored_nll_arm_minus_jsonl": float(w["nll_sum_arm"] - x_arm),
                                    "Y_stored": w["Y"], "Y_jsonl": float(Y[name][w["index"]]),
                                    "logp_none_equals_other_file": (nw is not None and np.array_equal(
                                        lp_n, np.array([p["logp_none"] for p in nw["positions"]]))),
                                    "position0_logp_arm_minus_none": float(lp_a[0] - lp_n[0])},
                "Q4_right_and_wrong": {"n_right_arm": int(hit_a.sum()), "n_right_none": int(hit_n.sum()),
                                       "n_right_stored": w["n_right"],
                                       "right": {k: w["right_example"][k] for k in ("pos", "target_str", "logp_none", "logp_arm",
                                                                                     "top1_arm", "p_top1_arm", "top1_arm_is_target")},
                                       "wrong": {k: w["wrong_example"][k] for k in ("pos", "target_str", "logp_none", "logp_arm",
                                                                                     "top1_arm", "p_top1_arm", "top1_arm_is_target")}}}
            q3 = q["Q3_logged_value"]
            q["Q2_targets"]["ok"] = (q["Q2_targets"]["positions"] == [0, 510, 511] and q["Q2_targets"]["targets_decode_to_window_tail"]
                                     and q["Q2_targets"]["target_ids_equal_other_file"] and w["index"] == roles[w["role"]]
                                     and w["index"] in ws and len(first) <= 16)
            q3["ok"] = (q3["max_logp"] <= 0 and q3["min_p_top1_minus_p_target"] >= -1e-6
                        and q3["max_abs_ln_ptop1_minus_logp_where_hit"] <= 1e-6
                        and abs(q3["sum_neglogp_arm_minus_jsonl"]) <= 5e-4 and abs(q3["sum_neglogp_none_minus_jsonl"]) <= 5e-4
                        and math.isclose(q3["Y_stored"], q3["Y_jsonl"], rel_tol=1e-4, abs_tol=1e-6)
                        and q3["logp_none_equals_other_file"])
            q4 = q["Q4_right_and_wrong"]
            q4["ok"] = (q4["n_right_arm"] == w["n_right"]["arm"] and q4["n_right_none"] == w["n_right"]["none"]
                        and q4["right"]["top1_arm_is_target"] and not q4["wrong"]["top1_arm_is_target"])
            out["windows"].append({"role": w["role"], "index": w["index"], **q,
                                   "all_ok": all(q[k]["ok"] for k in ("Q1_input", "Q2_targets", "Q3_logged_value", "Q4_right_and_wrong"))})
        report["files"][f"{kind}/{name}"] = out
report["all_ok"] = all(w["all_ok"] for f in report["files"].values() for w in f["windows"])
sha = L.write("sample_check.json", report)
for k, f in report["files"].items():
    for w in f["windows"]:
        q3 = w["Q3_logged_value"]
        print(k, w["role"], w["index"], "ok" if w["all_ok"] else "FAIL",
              {kk: w[kk]["ok"] for kk in ("Q1_input", "Q2_targets", "Q3_logged_value", "Q4_right_and_wrong")},
              f"sum-jsonl {q3['sum_neglogp_arm_minus_jsonl']:.2e} Y {q3['Y_stored']:.6f} pos0 {q3['position0_logp_arm_minus_none']:.1e}")
print("all ok:", report["all_ok"], "| sample_check.json sha256", sha)
