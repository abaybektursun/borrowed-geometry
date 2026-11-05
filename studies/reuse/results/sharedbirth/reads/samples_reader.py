"""SPEC11 sharedbirth: the reader's sample check (Opus 5.5, 2026-11-02). For every row of samples/arms.jsonl on every load: the npz of the same
unit holds the same contexts in the same order with the same a_before, a_after and per-context fall; the prompt ends with the marked token;
the sign-adjusted silu(g)*u from the npz equals a_before (the scored quantity is the pole's activation). Output: samples_reader.json."""
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RUN = HERE.parent / "1"
out = {"per_load": {}, "examples": []}
silu = lambda x: x / (1 + np.exp(-x))
for d in sorted(RUN.glob("t*")):
    n_rows = n_ctx = n_tail = 0
    mx_b = mx_a = mx_f = mx_gu = 0.0
    units = set()
    for line in open(d / "samples" / "arms.jsonl"):
        s = json.loads(line)
        units.add(s["unit"])
        z = np.load(d / "falls" / f"{s['unit']}.npz")
        assert [str(x) for x in z["arm"]] == [s["arm"]], (d.name, s["unit"], "arm differs")
        tok = z["tok"].tolist()
        b = z["a_before"].astype(np.float64)
        a = z["a_after"][0].astype(np.float64)
        sign = 1.0 if str(z["pole"]).endswith("+") else -1.0
        gu = sign * silu(z["g_before"][:, 0].astype(np.float64)) * z["u_before"][:, 0].astype(np.float64)
        mx_gu = max(mx_gu, float(np.max(np.abs(gu - b) / np.maximum(np.abs(b), 1e-3))))
        assert len(s["contexts"]) == len(tok), (d.name, s["unit"], "context count differs")
        for i, c in enumerate(s["contexts"]):
            assert c["tok"] == tok[i], (d.name, s["unit"], i, "context order differs")
            mx_b = max(mx_b, abs(c["a_before"] - b[i]))
            mx_a = max(mx_a, abs(c["a_after"] - a[i]))
            if b[i] > 0:
                mx_f = max(mx_f, abs(c["fall"] - (b[i] - a[i]) / b[i]))
            n_tail += int(c["prompt"].endswith(c["marked_token"]))
            n_ctx += 1
        jf = s["job_fall"]["mean"]
        p = b > 0
        mx_f = max(mx_f, abs(jf - float(np.mean((b[p] - a[p]) / b[p]))))
        n_rows += 1
    out["per_load"][d.name] = {"rows": n_rows, "units": len(units), "contexts": n_ctx, "prompt_ends_with_marked_token": n_tail,
                               "max_abs_a_before_diff": mx_b, "max_abs_a_after_diff": mx_a, "max_abs_fall_diff": mx_f,
                               "max_rel_signed_silu_g_u_minus_a_before": mx_gu}
# two worked examples: one J-side and one K-side row of the same case at T_13, and one at T_10
for load, unit_pref in (("t13", "L06N10970-__c3"), ("t10", None)):
    rows = [json.loads(l) for l in open(RUN / load / "samples" / "arms.jsonl")]
    if unit_pref is None:
        unit_pref = rows[0]["unit"].rsplit("__", 1)[0]
    for s in rows:
        if s["unit"].startswith(unit_pref + "__"):
            c = s["contexts"][0]
            out["examples"].append({"load": load, "unit": s["unit"], "arm": s["arm"], "job_fall": s["job_fall"]["mean"], "tok": c["tok"],
                                    "marked_token": c["marked_token"], "prompt_tail": c["prompt"][-120:], "a_before": c["a_before"], "a_after": c["a_after"], "fall": c["fall"]})
(HERE / "samples_reader.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["per_load"], indent=1))
for e in out["examples"]:
    print(e["load"], e["unit"], f"job fall {e['job_fall']:.3f}", e["tok"], repr(e["marked_token"]), f"a {e['a_before']:.3f} -> {e['a_after']:.3f} fall {e['fall']:.3f}", "|", repr(e["prompt_tail"][-70:]))
