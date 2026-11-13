"""RLN-2 §5: per-neuron statistics from the job's moments files. python3 -I analyze2.py <dir with moments_*.npz> <out.json>"""
import json, sys, pathlib
import numpy as np
d, out = pathlib.Path(sys.argv[1]), sys.argv[2]
BAND = 8
def stats(a):
    n = np.asarray(a["n"], np.float64).reshape(-1, 1); mx, my = a["s_x"] / n, a["s_y"] / n
    vx, vy = a["s_xx"] / n - mx * mx, a["s_yy"] / n - my * my
    cov = a["s_xy"] / n - mx * my
    return {"r": cov / np.sqrt(np.maximum(vx * vy, 1e-300)), "slope": cov / np.maximum(vx, 1e-300),
            "sd_ratio": np.sqrt(np.maximum(vy, 0) / np.maximum(vx, 1e-300)), "mean_shift_sd": (my - mx) / np.sqrt(np.maximum(vx, 1e-300))}
q = lambda v: [float(np.percentile(v, t)) for t in (1, 5, 50, 95, 99)]
res = {}
for s in ("C", "Mrl", "Mbase"):
    a = dict(np.load(d / f"moments_{s}.npz")); st = stats(a)
    assert len(set(a["n"].tolist())) == 1; a["n"] = a["n"][0]
    fx, fy, fxy = (a["f_" + k].astype(np.float64) for k in ("x", "y", "xy"))
    jac = fxy / np.maximum(fx + fy - fxy, 1); lr = np.log2((fy + 1) / (fx + 1)); ok = (fx + fy) >= 50
    r = {"n_tokens": int(a["n"]), "bands": []}
    for b in range(0, a["s_x"].shape[0], BAND):
        sl = slice(b, b + BAND); o = ok[sl]
        r["bands"].append({"layers": [b, b + BAND - 1],
            "r_p01_05_50_95_99": q(st["r"][sl]), "one_minus_r_mean": float((1 - st["r"][sl]).mean()),
            "slope_p": q(st["slope"][sl]), "sd_ratio_p": q(st["sd_ratio"][sl]), "mean_shift_sd_p": q(st["mean_shift_sd"][sl]),
            "share_r_below_0.9": float((st["r"][sl] < 0.9).mean()), "share_r_below_0.99": float((st["r"][sl] < 0.99).mean()),
            "fire_rate_base": float(fx[sl].sum() / (a["n"] * fx[sl][..., 0].size * 2)), "fire_rate_rl": float(fy[sl].sum() / (a["n"] * fx[sl][..., 0].size * 2)),
            "eligible_poles": int(o.sum()), "jaccard_p": q(jac[sl][o]), "log2_rate_ratio_p": q(lr[sl][o]),
            "share_rate_x2_up": float((lr[sl][o] >= 1).mean()), "share_rate_x2_down": float((lr[sl][o] <= -1).mean())})
    res[s] = r
    np.savez_compressed(pathlib.Path(out).with_suffix(f".{s}.npz"), r=st["r"].astype(np.float32), slope=st["slope"].astype(np.float32),
                        sd_ratio=st["sd_ratio"].astype(np.float32), jac=jac.astype(np.float32), log2_rate_ratio=lr.astype(np.float32), fx=fx.astype(np.int32), fy=fy.astype(np.int32))
pathlib.Path(out).write_text(json.dumps(res, indent=1))
for s, r in res.items():
    print(s, r["n_tokens"])
    for b in r["bands"]:
        print("  L%02d-%02d r p1/5/50 %.4f %.4f %.4f | <0.9 %.4f <0.99 %.3f | slope50 %.3f sd50 %.3f | rate base %.5f rl %.5f | jac p5/50 %.3f %.3f | lr p5/50/95 %+.2f %+.2f %+.2f | x2up %.4f x2down %.4f" % (
            *b["layers"], *b["r_p01_05_50_95_99"][:3], b["share_r_below_0.9"], b["share_r_below_0.99"], b["slope_p"][2], b["sd_ratio_p"][2],
            b["fire_rate_base"], b["fire_rate_rl"], b["jaccard_p"][1], b["jaccard_p"][2], b["log2_rate_ratio_p"][1], b["log2_rate_ratio_p"][2], b["log2_rate_ratio_p"][3], b["share_rate_x2_up"], b["share_rate_x2_down"]))
