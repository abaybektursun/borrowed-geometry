"""G-SCALE for the session-2 (Qwen2.5-14B, O3) family, predicted from GB-3's banked per-window NLL.

SPEC §6.1 (SPEC.md:991): G-SCALE = c_D(band) / max_s c_D(haar_s), pass iff 5 <= value <= 500
(infra/pg/realizednull_core.py:41 SCALE_RANGE); a fail is RUN-DOES-NOT-COUNT (SPEC.md:1068).
Y(arm, w) = (NLL_sum(arm, w) - NLL_sum(none, w)) / ntok(w), as N5's Y_of; c = mean of Y over the D windows.
band = core32 (O3 census core); haar_s = haar32_s0..s2, GB-3's frames (default_rng(1337)), which q14_full reuses.
Run from the repository root:  python3 -I studies/realizednull/results/q14_gscale_prediction/gscale.py
"""
import hashlib
import json

HERE = "studies/realizednull/results/q14_gscale_prediction"
INPUT = f"{HERE}/v1abl_window_nll.json"
SOURCE = "s3://pg-lineage-769063704696/results/gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json"
REGISTRY = "infra/vast/cells/realizednull_q14_inputs.json"
KEY = "gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json"
FLOOR, CEILING = 5.0, 500.0

raw = open(INPUT, "rb").read()
sha = hashlib.sha256(raw).hexdigest()
registered = json.load(open(REGISTRY))["sha256"][KEY]
assert sha == registered, (sha, registered)

pw = json.loads(raw)["per_window"]
none = pw["none"]
n = len(none["nll"])
assert n == 98, n


def Y(arm):
    a = pw[arm]
    assert a["ntok"] == none["ntok"], arm
    return [(a["nll"][w] - none["nll"][w]) / none["ntok"][w] for w in range(n)]


def c(arm, ws):
    y = Y(arm)
    return sum(y[w] for w in ws) / len(ws)


splits = {
    "D_64_97": ("D = windows 64-97 (P7; q14_full n_construct 64); the registered D", range(64, 98)),
    "D_32_97": ("D = windows 32-97 (frozen SPEC §4.2 split, before P7)", range(32, 98)),
    "R_0_97": ("windows 0-97 (R)", range(0, 98)),
}
out = {}
for key, (what, ws) in splits.items():
    ws = list(ws)
    band = c("core32", ws)
    haar = [c(f"haar32_s{s}", ws) for s in range(3)]
    g = band / max(haar)
    out[key] = {"what": what, "n_windows": len(ws), "c_band_core32": band, "c_haar32_s0_s2": haar,
                "c_haar_max": max(haar), "g_scale": g, "passes": FLOOR <= g <= CEILING}
    print(f"{key}: c(band) {band:.6f}, c(haar s0-s2) {', '.join(f'{h:.6f}' for h in haar)}, G-SCALE {g:.4f}, "
          f"passes [{FLOOR:g}, {CEILING:g}]: {FLOOR <= g <= CEILING}")

result = {
    "what": "G-SCALE for session 2 (Qwen2.5-14B, O3) predicted from GB-3's banked per-window NLL; not a session-2 measurement",
    "rule": "c_D(band) / max_s c_D(haar_s), pass iff in [5, 500]; fail -> RUN-DOES-NOT-COUNT (SPEC.md:991, :1068)",
    "units": "c is mean per-token NLL change over the windows, nats per token",
    "floor": FLOOR, "ceiling": CEILING,
    "input": {"path": INPUT, "sha256": sha, "registered_sha256": registered, "registered_in": REGISTRY,
              "source": SOURCE},
    "arms": {"band": "core32", "haar": ["haar32_s0", "haar32_s1", "haar32_s2"]},
    "note": "q14_full adds Haar s3-s4; a new draw can only raise max_s c_D(haar_s) and so lower G-SCALE. "
            "The prediction assumes q14_full reproduces GB-3's per-window NLL exactly on windows 64-97.",
    "splits": out,
}
with open(f"{HERE}/gscale.json", "w") as f:
    json.dump(result, f, indent=1)
    f.write("\n")
print("wrote", f"{HERE}/gscale.json")
