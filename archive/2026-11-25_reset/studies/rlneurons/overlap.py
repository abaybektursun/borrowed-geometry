"""RLN-1: per-pole change of the top-50 position set between two harvests (studies/rlneurons/SPEC.md).

    python3 -I overlap.py <out.json> <per_pole.npz> name=s3uri ... -- A:B A:C ...

Each s3uri is a harvest out dir holding topk/layer_LL.npz with tok[n, s, 50] (global corpus positions, -1 = unfilled).
One layer at a time is copied to a temporary directory and deleted. Numpy only. Fail loud.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

N_LAYERS, BAND = 32, 8


def layer(uri: str, l: int, tmp: pathlib.Path) -> np.ndarray:
    p = tmp / "x.npz"
    subprocess.run(["aws", "s3", "cp", f"{uri.rstrip('/')}/topk/layer_{l:02d}.npz", str(p), "--profile", "fuelos",
                    "--region", "us-east-1", "--only-show-errors"], check=True)
    tok = np.load(p)["tok"]
    p.unlink()
    assert tok.ndim == 3 and tok.shape[1:] == (2, 50), tok.shape
    return tok


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """filled-in-both minus the size of the intersection, per pole [n, 2]."""
    fa, fb = a >= 0, b >= 0
    inter = ((a[..., :, None] == b[..., None, :]) & fa[..., :, None] & fb[..., None, :]).any(-1).sum(-1)
    return np.minimum(fa.sum(-1), fb.sum(-1)) - inter


def main():
    out, pole_out = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    cut = rest.index("--")
    uris = dict(x.split("=", 1) for x in rest[:cut])
    pairs = [tuple(x.split(":")) for x in rest[cut + 1:]]
    assert all(a in uris and b in uris for a, b in pairs), "pair names must be among the harvests"
    per = {p: [] for p in pairs}
    with tempfile.TemporaryDirectory() as d:
        for l in range(N_LAYERS):
            toks = {k: layer(u, l, pathlib.Path(d)) for k, u in uris.items()}
            for a, b in pairs:
                per[(a, b)].append(changed(toks[a], toks[b]).astype(np.int16))
            print(f"layer {l}", {f"{a}:{b}": round(float(per[(a, b)][-1].mean()), 3) for a, b in pairs}, flush=True)
    res = {"harvests": uris, "pairs": {}}
    for (a, b), v in per.items():
        x = np.stack(v)                                     # [layer, neuron, sign]
        bands = [x[i:i + BAND].ravel() for i in range(0, N_LAYERS, BAND)]
        res["pairs"][f"{a}:{b}"] = {
            "band_mean": [float(q.mean()) for q in bands],
            "band_p05_p50_p95": [[float(np.percentile(q, t)) for t in (5, 50, 95)] for q in bands],
            "band_share_zero": [float((q == 0).mean()) for q in bands],
            "layer_mean": [float(x[i].mean()) for i in range(N_LAYERS)],
            "all_mean": float(x.mean()), "n_poles": int(x.size)}
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    np.savez_compressed(pole_out, **{f"{a}__{b}": np.stack(v) for (a, b), v in per.items()})


if __name__ == "__main__":
    main()
