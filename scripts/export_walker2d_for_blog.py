"""Export selected walker2d trajectories as compact JSON for the abay.tech blog.

Reads .npz files (qpos arrays) and writes:
  - {slug}.json  per-episode payload
  - index.json   manifest

Schema (per episode):
  {
    "slug": str,
    "label": str,
    "seed": int,
    "iter": int,
    "score": float,
    "length": int,
    "frames": flat float32 array of length 9*N (qpos),
    "n_frames": int,
    "dt": float        # env step seconds, walker2d-v2 = 0.008 * frame_skip(4) = 0.032
  }
"""
import json
from pathlib import Path

import numpy as np

OUT = Path("/Users/abaybektursun/projects/abay.tech/application/public/data/walker2d")
ROOT = Path("/Users/abaybektursun/projects/ntm-frozen-gemma-d4rl-s1337/runs")
DT = 0.008 * 4  # walker2d frame_skip default

EPISODES = [
    {
        "slug": "best-s1337",
        "label": "Best · seed 1337",
        "path": ROOT / "GemmaDT_walker2d_s1337/renders/iter_099999/ep00_len1001_score78.7.npz",
        "seed": 1337, "iter": 99999,
    },
    {
        "slug": "best-s42",
        "label": "Best · seed 42",
        "path": ROOT / "GemmaDTFast_walker2d_s42/renders/iter_050000/ep00_len1001_score77.9.npz",
        "seed": 42, "iter": 50000,
    },
    {
        "slug": "best-s2024",
        "label": "Best · seed 2024",
        "path": ROOT / "GemmaDTFast_walker2d_s2024/renders/iter_080000/ep00_len1001_score79.1.npz",
        "seed": 2024, "iter": 80000,
    },
    {
        "slug": "early-s42",
        "label": "Mid-training · seed 42 · 10k steps",
        "path": ROOT / "GemmaDTFast_walker2d_s42/renders/iter_010000/ep00_len796_score53.5.npz",
        "seed": 42, "iter": 10000,
    },
    {
        "slug": "fall-s42",
        "label": "Catastrophic fall · seed 42 · 60k steps",
        "path": ROOT / "GemmaDTFast_walker2d_s42/renders/iter_060000/ep00_len128_score4.2.npz",
        "seed": 42, "iter": 60000,
    },
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for ep in EPISODES:
        d = np.load(ep["path"], allow_pickle=False)
        qpos = d["qpos"].astype(np.float32)
        score = float(d["normalized_score"]) if "normalized_score" in d.files else float(d["ep_return"])
        payload = {
            "slug": ep["slug"],
            "label": ep["label"],
            "seed": ep["seed"],
            "iter": ep["iter"],
            "score": round(score, 2),
            "ep_return": round(float(d["ep_return"]), 2),
            "length": int(qpos.shape[0]),
            "n_frames": int(qpos.shape[0]),
            "dt": DT,
            "frames": qpos.flatten().round(5).tolist(),
        }
        out_path = OUT / f"{ep['slug']}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")))
        size_kb = out_path.stat().st_size / 1024
        print(f"  {ep['slug']:14s}  score={score:6.2f}  len={qpos.shape[0]:4d}  {size_kb:5.1f} KB")
        manifest.append({
            "slug": ep["slug"],
            "label": ep["label"],
            "seed": ep["seed"],
            "iter": ep["iter"],
            "score": payload["score"],
            "ep_return": payload["ep_return"],
            "length": payload["length"],
        })
    (OUT / "index.json").write_text(json.dumps({"episodes": manifest}, indent=2))
    print(f"wrote {len(manifest)} episodes -> {OUT}")


if __name__ == "__main__":
    main()
