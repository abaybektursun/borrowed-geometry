"""Export OGBench training/eval curves for the blog.

Emits two JSONs: scene_curves.json (scene-play-task1, the SOTA win) and
cube_curves.json (cube-double-task1, the substrate-isolation result).
"""
import json
from pathlib import Path

ROOT = Path("/Users/abaybektursun/projects/ntm-frozen-gemma/results/ogbench")
OUT_DIR = Path("/Users/abaybektursun/projects/abay.tech/application/src/app/posts/borrowed-geometry/data")

JOBS = {
    "scene_curves.json": {
        "task_suffix": "scene",
        "conditions": {
            "L24": {"label": "Pretrained Gemma L24", "seeds": [42, 1337, 2024]},
            "NC1": {"label": "Random-init Gemma L24", "seeds": [42, 1337, 2024]},
        },
    },
    "cube_curves.json": {
        "task_suffix": "cube",
        "conditions": {
            "L26": {"label": "Pretrained Gemma L26", "seeds": [42, 1337, 2024]},
            "L24": {"label": "Pretrained Gemma L24", "seeds": [42, 1337, 2024]},
            "NC1": {"label": "Random-init Gemma L26", "seeds": [42, 1337, 2024]},
        },
    },
}


def load_curve(stem: str):
    path = ROOT / f"{stem}.json"
    if not path.exists():
        return None
    j = json.loads(path.read_text())
    evals = j.get("eval", [])
    return [
        {"iter": int(e["iteration"]), "success": float(e["success_rate"])}
        for e in evals
    ]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, spec in JOBS.items():
        out = {"conditions": []}
        for cond_id, meta in spec["conditions"].items():
            per_seed = []
            for s in meta["seeds"]:
                curve = load_curve(f"{cond_id}_{spec['task_suffix']}_s{s}")
                if curve is None:
                    print(f"  missing {cond_id}_{spec['task_suffix']}_s{s}")
                    continue
                per_seed.append({"seed": s, "curve": curve})
            out["conditions"].append({
                "id": cond_id,
                "label": meta["label"],
                "seeds": per_seed,
            })
        path = OUT_DIR / fname
        path.write_text(json.dumps(out, separators=(",", ":")))
        total_pts = sum(len(s["curve"]) for c in out["conditions"] for s in c["seeds"])
        print(f"wrote {len(out['conditions'])} conditions, {total_pts} eval pts -> {path} ({path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
