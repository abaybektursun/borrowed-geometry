"""Export per-head data for the abay.tech blog scatter / ranking widgets.

Combines:
  - results/head_ablation/{copy,ar,ca_r90,addition}_s42.json  (192 heads × 4 tasks)
  - results/exaptation_table.json                              (named heads + probes)

Output: application/src/app/posts/borrowed-geometry/data/heads.json

Schema:
  {
    "tasks": ["copy","ar","ca_r90","addition"],
    "eval_lengths": {"copy": 30, "ar": 30, "ca_r90": 20, "addition": 30},
    "baselines": {...probe baselines from exaptation table...},
    "heads": [
       {
         "layer": 24, "head": 0,
         "txt_copy": float | null,
         "impact": {"copy": float, "ar": float, "ca_r90": float, "addition": float},
         "max_impact": float,
         "named": bool
       }, ...
    ],
    "named": [{layer, head, label, txt_copy, ratio, impact_max, top_task}]
  }
"""
import json
from pathlib import Path

ABL = Path("/Users/abaybektursun/projects/ntm-frozen-gemma-d4rl-s1337/results/head_ablation")
EXP = Path("/Users/abaybektursun/projects/ntm-frozen-gemma-d4rl-s1337/results/exaptation_table.json")
OUT = Path("/Users/abaybektursun/projects/abay.tech/application/src/app/posts/borrowed-geometry/data/heads.json")

EVAL_LEN = {"copy": "30", "ar": "30", "ca_r90": "20", "addition": "30"}


def main():
    exp = json.loads(EXP.read_text())
    baselines = exp["baselines"]

    # build (layer,head) -> {task: impact}
    by_head = {}
    for task, key in EVAL_LEN.items():
        d = json.loads((ABL / f"{task}_s42.json").read_text())
        for a in d["ablations"]:
            k = (a["layer_idx"], a["head"])
            by_head.setdefault(k, {})
            by_head[k][task] = float(a["impact"].get(key, 0.0))

    # named heads from exaptation table — pick highest-impact entry per (layer,head)
    named = {}
    for row in exp["table"]:
        k = (row["layer"], row["head"])
        cur = named.get(k)
        if cur is None or row["impact"] > cur["impact"]:
            txt = next((f["score"] for f in row["top_language_functions"] if f["function"] == "TxtCopy"), None)
            ratio = next((f["ratio_to_baseline"] for f in row["top_language_functions"] if f["function"] == "TxtCopy"), None)
            named[k] = {
                "layer": row["layer"], "head": row["head"],
                "task": row["task"], "impact": row["impact"],
                "txt_copy": txt, "ratio": ratio,
                "all_probe": row.get("all_probe_scores", {}),
            }

    # also pull TxtCopy for *all* heads if available — exaptation_table only has selected.
    # Use named-head probe for those, else null.
    heads = []
    for (layer, head) in sorted(by_head.keys()):
        impacts = by_head[(layer, head)]
        nm = named.get((layer, head))
        txt_copy = nm["all_probe"].get("copying") if nm else None
        max_imp = max(impacts.values())
        heads.append({
            "layer": layer,
            "head": head,
            "txt_copy": round(txt_copy, 4) if txt_copy is not None else None,
            "impact": {t: round(v, 4) for t, v in impacts.items()},
            "max_impact": round(max_imp, 4),
            "named": (layer, head) in named,
        })

    named_list = []
    for (layer, head), nm in sorted(named.items()):
        named_list.append({
            "layer": layer,
            "head": head,
            "label": f"L{layer}.{head}",
            "txt_copy": round(nm["txt_copy"], 4) if nm["txt_copy"] else None,
            "ratio": round(nm["ratio"], 2) if nm["ratio"] else None,
            "top_task": nm["task"],
            "top_impact": round(nm["impact"], 4),
        })

    payload = {
        "tasks": list(EVAL_LEN.keys()),
        "eval_lengths": {k: int(v) for k, v in EVAL_LEN.items()},
        "baselines": {k: round(v, 4) for k, v in baselines.items()},
        "heads": heads,
        "named": named_list,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {len(heads)} heads, {len(named_list)} named -> {OUT} ({OUT.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
