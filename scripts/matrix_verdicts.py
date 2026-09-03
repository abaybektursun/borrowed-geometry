"""MENDELEEV offline verdicts: pull each cell's `out/metrics.json` from S3, apply the frozen rules of
`infra/pg/matrix_core.py` (v3), and write `studies/lineage/cross-lineage/results/mendeleev_verdicts.json`
plus a markdown table. Pure python + numpy; runs locally (analysis of banked artifacts). GPU jobs never
compute verdicts — every threshold lives here and in the core.

  python scripts/matrix_verdicts.py --cells 2:S,2:K,...  --pull        # fetch metrics from S3 then score
  python scripts/matrix_verdicts.py --row 2                            # score every fetched cell of a row

Metrics layout (contract §5): metrics["cols"][col][model][half] = readout record
  {acc, n, floor, per_item, per_item_hash, pred, extra}; metrics["gates"]; metrics["binds"].
Cell artifacts are looked up by the roster's `artifact` field (an s3 prefix)."""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infra.pg import matrix_core as MC  # noqa: E402

ROSTER = ROOT / "studies/lineage/cross-lineage/results/mendeleev_roster.json"
CACHE = ROOT / "studies/lineage/cross-lineage/results/mdl_metrics"
OUT = ROOT / "studies/lineage/cross-lineage/results/mendeleev_verdicts.json"
FLOORS = {"S": 0.25, "S-k": 0.25, "F1": 0.25, "F2": 0.25, "F3": 0.5, "F4": 0.25, "F5": 0.25, "K": 0.25,
          "RFP": 0.27, "U": 0.25, "TQ": 0.25, "A": 0.0, "K-null": 0.25}
FORMATS = ["F1", "F2", "F3", "F4"]
HALVES = ["discovery", "confirmation"]


def pull(prefix: str, cell_id: str) -> pathlib.Path:
    dst = CACHE / cell_id.replace(":", "_") / "metrics.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", f"s3://pg-lineage-769063704696/{prefix}/out/metrics.json", str(dst),
                    "--profile", "fuelos", "--region", "us-east-1"], check=True)
    return dst


def load_cell(cell_id: str):
    p = CACHE / cell_id.replace(":", "_") / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def align(rec_a: dict, rec_b: dict):
    """Pair per-item vectors by hash (the alignment key); asserts identical item sets."""
    ha, hb = rec_a["per_item_hash"], rec_b["per_item_hash"]
    assert set(ha) == set(hb) and len(ha) == len(set(ha)), "item sets differ or contain duplicates"
    pos = {h: i for i, h in enumerate(hb)}
    b = np.asarray(rec_b["per_item"], float)[[pos[h] for h in ha]]
    return np.asarray(rec_a["per_item"], float), b


def lost_record(before: dict, after: dict, floor: float) -> dict:
    """margin lost with paired-item bootstrap of the lost margin (before − after)."""
    b, a = align(before, after)
    ml = MC.margin_lost(float(b.mean()), float(a.mean()), floor)
    bs = MC.bootstrap_fraction(b, a, b)          # x = before: diff = lost margin itself
    return {"acc_before": float(b.mean()), "acc_after": float(a.mean()), "floor": floor, **ml,
            "lost_abs_ci": bs["lost_ci"], "n": int(b.size)}


def behaviour_verdicts(m: dict, row: str) -> dict:
    cols = m["cols"]; out = {"row": row, "halves": {}}
    for half in HALVES:
        h = {}
        for col, floor in FLOORS.items():
            if col in cols and half in cols[col].get("before", {}) and half in cols[col].get("after", {}):
                h[col] = lost_record(cols[col]["before"][half], cols[col]["after"][half], floor)
        # gates
        g = m.get("gates", {})
        if "tokenizer" in g:
            tg = g["tokenizer"]
            h["tokenizer_gate"] = MC.tokenizer_gate(tg["letter_token_counts"], tg["healthy_argmax_in_letters_frac"],
                                                    tg["p_letter_before"], tg["p_letter_after"])
        if "K-null" in cols and "after" in cols["K-null"] and half in cols["K-null"]["after"]:
            h["K_null"] = MC.k_shuffle_null(cols["K-null"]["after"][half]["acc"])
        if "shell_parity" in g and half in g["shell_parity"]:
            sp = g["shell_parity"][half]
            h["shell_parity"] = MC.k_shell_parity(sp["K_text"], sp["K_shell"], sp["S_text"], sp["S_shell"])
        # H_split
        if "S" in h and "K" in h and np.isfinite(h["S"]["lost"]) and np.isfinite(h["K"]["lost"]):
            bS, aS = align(cols["S"]["before"][half], cols["S"]["after"][half])
            bK, aK = align(cols["K"]["before"][half], cols["K"]["after"][half])
            rng = np.random.default_rng(1337); n = bS.size; idx = rng.integers(0, n, size=(2000, n))
            mS = (bS.mean() - FLOORS["S"]); mK = (bK.mean() - FLOORS["K"])
            dS = (bS[idx].mean(1) - aS[idx].mean(1)) / mS; dK = (bK[idx].mean(1) - aK[idx].mean(1)) / mK
            diff_lo = float(np.percentile(dS - dK, 2.5))
            h["H_split"] = MC.split_verdict(h["S"]["lost"], h["K"]["lost"], diff_lo)
            h["H_split"]["p_wrong_side"] = float(((dS - dK) <= 0).mean())
        # formats
        fl = {f: h[f]["lost"] for f in FORMATS if f in h and np.isfinite(h[f]["lost"])}
        if fl and "H" in cols:
            ent = cols["H"]
            rep = None
            if "S-k" in h and "S" in h and np.isfinite(h["S-k"]["lost"]) and np.isfinite(h["S"]["lost"]):
                rep = MC.sk_repairable(h["S"]["lost"], h["S-k"]["lost"])   # S-k record = 0-shot
            on = h.get("tokenizer_gate", {}).get("after_on_format", True)
            h["H_format_stage"] = MC.format_verdict(fl, ent["after"][half]["extra"]["entropy_bits"],
                                                    ent["before"][half]["extra"]["entropy_bits"],
                                                    after_on_format=on, repairable=bool(rep))
        if "U" in cols and "shortcut" in cols["U"].get("before", {}):
            h["U_valid"] = MC.u_valid(cols["U"]["before"][half]["acc"], cols["U"]["before"]["shortcut"][half]["acc"])
        if "A" in h and "S" in h and "TQ" in h and "K" in h and all(np.isfinite(h[c]["lost"]) for c in ("A", "S", "TQ", "K")):
            h["task_pattern"] = MC.task_pattern(h["A"]["lost"], h["S"]["lost"], h["TQ"]["lost"], h["K"]["lost"])
        if "ppl" in cols:
            r = cols["ppl"]["after"]["ppl"] / cols["ppl"]["before"]["ppl"]
            h["ppl_ratio"] = {"ratio": float(r), "fluency_broken": bool(r > 20)}
        out["halves"][half] = h
    return out


def graft_verdicts(m: dict, row: str) -> dict:
    c = m["controls"]; out = {"row": row}
    out["gate"] = MC.graft_identity_gate(c["selfgraft_item_match_frac"], c["selfgraft_max_abs_dlogit"],
                                         c["donorhead_item_match_frac"], c["donorhead_max_abs_dlogit"], c["R_G_last_recipient_head"])
    T = MC.threshold_T(MC.null_spread(c["null_Rs"])); out["T_G"] = T
    for half in HALVES:
        if half not in m["curves"]:
            continue
        cv = m["curves"][half]
        out[half] = MC.reader_verdict(cv["layers"], cv["R_G"], T, m["n_layers"])
        if "D_G" in cv:
            out[half]["D_G"] = cv["D_G"]
    if "transplant" in m:
        t = m["transplant"]
        out["W_wiring"] = MC.transplant_wiring_gate(t["R_prefix_Llo"], t["R_G_Llo"])
        out["W"] = MC.weight_band_verdict(t["R_band"], t["R_band_tail"]) if out["W_wiring"]["gate"] == "VALID" else {"verdict": "VOID-wiring"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="")
    ap.add_argument("--row", default="")
    ap.add_argument("--pull", action="store_true")
    a = ap.parse_args()
    roster = json.loads(ROSTER.read_text())
    by_id = {c["id"]: c for c in roster["cells"]}
    ids = [x for x in a.cells.split(",") if x] or [c["id"] for c in roster["cells"] if c["row"] == a.row and c.get("artifact")]
    verdicts = json.loads(OUT.read_text()) if OUT.exists() else {}
    for cid in ids:
        c = by_id[cid]
        if a.pull:
            assert c.get("artifact"), f"{cid} has no artifact handle"
            pull(c["artifact"], cid)
        m = load_cell(cid)
        if m is None:
            print(f"{cid}: no metrics cached"); continue
        kind = m.get("kind", "behaviour")
        verdicts[cid] = behaviour_verdicts(m, c["row"]) if kind == "behaviour" else (
            graft_verdicts(m, c["row"]) if kind == "graft" else {"row": c["row"], "kind": kind, "raw": True})
        print(cid, json.dumps({k: v for k, v in verdicts[cid].items() if k != "halves"})[:200])
    OUT.write_text(json.dumps(verdicts, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
