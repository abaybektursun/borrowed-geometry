"""Items of mechanics NEXT item 0, the control forward (studies/mechanics/NEXT.md, item 0): the screen instrument
(infra/aws_pg/jobs/neurons_screen.py) on run 1's 512 repeated sequences with four second passes (repeat, shuffled, reversed, a low-loss natural
passage) and run 1's set A, the loss logged per position. Every value comes from run 1's metrics.json; nothing is typed by hand.
    python3 -I studies/mechanics/scripts/next0_control_forward/items.py --out <items.json>
The natural pool: the first `half` tokens of 2 x n_seq harvest windows drawn by default_rng(4) (run 1's natural-window seed); the job keeps the
n_seq with the lowest loss read alone (NEXT: "a low-loss natural passage"). Not launched.
"""
import argparse
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[4]
RUN1 = REPO / "studies/mechanics/results/screen/1/metrics.json"


def build(m: dict) -> dict:
    p, b = m["plan"], m["bank"]
    assert m["status"] == "done" and b["branch"] == m["revision"], "run 1's record is not a finished T_15 screen"
    pool = np.sort(np.random.default_rng(4).choice(b["n_windows"], 2 * p["n_seq"], replace=False)) * b["window"]
    return {"instrument": "screen", "model": {"key": "O7", "repo": m["download"]["repo"], "revision": m["revision"]},
            "corpus": {"tokname": "olmo3", "tokens_sha256": b["tokens_sha256"], "s3": m["corpus"]}, "hw": b["window"], "length": None,
            "bos": m["bos"], "n_seq": p["n_seq"], "half": p["half"], "kinds": ["repeat", "shuffled", "reversed", "natural", "A"],
            "vocab": {"n_top": p["n_top_excl"]}, "natural_pool": pool.tolist(), "early": p["early"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    items = build(json.loads(RUN1.read_text()))
    pathlib.Path(ap.parse_args().out).write_text(json.dumps(items, indent=1))
    print(f"items: {items['n_seq']} rows x {len(items['kinds'])} kinds, pool {len(items['natural_pool'])} passages, {items['model']['revision']}")
