"""The scripted arms on `check` (JOURNAL.md 2026-11-10), from their stored item rows.

    python arms_1m.py <explore_pre_1 out/> <m1m_grad_1 out/> <m1m_random_1 out/> <m1m_lora_svd_1 out/> \
        <m1m_lora_lr1e-4_1 out/> <explore_pre_2 out/> <matched_1 out/> \
        <m8m_random_ce_1 out/> <m8m_random_1 out/> <m1m_lora_lr3e-4_1 out/> <m1m_grad_lr1e-4_1 out/> \
        <m1m_lora_attn_1 out/> <m1m_lora_mlp_1 out/> <m1m_lora_l8_15_1 out/> <components_1 out/> > arms_1m.json

Each out/ is a local copy of s3://pg-lineage-769063704696/results/bytegraft/explore/<run>/out/ holding S_check/items.parquet and
check/1/items.parquet (explore_pre_1: S_check only; explore_pre_2: check/3, its standing commit). C is the mean over tasks of the
percent correct, as the scorer computes it. The intervals use `pair` of `results/explore_pre_2/check_gain.py`: a paired bootstrap over
items within each task, 10,000 draws, one generator seeded 20261105, used in the order written below. Runs were added in three steps
(the first three arms; the LoRA arm in PEFT's form; on 2026-11-10 afternoon the 8.5M random arms, the second rates, the LoRA subsets
and components_1's committed top-32 refit), each after the last, so the values written before stay as they were.
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "explore_pre_2"))
from check_gain import SEED, pair, rows, score  # noqa: E402

ARMS = ("m1m_grad_1", "m1m_random_1", "m1m_lora_svd_1")
LORA = "m1m_lora_lr1e-4_1"
LATER = ("m8m_random_ce_1", "m8m_random_1", "m1m_lora_lr3e-4_1", "m1m_grad_lr1e-4_1", "m1m_lora_attn_1", "m1m_lora_mlp_1",
         "m1m_lora_l8_15_1", "components_1")


def main() -> None:
    assert len(sys.argv) == 16, "fifteen out/ folders, in the order of the docstring"
    s_dir, *arm_dirs = (x.rstrip("/") for x in sys.argv[1:5])
    lora_dir, editor_dir, matched_dir = (x.rstrip("/") for x in sys.argv[5:8])
    later_dirs = [x.rstrip("/") for x in sys.argv[8:16]]
    rng = np.random.default_rng(SEED)
    s = rows(f"{s_dir}/S_check/items.parquet")
    out = {"items": len(s), "S": round(score(s), 3), "runs": {}}
    arm = {}
    for name, d in zip(ARMS, arm_dirs):
        assert rows(f"{d}/S_check/items.parquet").equals(s), f"{name} read S on other check rows"
        arm[name] = rows(f"{d}/check/1/items.parquet")
        out["runs"][name] = {"C": round(score(arm[name]), 3), "vs_S": pair(s, arm[name], rng)}
    out["m1m_grad_1_minus_m1m_random_1"] = pair(arm["m1m_random_1"], arm["m1m_grad_1"], rng)
    out["m1m_lora_svd_1_minus_m1m_random_1"] = pair(arm["m1m_random_1"], arm["m1m_lora_svd_1"], rng)
    for name, d in ((LORA, lora_dir), ("explore_pre_2", editor_dir), ("matched_1", matched_dir)):
        assert rows(f"{d}/S_check/items.parquet").equals(s), f"{name} read S on other check rows"
    arm[LORA] = rows(f"{lora_dir}/check/1/items.parquet")
    editor, matched = rows(f"{editor_dir}/check/3/items.parquet"), rows(f"{matched_dir}/check/1/items.parquet")
    out["runs"][LORA] = {"C": round(score(arm[LORA]), 3), "vs_S": pair(s, arm[LORA], rng)}
    out[f"{LORA}_minus_m1m_grad_1"] = pair(arm["m1m_grad_1"], arm[LORA], rng)
    out[f"{LORA}_minus_matched_1"] = pair(matched, arm[LORA], rng)
    out[f"{LORA}_minus_explore_pre_2"] = pair(editor, arm[LORA], rng)

    # added 2026-11-10 afternoon: each run against S in LATER's order, then the pairs, "a_minus_b" = a's C minus b's on the same items
    for name, d in zip(LATER, later_dirs):
        assert rows(f"{d}/S_check/items.parquet").equals(s), f"{name} read S on other check rows"
        arm[name] = rows(f"{d}/check/1/items.parquet")
        out["runs"][name] = {"C": round(score(arm[name]), 3), "vs_S": pair(s, arm[name], rng)}
    other = {"matched_1": matched, "explore_pre_2": editor, **arm}
    for a, b in (("m8m_random_1", "matched_1"), ("m8m_random_1", "explore_pre_2"), ("m8m_random_1", "m8m_random_ce_1"),
                 ("m8m_random_ce_1", "matched_1"),
                 ("m1m_lora_lr3e-4_1", LORA), ("m1m_grad_lr1e-4_1", "m1m_grad_1"), (LORA, "m1m_grad_lr1e-4_1"),
                 ("m1m_lora_l8_15_1", LORA), ("components_1", "explore_pre_2"), ("components_1", "m1m_lora_l8_15_1")):
        out[f"{a}_minus_{b}"] = pair(other[b], other[a], rng)
    out["per_task"] = {name: {t: round(float(100 * v), 2) for t, v in r.reindex(s.index).groupby(s["task"])["correct"].mean().items()}
                       for name, r in (("S", s), *arm.items())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
