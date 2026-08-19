"""MENDEL §9 dry-run gate — MN-5's ladder rules.

The arm's failure mode is a leaky split or a learner that fits the split. Both are pinned, plus
the degenerate case where the training half has only one class (which a threshold rule must
survive rather than crash on).
"""
import numpy as np
import pytest

from infra.aws_pg.jobs import mendel_mn5_ladder as J


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------
def test_split_is_deterministic_and_content_addressed():
    """Determinism is the claim: the same unit id always lands on the same side, with no PRNG
    state involved. The salt must actually enter the hash, checked over enough salts that a
    coincidental collision cannot make the assertion vacuous."""
    assert J.unit_split("ft-vqav2") == J.unit_split("ft-vqav2")
    sides = {J.unit_split("ft-vqav2", salt=f"salt-{i}") for i in range(12)}
    assert sides == {"train", "test"}, sides


def test_split_puts_every_cell_of_a_unit_on_one_side():
    """The whole point of splitting by UNIT: a fine-tune contributes up to four faculty cells and
    they share one dW, so a cell-level split would put the same weight-delta on both sides of the
    firewall and every tier would leak."""
    unit = "ft-textvqa"
    sides = {J.unit_split(unit) for _ in ("caption", "ocr", "reading", "vqa")}
    assert len(sides) == 1


def test_split_is_roughly_balanced_over_the_real_roster():
    units = ["ft-ai2d", "ft-aokvqa-da", "ft-aokvqa-mc", "ft-coco35l", "ft-cococap", "ft-docvqa",
             "ft-gqa", "ft-infovqa", "ft-nlvr2", "ft-ocrvqa", "ft-okvqa", "ft-refcoco-seg",
             "ft-rsvqa-hr", "ft-rsvqa-lr", "ft-scicap", "ft-science-qa", "ft-screen2words",
             "ft-stvqa", "ft-tallyqa", "ft-textcaps", "ft-textvqa", "ft-vizwizvqa", "ft-vqav2",
             "ft-widgetcap"]
    n_train = sum(1 for u in units if J.unit_split(u) == "train")
    assert 6 <= n_train <= 18, n_train           # not degenerate; exact balance is not required


# ---------------------------------------------------------------------------
# Tier -1
# ---------------------------------------------------------------------------
def test_majority_rule_picks_the_train_majority():
    assert J.majority_rule(["retained"] * 9 + ["not_retained"]) == "retained"
    assert J.majority_rule(["not_retained"] * 3 + ["retained"]) == "not_retained"


def test_majority_rule_refuses_an_empty_training_set():
    with pytest.raises(AssertionError, match="non-empty training set"):
        J.majority_rule([])


# ---------------------------------------------------------------------------
# Tier 0
# ---------------------------------------------------------------------------
def test_threshold_rule_finds_a_separable_feature():
    x = [1.0, 2.0, 3.0, 10.0, 11.0, 12.0]
    y = ["retained"] * 3 + ["not_retained"] * 3
    rule = J.threshold_rule(x, y)
    assert rule["train_acc"] == 1.0
    assert J.apply_threshold(rule, [1.5, 11.5]).tolist() == ["retained", "not_retained"]


def test_threshold_rule_learns_nothing_from_an_uninformative_feature():
    """A feature uncorrelated with the label must not reach perfect train accuracy; if it does,
    the learner is fitting the split rather than the phenomenon."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    y = ["retained" if i % 2 else "not_retained" for i in range(40)]
    assert J.threshold_rule(x, y)["train_acc"] < 0.85


def test_threshold_rule_survives_a_single_class_training_half():
    """With 80% 'retained' outcomes a random split can easily hand the learner one class. That must
    degenerate to a constant predictor, not crash and not invent a second class."""
    rule = J.threshold_rule([1.0, 2.0, 3.0], ["retained"] * 3)
    assert rule["degenerate"] and rule["high_class"] == "retained"
    assert J.apply_threshold(rule, [0.0, 99.0]).tolist() == ["retained", "retained"]


def test_threshold_rule_is_deterministic_under_ties():
    x = [1.0, 1.0, 2.0, 2.0]
    y = ["retained", "not_retained", "retained", "not_retained"]
    assert J.threshold_rule(x, y) == J.threshold_rule(x, y)


def test_threshold_rule_refuses_a_degenerate_training_size():
    with pytest.raises(AssertionError, match=">=2 training units"):
        J.threshold_rule([1.0], ["retained"])
