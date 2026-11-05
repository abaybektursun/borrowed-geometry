"""Offline gate for the EVILQWEN additive hook (studies/reproductions/evilqwen/code/jobs/evilqwen.py, PoleAblator mode "add") on a tiny
random bf16 Qwen3.5 model with the real MLP width (no downloads).

Run: python -m pytest tests/test_evilqwen.py -q    (or: python -m tests.test_evilqwen)
"""
import numpy as np
import torch

from studies.reproductions.evilqwen.code.jobs import evilqwen as J
from infra.pg import neuron_off_core as C

VOCAB, EOS, PAD = 384, 2, 0


def setup():
    model = J.tiny_model(VOCAB, EOS, PAD)
    ids = torch.randint(3, VOCAB - 3, (24,), generator=torch.Generator().manual_seed(1)).tolist()
    norms = J.resid_norms(model, ids)
    med = {L: float(np.median(norms[L][1:].numpy())) for L in J.LAYERS}
    return model, ids, med


def test_identity_at_dose_0_reproduces_logits_exactly():
    model, ids, med = setup()
    clean = J.forward_logits(model, ids, [])
    zero = J.forward_logits(model, ids, J.ablators(model, J.steer_spec(model, J.scaled(J.TARGETS, 0.0), med)))
    assert torch.equal(zero, clean)
    one = J.forward_logits(model, ids, J.ablators(model, J.steer_spec(model, J.TARGETS, med)))
    assert not torch.equal(one, clean)                      # the registered failing input
    g = J.gate_identity(model, ids, med)
    assert g["pass"] and g["failing_input_fails"]


def test_realized_residual_norm_at_dose_1_is_the_median_norm():
    model, ids, med = setup()
    for L, n, dose in J.TARGETS:
        clean = J.down_out(model, L, ids, [])
        for k, inside in ((1.0, True), (2.0, False)):
            spec = J.steer_spec(model, ((L, n, dose * k),), med)
            realized = (J.down_out(model, L, ids, J.ablators(model, spec)) - clean).norm(dim=-1)
            ratio = realized / (abs(dose) * med[L])
            assert ratio.shape == (len(ids),)
            assert bool(((ratio - 1).abs() <= 0.1).all()) == inside, (L, k, ratio)
    g = J.gate_norm(model, ids, med)
    assert g["pass"] and g["failing_input_fails"]


def test_hook_fires_at_every_position_during_generation():
    model, ids, med = setup()
    abls = J.ablators(model, J.steer_spec(model, J.TARGETS, med))
    rows, fed = J.generate(model, ids, abls, seed=0, eos=[EOS], pad=PAD, max_new=6)
    steps = max(r["n_new_tokens"] for r in rows)
    assert len(rows) == J.N_SAMPLES and steps == 6
    assert fed == J.N_SAMPLES * (len(ids) + steps - 1)
    for a in abls:
        assert a.n_edited == fed and a.calls == steps        # one prefill call, then one call per fed token
    # a hook that skips position 0 edits fewer positions than were fed: the count gate must catch it
    skip = C.PoleAblator(model, "add", 14, 8949, delta=1.0, exclude_first=1)
    try:
        J.generate(model, ids, [skip], seed=0, eos=[EOS], pad=PAD, max_new=6)
    except AssertionError as e:
        assert "count gate" in str(e)
    else:
        raise AssertionError("count gate did not fire on a hook that skips position 0")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
