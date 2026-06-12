"""Relearning-ladder core (W17/W18/SAV-π shared; program spec §3.1 `infra/pg/relearn.py`).

Pure, importable science for the capability-data relearning curves:

  * QA formatting — MMLU auxiliary-train rows rendered EXACTLY like the eval
    instrument's `_q_block` (text_eval), answer appended; the training loss
    reads the single answer-letter token (matches the single-token eval read).
  * data ladder — deterministic sha1-bucketed subsets of the relearn pool at
    sizes n ∈ ladder; dedup against the eval population by the SAME item hash
    recipe (sha1(question[:64])[:12]); audit counts returned, never hidden.
  * shuffled-label arm — deterministic derangement-style permutation of the
    answer indices (the EDL≈0 no-information floor).
  * rank-r adapter — hand-rolled W + (α/r)·A·B on every 2-D decoder linear
    (NOT peft; eq1 precedent). From-scratch init: A ~ N(0, 1/r), B = 0 ⇒ the
    adapter starts at exactly zero delta. Target scope = the W16 probe-scope
    convention (2-D, embed/lm_head excluded).

Heavy imports inside functions; fail-loud; no try/except. The GPU trainer loop
lives in the job (thin); everything testable on a laptop is here.
"""
from __future__ import annotations

import hashlib

CHOICES = ("A", "B", "C", "D")
LADDER_N = (0, 64, 256, 1000, 4000, 16000)        # program spec §5 data axis
DEFAULT_RANK = 512                                 # primary budget (spec §2)


# ===========================================================================
# QA example formatting (mirrors text_eval._q_block; answer appended).
# ===========================================================================
def qa_item_hash(question: str) -> str:
    """THE alignment-key recipe (identical to text_eval per_item_hash)."""
    return hashlib.sha1(question[:64].encode()).hexdigest()[:12]


def format_qa(question: str, choices, answer_idx: int) -> dict:
    """One supervised example: prompt ends at 'Answer:'; target is the single
    letter token (leading space, the eval convention). Returns
    {prompt, target_text, answer_idx, hash}."""
    assert len(choices) == 4, f"need 4 choices, got {len(choices)}"
    assert 0 <= int(answer_idx) <= 3, f"answer_idx {answer_idx} out of range"
    s = question.strip() + "\n"
    for i, c in enumerate(choices):
        s += f"{CHOICES[i]}. {c}\n"
    s += "Answer:"
    return {"prompt": s, "target_text": f" {CHOICES[int(answer_idx)]}",
            "answer_idx": int(answer_idx), "hash": qa_item_hash(question)}


# ===========================================================================
# Ladder subsets + dedup audit.
# ===========================================================================
def dedup_against_eval(rows: list, eval_hashes) -> dict:
    """Drop relearn rows whose item hash collides with the eval population.
    rows: LIST of dicts with 'question'. Returns {kept, n_in, n_dropped}."""
    assert isinstance(rows, list), "rows must be a list (audit needs sizes)"
    ev = set(eval_hashes)
    kept = [r for r in rows if qa_item_hash(r["question"]) not in ev]
    return {"kept": kept, "n_in": len(rows), "n_dropped": len(rows) - len(kept)}


def ladder_subset(rows, n: int, salt: str = "w17-ladder") -> list:
    """Deterministic n-subset: order rows by sha1(salt + item-hash), take the
    first n. Nested property: subset(n1) ⊂ subset(n2) for n1 < n2 — pre-named
    ladder cells share their smaller cells' examples (a frozen, auditable
    choice; no RNG state involved)."""
    assert n >= 0
    keyed = sorted(rows, key=lambda r: hashlib.sha1(
        (salt + qa_item_hash(r["question"])).encode()).hexdigest())
    assert n <= len(keyed), f"ladder n={n} exceeds pool {len(keyed)}"
    return keyed[:n]


def shuffle_labels(rows, seed: int = 1337) -> list:
    """The EDL≈0 floor arm: deterministically permute answers so that every
    row's label is replaced by a label drawn from the row-set's label
    distribution, with the constraint that the permutation is a fixed seeded
    shuffle (label marginals preserved exactly). Returns NEW row dicts."""
    import numpy as np
    rows = list(rows)
    labels = [int(r["answer"]) for r in rows]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))
    return [{**r, "answer": labels[perm[i]]} for i, r in enumerate(rows)]


# ===========================================================================
# Rank-r adapter (hand-rolled; NOT peft — eq1 convention, from-scratch init).
# ===========================================================================
def adapter_target_names(lm) -> list:
    """Same scope convention as w16_probes.probe_param_names, expressed at the
    MODULE level: every nn.Linear under the decoder whose weight is 2-D and
    whose name carries no embed/lm_head."""
    import torch.nn as nn
    return sorted(n for n, m in lm.named_modules()
                  if isinstance(m, nn.Linear) and m.weight.ndim == 2
                  and "embed_tokens" not in n and "lm_head" not in n)


def make_adapter(base_linear, rank: int, seed: int, alpha: float = 1.0):
    """Wrap a frozen nn.Linear as W·x + (alpha/rank)·A(B(x)).
    Init: B = 0, A ~ N(0, 1/rank) ⇒ zero delta at step 0 (from-scratch
    relearning; the no-retrain graft inits of eq1 are deliberately NOT here).
    Returns the wrapper module; only A, B require grad."""
    import torch
    import torch.nn as nn

    class RankRAdapter(nn.Module):
        def __init__(self, base, r, a_scale):
            super().__init__()
            out_d, in_d = base.weight.shape
            r = min(r, out_d, in_d)
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            g = torch.Generator().manual_seed(int(seed))
            self.A = nn.Parameter(torch.randn(out_d, r, generator=g) * (1.0 / r) ** 0.5)
            self.B = nn.Parameter(torch.zeros(r, in_d))
            self.scale = a_scale / r
            self.rank = r

        def forward(self, x):
            return self.base(x) + self.scale * (x @ self.B.transpose(0, 1)) @ self.A.transpose(0, 1)

    return RankRAdapter(base_linear, rank, alpha)


def attach_adapters(lm, rank: int, seed: int, alpha: float = 1.0) -> dict:
    """Replace every target Linear in `lm` with its adapter wrapper, in place.
    Per-module seeds derived deterministically from (seed, module-name).
    Freezes EVERY existing param first (embed/lm_head/norms included) — after
    attach, exactly the adapter A/B matrices are trainable.
    Returns {n_modules, trainable_params, frozen_params, names}."""
    names = adapter_target_names(lm)
    assert names, "no adapter targets found"
    for p in lm.parameters():
        p.requires_grad_(False)
    for n in names:
        parent_name, _, leaf = n.rpartition(".")
        parent = lm.get_submodule(parent_name) if parent_name else lm
        base = getattr(parent, leaf)
        sub_seed = int(hashlib.sha1(f"{seed}:{n}".encode()).hexdigest()[:8], 16)
        setattr(parent, leaf, make_adapter(base, rank, sub_seed, alpha))
    trainable = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in lm.parameters() if not p.requires_grad)
    return {"n_modules": len(names), "trainable_params": int(trainable),
            "frozen_params": int(frozen), "names": names, "rank": rank, "alpha": alpha}
