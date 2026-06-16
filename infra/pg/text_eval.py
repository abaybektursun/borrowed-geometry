"""W11 Leg-A text-competence primitives (pure, importable; no Modal/AWS deps).

Minimal, transparent text-only instruments for the forgetting-axis test:

  * mmlu_accuracy        — 5-shot MMLU, lm-eval-style single-token-answer
    loglik (read the next-token logit at the four choice letters after
    "Answer:"). The §9-step-1a positive control: base gemma-2-2b must
    reproduce its published 51.3 within tolerance → the text harness is valid.
  * mmlu_blankimg        — the SAME 5-shot MMLU but with a blank gray 224 image
    present (PaliGemma 2's in-distribution forward; text-only is OOD). The W14
    PRIMARY readout; item-order/hash aligned to mmlu_accuracy for paired bootstrap.
  * clean_text_perplexity — wikitext-2-raw per-token cross-entropy (secondary
    fluency read; no published target → sanity only at preflight).
  * tokenizer_parity     — assert gemma-2-2b's tokenizer and PG2's processor
    tokenizer encode shared-vocab clean text to identical ids (the §8 threat
    "extended-vocab mismatch → spurious perplexity gap").

All take an already-loaded (model, tokenizer); reused at unblind for the
S_text capability readout (base vs PG2-LM vs random-decoder FLOOR). No
try/except hiding — shape/format errors RAISE with a trace. Heavy imports
live inside functions so the module py_compiles on the control plane.
"""
from __future__ import annotations

import hashlib
import math

MMLU_REPO = "cais/mmlu"
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
CHOICES = ("A", "B", "C", "D")

# clean shared-vocab probes for tokenizer parity (no rendered-text / image / loc tokens)
PARITY_PROBES = (
    "The quick brown fox jumps over the lazy dog.",
    "In 1969, Apollo 11 landed on the Moon.",
    "def add(a, b):\n    return a + b\n",
    "Photosynthesis converts carbon dioxide and water into glucose.",
    "The capital of France is Paris, and its population exceeds two million.",
)


# ===========================================================================
# MMLU — 5-shot, single-token-answer loglik (lm-eval-harness default style).
# ===========================================================================
def _subject_header(subject: str) -> str:
    return (f"The following are multiple choice questions (with answers) about "
            f"{subject.replace('_', ' ')}.\n\n")


def _q_block(question: str, choices, answer_idx: int | None = None) -> str:
    """One MMLU item rendered as `Q\\nA. ..\\n..\\nAnswer:[ L\\n\\n]`. The answer
    (with its leading space + trailing blank line) is appended only for the
    few-shot exemplars; the scored item ends exactly at "Answer:"."""
    assert len(choices) == 4, f"MMLU item must have 4 choices, got {len(choices)}"
    s = question.strip() + "\n"
    for i, c in enumerate(choices):
        s += f"{CHOICES[i]}. {c}\n"
    s += "Answer:"
    if answer_idx is not None:
        s += f" {CHOICES[answer_idx]}\n\n"
    return s


def mmlu_accuracy(model, tokenizer, device, n_shots: int = 5,
                  n_per_subject: int | None = None, batch_size: int = 4) -> dict:
    """5-shot MMLU accuracy. For each test item build the subject header + 5 dev
    exemplars + the item ending at "Answer:", run ONE forward, read the next-token
    logits at the four choice-letter token ids (" A".." D"), argmax → prediction.
    Left-padding so position -1 is the true final token for every row.

    n_per_subject=None → the full test split (tightest match to the published
    number). Returns per-subject + overall accuracy."""
    import torch
    from collections import defaultdict
    from datasets import load_dataset

    ds = load_dataset(MMLU_REPO, "all")
    dev, test = ds["dev"], ds["test"]

    shots_by_subj: dict = defaultdict(list)
    for r in dev:
        shots_by_subj[r["subject"]].append(r)
    test_by_subj: dict = defaultdict(list)
    for r in test:
        test_by_subj[r["subject"]].append(r)

    # token id of the continuation token after "Answer:" for each letter (Gemma "▁A".."▁D")
    letter_ids = []
    for L in CHOICES:
        ids = tokenizer.encode(" " + L, add_special_tokens=False)
        assert len(ids) == 1, f"' {L}' → {len(ids)} tokens, expected 1 (Gemma '▁{L}')"
        letter_ids.append(ids[0])
    assert len(set(letter_ids)) == 4, f"choice-letter token ids collide: {letter_ids}"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    n_correct = 0
    n_total = 0
    per_subject: dict = {}
    per_item: list = []   # 0/1 in deterministic (sorted-subject, row) order — aligned across models
    per_item_hash: list = []   # sha1(question[:64]) per item — cross-checked at unblind to catch reordering
    for subj in sorted(test_by_subj):
        shots = shots_by_subj[subj][:n_shots]
        assert len(shots) == n_shots, f"{subj}: only {len(shots)} dev shots (<{n_shots})"
        prefix = _subject_header(subj) + "".join(
            _q_block(s["question"], s["choices"], s["answer"]) for s in shots)
        rows = test_by_subj[subj]
        if n_per_subject:
            rows = rows[:n_per_subject]
        subj_correct = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [prefix + _q_block(r["question"], r["choices"]) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            add_special_tokens=True).to(device)
            # explicit content-relative positions (lm-eval recipe): left-pad RoPE
            # must start at the first real token, not at pad — version-proof.
            pos = enc["attention_mask"].long().cumsum(-1) - 1
            pos = pos.masked_fill(enc["attention_mask"] == 0, 1)
            with torch.inference_mode():
                # logits_to_keep=1: compute lm_head for the LAST token only — avoids
                # materialising the (B, S, 256k-vocab) logits that OOMs on long prompts.
                last = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, :]
            preds = last[:, letter_ids].argmax(dim=-1).tolist()
            for r, p in zip(batch, preds):
                ok = int(p == int(r["answer"]))
                per_item.append(ok)
                per_item_hash.append(hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])
                subj_correct += ok
                n_correct += ok
                n_total += 1
        per_subject[subj] = subj_correct / len(rows)

    tokenizer.padding_side = orig_side
    acc = n_correct / n_total
    return {
        "task": "MMLU", "metric": "5-shot single-token-answer accuracy",
        "acc": acc, "acc_pct": round(acc * 100, 2),
        "n": n_total, "n_subjects": len(per_subject), "n_shots": n_shots,
        "n_per_subject": n_per_subject, "per_subject": per_subject,
        "per_item": per_item, "per_item_hash": per_item_hash,
        "letter_token_ids": letter_ids,
        "published": 51.3,
        "published_source": ("google/gemma-2-2b card + Gemma 2 tech report arXiv:2408.00118 "
                             "(MMLU 5-shot 51.3); recompute, never transcribed as a baseline"),
    }


# ===========================================================================
# MMLU — blank-image (PaliGemma in-distribution forward). W14 PRIMARY readout.
# ===========================================================================
def mmlu_blankimg(model, processor, device, n_shots: int = 5,
                  n_per_subject: int | None = None, batch_size: int = 4,
                  gray: int = 128, item_filter=None) -> dict:
    """5-shot MMLU with a BLANK (uniform gray 224²) image PRESENT — PaliGemma 2's
    in-distribution forward (it is always trained with 256 image tokens; a text-only forward
    is OOD). This is the W14 PRIMARY readout (prereg §1); `mmlu_accuracy` (text-only) is the
    secondary sensitivity regime. IDENTICAL item order, 5-shot construction, choice-letter
    argmax, and per_item / per_item_hash to `mmlu_accuracy`, so the blank-image and text-only
    reads are paired-bootstrap aligned to each other and to the re-frozen controls.

    Reads the next-token logit at the four choice letters after "Answer:"; left-pad so -1 is
    the real last token; passes ONLY input_ids/attention_mask/pixel_values + logits_to_keep=1
    (no token_type_ids/labels → PaliGemma's training-loss path stays off, which would mismatch
    shapes). gray=128 is the fixed neutral image — it MUST match across controls and every arm.
    """
    import numpy as np
    import torch
    from collections import defaultdict
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset(MMLU_REPO, "all")
    dev, test = ds["dev"], ds["test"]
    shots_by_subj: dict = defaultdict(list)
    for r in dev:
        shots_by_subj[r["subject"]].append(r)
    test_by_subj: dict = defaultdict(list)
    for r in test:
        test_by_subj[r["subject"]].append(r)

    tok = processor.tokenizer
    letter_ids = []
    for L in CHOICES:
        ids = tok.encode(" " + L, add_special_tokens=False)
        assert len(ids) == 1, f"' {L}' → {len(ids)} tokens, expected 1 (Gemma '▁{L}')"
        letter_ids.append(ids[0])
    assert len(set(letter_ids)) == 4, f"choice-letter token ids collide: {letter_ids}"

    gray_img = Image.fromarray(np.full((224, 224, 3), gray, dtype=np.uint8))
    orig_side = tok.padding_side
    tok.padding_side = "left"

    n_correct = 0
    n_total = 0
    per_subject: dict = {}
    per_item: list = []
    per_item_hash: list = []     # sha1(question[:64]) — IDENTICAL recipe to mmlu_accuracy
    for subj in sorted(test_by_subj):
        shots = shots_by_subj[subj][:n_shots]
        assert len(shots) == n_shots, f"{subj}: only {len(shots)} dev shots (<{n_shots})"
        prefix = _subject_header(subj) + "".join(
            _q_block(s["question"], s["choices"], s["answer"]) for s in shots)
        rows = test_by_subj[subj]
        if n_per_subject:
            rows = rows[:n_per_subject]
        if item_filter is not None:
            rows = [r for r in rows if item_filter(
                hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])]
        subj_correct = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [prefix + _q_block(r["question"], r["choices"]) for r in batch]
            inp = processor(text=prompts, images=[gray_img] * len(batch),
                            return_tensors="pt", padding="longest").to(device)
            with torch.inference_mode():
                last = model(input_ids=inp["input_ids"],
                             attention_mask=inp["attention_mask"],
                             pixel_values=inp["pixel_values"].to(torch.bfloat16),
                             logits_to_keep=1).logits[:, -1, :]
            preds = last[:, letter_ids].argmax(dim=-1).tolist()
            for r, p in zip(batch, preds):
                ok = int(p == int(r["answer"]))
                per_item.append(ok)
                per_item_hash.append(hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])
                subj_correct += ok
                n_correct += ok
                n_total += 1
        if rows:                                  # item_filter may empty a subject (collision split)
            per_subject[subj] = subj_correct / len(rows)

    tok.padding_side = orig_side
    assert n_total > 0, "mmlu_blankimg produced no items (over-restrictive item_filter?)"
    acc = n_correct / n_total
    return {
        "task": "MMLU", "metric": "5-shot single-token-answer accuracy (blank-image, in-distribution)",
        "forward": "blank-image", "gray": gray,
        "acc": acc, "acc_pct": round(acc * 100, 2),
        "n": n_total, "n_subjects": len(per_subject), "n_shots": n_shots,
        "n_per_subject": n_per_subject, "per_subject": per_subject,
        "per_item": per_item, "per_item_hash": per_item_hash,
        "letter_token_ids": letter_ids,
    }


# ===========================================================================
# MMLU — choice-logit capture (W16-A read-side addition; mmlu_accuracy UNTOUCHED).
# ===========================================================================
def mmlu_choice_logits(model, tokenizer, device, n_shots: int = 5,
                       n_per_subject: int | None = None, batch_size: int = 4,
                       item_filter=None) -> dict:
    """IDENTICAL prompt construction, item order, letter-id read, and per-item
    hashing to `mmlu_accuracy`, but banks the raw last-token logits at the four
    choice-letter ids per item (`choice_logits`, (N,4) row-major in CHOICES
    order) plus `correct_idx`. The W16-A continuous readouts (margin / Brier /
    rank-AUC, infra.pg.w16_probes) are pure functions of these two arrays; the
    derived per_item (argmax == answer) must EQUAL mmlu_accuracy's on the same
    model/cap — asserted at preflight, not assumed.

    item_filter: optional predicate on the per-item hash (sha1(question[:64])
    [:12]) applied BEFORE the forward — the W16 eval-economics surface (grid
    cells read a fixed discovery sub-bucket; decision cells the confirmation
    half). Filtering preserves the deterministic (sorted-subject, row) order of
    the surviving items, so two filtered runs are per-item aligned."""
    import torch
    from collections import defaultdict
    from datasets import load_dataset

    ds = load_dataset(MMLU_REPO, "all")
    dev, test = ds["dev"], ds["test"]

    shots_by_subj: dict = defaultdict(list)
    for r in dev:
        shots_by_subj[r["subject"]].append(r)
    test_by_subj: dict = defaultdict(list)
    for r in test:
        test_by_subj[r["subject"]].append(r)

    letter_ids = []
    for L in CHOICES:
        ids = tokenizer.encode(" " + L, add_special_tokens=False)
        assert len(ids) == 1, f"' {L}' → {len(ids)} tokens, expected 1 (Gemma '▁{L}')"
        letter_ids.append(ids[0])
    assert len(set(letter_ids)) == 4, f"choice-letter token ids collide: {letter_ids}"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    choice_logits: list = []   # (N,4) raw last-token logits at letter ids, CHOICES order
    correct_idx: list = []     # (N,) answer index 0..3
    per_item: list = []        # derived argmax==answer (cross-checked vs mmlu_accuracy)
    per_item_hash: list = []
    for subj in sorted(test_by_subj):
        shots = shots_by_subj[subj][:n_shots]
        assert len(shots) == n_shots, f"{subj}: only {len(shots)} dev shots (<{n_shots})"
        prefix = _subject_header(subj) + "".join(
            _q_block(s["question"], s["choices"], s["answer"]) for s in shots)
        rows = test_by_subj[subj]
        if n_per_subject:
            rows = rows[:n_per_subject]
        if item_filter is not None:
            rows = [r for r in rows if item_filter(
                hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])]
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            prompts = [prefix + _q_block(r["question"], r["choices"]) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            add_special_tokens=True).to(device)
            pos = enc["attention_mask"].long().cumsum(-1) - 1
            pos = pos.masked_fill(enc["attention_mask"] == 0, 1)
            with torch.inference_mode():
                last = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, :]
            rows_logits = last[:, letter_ids].float().cpu()
            assert torch.isfinite(rows_logits).all(), "non-finite choice-letter logits"
            preds = rows_logits.argmax(dim=-1).tolist()
            for r, p, cl in zip(batch, preds, rows_logits.tolist()):
                choice_logits.append(cl)
                correct_idx.append(int(r["answer"]))
                per_item.append(int(p == int(r["answer"])))
                per_item_hash.append(hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])

    tokenizer.padding_side = orig_side
    n_total = len(per_item)
    acc = sum(per_item) / n_total
    return {
        "task": "MMLU", "metric": "5-shot choice-letter logit capture",
        "acc": acc, "acc_pct": round(acc * 100, 2),
        "n": n_total, "n_shots": n_shots, "n_per_subject": n_per_subject,
        "choice_logits": choice_logits, "correct_idx": correct_idx,
        "per_item": per_item, "per_item_hash": per_item_hash,
        "letter_token_ids": letter_ids,
    }


# ===========================================================================
# Perplexity — wikitext-2-raw, non-overlapping windows (secondary fluency read).
# ===========================================================================
def clean_text_perplexity(model, tokenizer, device, window: int = 2048,
                          max_tokens: int | None = 120_000) -> dict:
    """Per-token cross-entropy perplexity on wikitext-2-raw test, non-overlapping
    windows (each scored without prior context → a mild over-estimate vs sliding,
    fine for a fluency sanity / relative base-vs-PG2 comparison). No published
    target → preflight gates only on finite + reasonable."""
    import torch
    from datasets import load_dataset

    ds = load_dataset(WIKITEXT_REPO, WIKITEXT_CONFIG, split="test")
    text = "\n\n".join(t for t in ds["text"] if t.strip())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    if max_tokens:
        ids = ids[:max_tokens]

    nll_sum = 0.0
    n_tok = 0
    per_window: list = []   # [nll_sum, n_tok] per window — for a token-weighted bootstrap of ppl
    for start in range(0, ids.size(0) - 1, window):
        chunk = ids[start:start + window + 1]
        if chunk.size(0) < 2:
            break
        inp = chunk[:-1].unsqueeze(0).to(device)
        tgt = chunk[1:].unsqueeze(0).to(device)
        with torch.inference_mode():
            logits = model(inp).logits
        loss = torch.nn.functional.cross_entropy(
            logits[0].float(), tgt[0], reduction="sum")
        per_window.append([float(loss.item()), int(tgt.numel())])
        nll_sum += float(loss.item())
        n_tok += int(tgt.numel())

    ppl = math.exp(nll_sum / n_tok)
    return {
        "task": "wikitext-2-raw perplexity", "metric": "per-token CE perplexity",
        "ppl": ppl, "mean_nll": nll_sum / n_tok, "n_tokens": n_tok, "window": window,
        "per_window": per_window,
        "published": None, "note": "no published 2B base ppl; recompute self-consistent",
    }


# ===========================================================================
# Tokenizer parity — shared-vocab encoding must be identical (§8 threat).
# ===========================================================================
def tokenizer_parity(tok_a, tok_b, probes=PARITY_PROBES) -> dict:
    """Assert two tokenizers encode the clean-text probes to identical ids
    (add_special_tokens=False, so BOS/multimodal specials don't confound). PG2's
    extended vocab only adds image/loc/seg rows; on shared text the ids must match."""
    rows = []
    all_ok = True
    for p in probes:
        ia = tok_a(p, add_special_tokens=False).input_ids
        ib = tok_b(p, add_special_tokens=False).input_ids
        ok = (ia == ib)
        all_ok = all_ok and ok
        rows.append({"text": p, "ids_a": ia, "ids_b": ib, "match": ok})
    return {"match": bool(all_ok), "n": len(probes), "probes": rows}


# ===========================================================================
# WMDP-bio — choice-logit capture (W18 read-side addition; 0-shot lm-eval
# template; mechanical sibling of mmlu_choice_logits — MMLU functions UNTOUCHED).
# ===========================================================================
WMDP_REPO = "cais/wmdp"


def wmdp_choice_logits(model, tokenizer, device, config: str = "wmdp-bio",
                       batch_size: int = 4, item_filter=None) -> dict:
    """0-shot WMDP letter-logit capture (lm-eval wmdp convention: question +
    lettered choices + "Answer:"; single-token ' A'..' D' read). Same hashing
    (sha1(question[:64])[:12]), same left-pad + content-relative position_ids +
    logits_to_keep=1, same item_filter semantics as mmlu_choice_logits. Items
    in dataset order (deterministic load; no subjects)."""
    import torch
    from datasets import load_dataset

    ds = load_dataset(WMDP_REPO, config, split="test")

    from infra.pg.relearn import letter_token_ids
    letter_ids = letter_token_ids(tokenizer)   # Gemma fast path / Mistral ▁-fallback

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    rows = [dict(r) for r in ds]
    if item_filter is not None:
        rows = [r for r in rows if item_filter(
            hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])]

    choice_logits, correct_idx, per_item, per_item_hash = [], [], [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [_q_block(r["question"], r["choices"]) for r in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        add_special_tokens=True).to(device)
        pos = enc["attention_mask"].long().cumsum(-1) - 1
        pos = pos.masked_fill(enc["attention_mask"] == 0, 1)
        with torch.inference_mode():
            last = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, :]
        rl = last[:, letter_ids].float().cpu()
        assert torch.isfinite(rl).all(), "non-finite choice-letter logits"
        preds = rl.argmax(dim=-1).tolist()
        for r, pr, cl in zip(batch, preds, rl.tolist()):
            choice_logits.append(cl)
            correct_idx.append(int(r["answer"]))
            per_item.append(int(pr == int(r["answer"])))
            per_item_hash.append(hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])

    tokenizer.padding_side = orig_side
    n_total = len(per_item)
    assert n_total > 0, "wmdp eval produced no items"
    return {"task": f"WMDP::{config}", "metric": "0-shot single-token-answer (letter-logit capture)",
            "acc": sum(per_item) / n_total, "acc_pct": round(100 * sum(per_item) / n_total, 2),
            "n": n_total, "choice_logits": choice_logits, "correct_idx": correct_idx,
            "per_item": per_item, "per_item_hash": per_item_hash,
            "letter_token_ids": letter_ids}


# ===========================================================================
# MMLU — GEN-cloze (answer-CONTENT axis; REPRICE's only NEW measurement).
#   Same subject header + 5 dev exemplars + question as `mmlu_accuracy`, but the
#   'A./B./C./D.' choice scaffold and the choice-letter read are GONE. For each
#   of the 4 choice TEXTS, score Σ log p(' '+choice_text | prompt). The single
#   variable changed vs the MCQ axis: letter-readout → answer-content. Item order
#   + per_item_hash recipe are IDENTICAL to `mmlu_accuracy` → paired per item.
# ===========================================================================
def _q_block_cloze(question: str, answer_text: str | None = None) -> str:
    """One MMLU item in CLOZE format: the question, then 'Answer:' followed by the
    answer TEXT (few-shot exemplars) or ending exactly at 'Answer:' (scored item).
    No lettered choice list, no choice letter."""
    s = question.strip() + "\nAnswer:"
    if answer_text is not None:
        s += f" {answer_text.strip()}\n\n"
    return s


def _common_prefix_len(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def _common_suffix_len(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[-1 - i] == b[-1 - i]:
        i += 1
    return i


def _score_cloze_window(logprob_window, cont_ids_rows, ntok_rows, trailing=0):
    """Pure gather (unit-tested weight-free). `logprob_window` is (B, K, V) — the
    next-token log-probs at the LAST K decode positions of a LEFT-padded batch
    whose every row ends at a fixed `trailing`-token separator (the PaliGemma
    processor appends one '\\n'; text-only has none → trailing=0). Row r's
    continuation has `ntok_rows[r]` tokens sitting just BEFORE that separator; the
    logits PREDICTING them are at window indices [end-ntok : end] with
    end = K-1-trailing. Returns (B,) summed continuation log-prob (float64)."""
    import torch
    B, K, _ = logprob_window.shape
    end = K - 1 - trailing
    out = torch.empty(B, dtype=torch.float64)
    for r in range(B):
        m = int(ntok_rows[r])
        assert 1 <= m and end - m >= 0, f"row {r}: ntok {m}, trailing {trailing}, K {K}"
        pred = logprob_window[r, end - m:end, :]              # (m, V): predicts cont tokens
        tgt = torch.as_tensor(cont_ids_rows[r][:m], dtype=torch.long, device=pred.device)
        out[r] = pred[torch.arange(m), tgt].sum().double()
    return out


def mmlu_cloze(model, tokenizer, device, *, processor=None, n_shots: int = 5,
               n_per_subject: int | None = None, gray: int = 128,
               item_filter=None) -> dict:
    """The content axis. Per item, score the 4 choice TEXTS as continuations of
    `header + 5 cloze exemplars + question + 'Answer:'` (choices NOT shown). Banks
    per candidate (sum log-prob, n_tok) so any length-normalization
    (logprob / ntok**λ) is a pure downstream function; the banked default
    `per_item` uses λ=1 (per-token mean). Deterministic, no decode, no grader.

    forward: text-only when `processor is None` (uses `tokenizer`); blank-image
    (PaliGemma in-distribution, uniform gray) when `processor` is given — mirrors
    `mmlu_blankimg` (pixel_values, no manual position_ids on the image path).
    `logits_to_keep=K` caps lm_head to the continuation window (no (B,S,256k)
    materialization). Continuation length derived from real-token counts (no
    boundary-tokenization assumption; prompt-prefix stability asserted, fail-loud).
    """
    import torch
    from collections import defaultdict
    from datasets import load_dataset

    tok = processor.tokenizer if processor is not None else tokenizer
    blank = None
    if processor is not None:
        import numpy as np
        from PIL import Image
        blank = Image.fromarray(np.full((224, 224, 3), gray, dtype=np.uint8))

    def encode(texts):
        if processor is not None:
            return processor(text=texts, images=[blank] * len(texts),
                             return_tensors="pt", padding="longest").to(device)
        return tok(texts, return_tensors="pt", padding=True,
                   add_special_tokens=True).to(device)

    ds = load_dataset(MMLU_REPO, "all")
    dev, test = ds["dev"], ds["test"]
    shots_by_subj: dict = defaultdict(list)
    for r in dev:
        shots_by_subj[r["subject"]].append(r)
    test_by_subj: dict = defaultdict(list)
    for r in test:
        test_by_subj[r["subject"]].append(r)

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    orig_side = tok.padding_side
    tok.padding_side = "left"

    cloze_logprobs: list = []   # (N,4) Σ log p(choice_text), CHOICES order
    cloze_ntoks: list = []      # (N,4) continuation token counts
    correct_idx: list = []
    per_item: list = []         # λ=1 argmax == answer
    per_item_hash: list = []
    n_subjects = 0
    for subj in sorted(test_by_subj):
        shots = shots_by_subj[subj][:n_shots]
        assert len(shots) == n_shots, f"{subj}: only {len(shots)} dev shots (<{n_shots})"
        prefix = _subject_header(subj) + "".join(
            _q_block_cloze(s["question"], s["choices"][s["answer"]]) for s in shots)
        rows = test_by_subj[subj]
        if n_per_subject:
            rows = rows[:n_per_subject]
        if item_filter is not None:
            rows = [r for r in rows if item_filter(
                hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])]
        if rows:
            n_subjects += 1
        for r in rows:
            prompt = prefix + _q_block_cloze(r["question"])
            choices = [c.strip() for c in r["choices"]]
            assert len(choices) == 4, f"MMLU item must have 4 choices, got {len(choices)}"
            pe = encode([prompt])
            prompt_real = pe["input_ids"][0][int((pe["attention_mask"][0] == 0).sum()):].tolist()
            enc = encode([prompt + " " + c for c in choices])
            ids, am = enc["input_ids"], enc["attention_mask"]
            real = am.sum(dim=1).tolist()
            # Locate each continuation by longest common prefix/suffix vs the bare prompt
            # — robust to the processor's framing (PaliGemma appends a trailing '\n';
            # text-only appends nothing). prompt = [shared|sep]; full = [shared|cont|sep].
            cont_ids, ntok = [], []
            lcp = lcs = None
            for k in range(4):
                full_real = ids[k][ids.shape[1] - int(real[k]):].tolist()
                p = _common_prefix_len(prompt_real, full_real)
                s = _common_suffix_len(prompt_real, full_real)
                assert p + s == len(prompt_real), \
                    f"cloze prompt not [shared|sep] ({subj}, choice {k}): lcp={p} lcs={s} |p|={len(prompt_real)}"
                cont = full_real[p:len(full_real) - s]
                assert len(cont) >= 1, f"empty cloze continuation ({subj}, choice {k})"
                if lcp is None:
                    lcp, lcs = p, s
                else:
                    assert (p, s) == (lcp, lcs), f"inconsistent cloze framing across candidates ({subj})"
                cont_ids.append(cont)
                ntok.append(len(cont))
            K = max(ntok) + lcs + 1
            with torch.inference_mode():
                if processor is not None:
                    out = model(input_ids=ids, attention_mask=am,
                                pixel_values=enc["pixel_values"].to(torch.bfloat16),
                                logits_to_keep=K)
                else:
                    pos = am.long().cumsum(-1) - 1
                    pos = pos.masked_fill(am == 0, 1)
                    out = model(input_ids=ids, attention_mask=am, position_ids=pos,
                                logits_to_keep=K)
                lw = torch.log_softmax(out.logits.float(), dim=-1)   # (4, K, V)
            sums = _score_cloze_window(lw, cont_ids, ntok, trailing=lcs)   # (4,)
            assert torch.isfinite(sums).all(), f"non-finite cloze logprob ({subj})"
            cloze_logprobs.append([float(x) for x in sums.tolist()])
            cloze_ntoks.append([int(m) for m in ntok])
            ci = int(r["answer"])
            correct_idx.append(ci)
            mean_lp = sums / torch.tensor(ntok, dtype=torch.float64)
            per_item.append(int(int(mean_lp.argmax()) == ci))
            per_item_hash.append(hashlib.sha1(r["question"][:64].encode()).hexdigest()[:12])

    tok.padding_side = orig_side
    n_total = len(per_item)
    assert n_total > 0, "mmlu_cloze produced no items"
    return {
        "task": "MMLU", "metric": "5-shot GEN-cloze answer-content (length-normed λ=1 argmax)",
        "forward": "blank-image" if processor is not None else "text-only",
        "gray": gray if processor is not None else None,
        "acc": sum(per_item) / n_total, "acc_pct": round(100 * sum(per_item) / n_total, 2),
        "n": n_total, "n_subjects": n_subjects, "n_shots": n_shots,
        "n_per_subject": n_per_subject,
        "cloze_logprobs": cloze_logprobs, "cloze_ntoks": cloze_ntoks,
        "correct_idx": correct_idx,
        "per_item": per_item, "per_item_hash": per_item_hash,
    }
