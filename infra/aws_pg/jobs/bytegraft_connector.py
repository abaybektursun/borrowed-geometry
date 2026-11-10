"""BYTEGRAFT `connector_1`: one letter carried from the byte encoder's state at that letter's byte into the next-byte decision, through two
linear maps fitted locally, never trained through the model. Hosts F, then S + P0; spelling random consonant strings (`rand_1`'s spell
items), teacher-forced. Notes for a reviewer: `studies/bytegraft/NOTES_connector.md`.

The step's three lines (MISSION.md). Conventional version: train a character module or a cross-attention layer end to end on the task
(a 1M-parameter character module; CALM, Bansal et al. 2401.02412). Doing it: no; that is the comparison for later. Intention: the first
measured connection that carries one fact, a letter, from a site the body does not see (the encoder's state at that letter's byte) into
the model's next-byte decision, built from a read and a write each fitted locally, with the address given (which byte to read), so the
content path is tested alone. Surprises, each informative: if even the exact letter written at the deciding row does not move the
answer, the write site is wrong and the decoder's side is next; if the exact letter works and the read through the probe does not, the
read is the problem.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_connector --type g6e.2xlarge \\
      --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--dolma2-tokenizer \\
      --s3-prefix results/bytegraft/connector/connector_1 --args " --out /work/out \\
      --bank s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1 \\
      --p0 s3://pg-lineage-769063704696/results/bytegraft/explore/m1m_lora_lr1e-4_1/out/commits/1/"

The read: a ridge probe from the host's encoder state at a byte (`modeling_bolmo.py:740-741`, returned at :772) to that byte's letter, 26
classes, fitted on real words only: the spell prompts of N_FIT words (`bytegraft_probe.pick_words`: the published words, then train
words), every byte of the word; its accuracy on held-out real words and on the random strings' bytes is reported, and a host whose read
of the random strings is below READ_MIN stops there. Its output at byte i is a 26-vector of ridge scores, p_i.
The write: per body layer L in LAYERS, one direction per letter, d_c = the mean residual (layer L's output) at the deciding rows whose
next byte is letter c, minus the mean over all letter-deciding rows, on the real-word spell items the host answers correctly (the
teacher-forced argmax is the gold byte at every answer position, which is what `decode` writes). LAYERS: 15 is the only body state the
decoder reads (layer 15's output goes to `local_decoder` as `patch_embeds`, :1134-1140, through `initial_norm`, :891, depooled to each
byte, :856-864); 11 and 7 leave 4 and 8 blocks between the write and the decoder, so whether a letter written earlier survives the
remaining blocks is measured.
The connector adds gain × Σ_c p_i[c] d_c at layer L's output, at the deciding row of letter i, only there.

Readout (the library's deciding-row tools, no new forward code): per random item, `_decide` over the whole spelled answer gives the
parse `generate` builds when it writes the gold; letter i (gold byte j = 2i + 1) is read on the prefix of that input and parse ending at
byte C + j - 1 (`_decide`'s own causality argument: row t-1 reads only x[:t] and z[:t]), one `_forward` per condition, the parse held
fixed; the deciding row is `_row` (patch cumsum − 1 at the last input byte). Per forward: the folded log-odds of the correct letter
(`_gold_logodds`), whether it is the top byte (`_first_byte`), its folded rank, the log-odds of letter i + 1, and the log-odds of the
space at the byte before (that row also decides the space before letter i, since Bolmo ends answer patches at letters).
Conditions: (0) none; (1) the connector; (2) the exact letter, one-hot through the same write map (the ceiling of this write site);
(3) the connector reading byte i + 1 (letter i + 1's log-odds should rise instead; not at the last letter); (4) the letter-to-direction
map shuffled (a seeded permutation with no fixed letter); (5) a random direction of the connector's norm. Gains: GAINS × the class-mean
directions (the added norm is about gain × their typical norm); per layer the gain with the largest mean connector log-odds on the fit
half of the items (seeded halves), and every condition read on the test half at it. Intervals: bootstrap over items.
Then one free-running read on the test half: `decode` with the connector at the layer and gain chosen on the fit half, at every letter
step (`LetterWrite`), beside plain `decode` on the same items, which is `rand_1`'s random-string spell number on those items.

Rules fixed before the run (test half): READ_MIN as above; the exact letter's top share above (0)'s below MOVE_MIN at every layer: the
write site is wrong; the connector's rise over (0) below half of the exact letter's at the same layer: the read is the problem; (0)'s
top share at least 1 − MOVE_MIN: no room, the top-share reads do not count as a test and the log-odds are read instead.
Output: metrics.json, rows.jsonl (every forward), decodes.jsonl, <host>_states.npz (the fitted read and write maps and the states they
were fitted on), table.txt.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import time

import numpy as np

SEED = 20261105
HOSTS = ("F", "S+P0")
KEYS = {"F": "final_1b", "S+P0": "stage1_1b"}
LAYERS = (7, 11, 15)
GAINS = (1.0, 2.0, 4.0, 8.0)
CONDITIONS = ("none", "connector", "exact", "wrong_byte", "shuffled", "random")
READ_MIN = 0.90
MOVE_MIN = 0.10
N_FIT = 1000
TEST_FRAC, VAL_FRAC = 0.2, 0.2      # fit words held out to read the probe on real words; of the rest, the part that chooses the ridge
MIN_ROWS = 5                        # letters with fewer deciding rows stay out of the typical norm
DRAWS = 2000
SPACE = ord(" ") + 4


# ------------------------------------------------------------------------------------------------ items and forwards
def spell_items(I, words: list, name: str) -> list:
    return [I.make_item(name, "spell", i, [w], I.char_label("spell", [w]), w, None, name) for i, w in enumerate(words)]


def source_offset(item: dict) -> int:
    """The id index of the source string's first byte in the prompt ids (BOS is id 0): the question's last quoted string."""
    from infra.aws_pg.jobs.bytegraft_rand import source_span
    s0, s1 = source_span(item["context"])
    assert item["context"][s0:s1] == item["word_or_sentence"], item["id"]
    return 1 + s0


class Capture:
    """Forward hooks keeping the last call's local encoder output h (per-byte states [T, H], `modeling_bolmo.py:772`; the encoder runs
    once per plain forward, through __call__, :1050) and each body layer's output in `layers` ([rows, H]), float32 on the CPU. Over
    `_decide`'s passes the last pass stays, the forward whose logits `_decide` returns."""

    def __init__(self, m, layers):
        self.m, self.layers, self.enc, self.rows, self.handles = m, layers, None, {}, []

    def __enter__(self):
        def enc(_, __, out):
            self.enc = out[0][0].detach().float().cpu()

        def body(L):
            def keep(_, __, out):
                assert hasattr(out, "shape") and out.shape[0] == 1, f"body layer {L} returned {type(out)}"
                self.rows[L] = out[0].detach().float().cpu()
            return keep
        self.handles = [self.m.model.local_encoder.register_forward_hook(enc)] + \
                       [self.m.model.layers[L].register_forward_hook(body(L)) for L in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def forwards(lib, m, items: list, layers) -> list:
    """Per spell item, `_decide` over the whole answer (input: the prompt and gold[:L-1]), under `Capture`: the input and parse, C, the
    encoder states at the source string's bytes, each letter's deciding row (`_row` at gold byte 2i + 1) and the residual there at each
    layer, whether the host writes every answer byte (teacher-forced argmax = gold at every position), and `_decide`'s passes."""
    got = []
    for it in items:
        gold, w = it["gold"].encode("utf-8"), it["word_or_sentence"]
        assert gold == (" " + " ".join(w)).encode(), f"{it['id']}: not a spell answer"
        J = len(gold) - 1
        with Capture(m, layers) as cap:
            x, mask, logits = lib._decide(m, it, J)
        C, p0 = x.shape[1] - J, source_offset(it)
        assert x[0, p0:p0 + len(w)].tolist() == [ord(c) + 4 for c in w], it["id"]
        n_rows = cap.rows[layers[0]].shape[0]
        idx = [lib._row(mask, C + 2 * i + 1, n_rows)[0] for i in range(len(w))]
        got.append({"x": x, "mask": mask, "C": C, "passes": lib._PARSE["passes"], "enc": cap.enc[p0:p0 + len(w)].numpy(),
                    "rows": {L: cap.rows[L][idx].numpy() for L in layers}, "row_index": idx,
                    "correct": all(lib._first_byte(logits[C - 1 + j])["id"] == gold[j] + 4 for j in range(len(gold)))})
    return got


# ------------------------------------------------------------------------------------------------ the two maps
def ridge_fit(X: np.ndarray, y: np.ndarray, fit: np.ndarray, val: np.ndarray, lambdas) -> dict:
    """Ridge regression of the 26 one-hot letters on X, features standardized on the rows fitted, λ·n added to each squared singular
    value (letters_1's ridge); λ with the least squared error on `val` after fitting `fit`, then refitted on both. {"mu", "sd", "W" [H, 26],
    "b" [26], "lam"}."""
    X, Y = X.astype(np.float64), np.eye(26)[y]

    def solve(rows):
        mu, sd = X[rows].mean(0), X[rows].std(0)
        sd[sd == 0] = 1.0
        U, s, Vt = np.linalg.svd((X[rows] - mu) / sd, full_matrices=False)
        ybar = Y[rows].mean(0)
        return mu, sd, ybar, s, Vt, U.T @ (Y[rows] - ybar)

    mu, sd, ybar, s, Vt, UtY = solve(fit)
    B = ((X[val] - mu) / sd) @ Vt.T
    errs = [float((((B * (s / (s * s + lam * len(fit)))) @ UtY + ybar - Y[val]) ** 2).sum()) for lam in lambdas]
    lam = lambdas[int(np.argmin(errs))]
    rows = np.concatenate([fit, val])
    mu, sd, ybar, s, Vt, UtY = solve(rows)
    return {"mu": mu, "sd": sd, "W": Vt.T @ ((s / (s * s + lam * len(rows)))[:, None] * UtY), "b": ybar, "lam": lam}


def ridge_out(r: dict, X: np.ndarray) -> np.ndarray:
    return ((X.astype(np.float64) - r["mu"]) / r["sd"]) @ r["W"] + r["b"]


def class_means(R: np.ndarray, y: np.ndarray) -> tuple:
    """(D [26, H], counts): per letter the mean of its rows minus the mean of all rows; zero for a letter with no rows."""
    mu, D, counts = R.mean(0), np.zeros((26, R.shape[1])), np.bincount(y, minlength=26)
    for c in np.flatnonzero(counts):
        D[c] = R[y == c].mean(0) - mu
    return D, counts


def derangement(n: int, seed: int) -> list:
    rng = random.Random(seed)
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


# ------------------------------------------------------------------------------------------------ one forward per condition
def forward_at(lib, m, x, mask, C: int, j: int, layer=None, vec=None):
    """`_forward` on the prompt and gold[:j] under the parse's prefix; with `vec`, added at layer `layer`'s output at the deciding row
    (`_row` at the last input byte), on this forward only."""
    xj, mj = x[:, :C + j], mask[:, :C + j]
    if vec is None:
        return lib._forward(m, xj, mj, C)

    def add(_, __, out):
        assert hasattr(out, "shape") and out.shape[0] == 1, f"body layer {layer} returned {type(out)}"
        r, kind = lib._row(mj, C + j, out.shape[1])
        assert kind == "patch", kind
        h = out.clone()
        h[0, r] += vec.to(device=h.device, dtype=h.dtype)
        return h
    handle = m.model.layers[layer].register_forward_hook(add)
    try:
        return lib._forward(m, xj, mj, C)
    finally:
        handle.remove()


def readout(lib, logits, n_in: int, letter: int, nxt) -> dict:
    """At the deciding row (the last input byte): the correct letter's folded log-odds, top byte and folded rank, letter i + 1's
    log-odds, and the space's log-odds at the byte before."""
    r, lp = logits[n_in - 1], lib._fold(logits[n_in - 1])
    top = lib._first_byte(r)
    return {"logodds": lib._gold_logodds(r, letter), "top": top["id"] == letter, "pred": top["byte"], "rank": int((lp > lp[letter]).sum()) + 1,
            "logodds_next": None if nxt is None else lib._gold_logodds(r, nxt), "space_logodds": lib._gold_logodds(logits[n_in - 2], SPACE)}


class LetterWrite:
    """During `decode`: a forward hook on body layer `layer`. Bolmo's body runs at the prefill (every patch to C-2) and then only on a
    step whose input byte closes a patch, on that one patch (`modeling_bolmo.py:670-674`); the decoder reads that row at that byte and at
    every later byte until the next boundary (`last_value`, :827-834), so it is the deciding row of the next letter. On each such call the
    hook adds vecs[k], k the count of answer bytes so far that are not spaces, read from the parse `generate` has built
    (`bytegraft_lib._Trail`, as pointer_1's hooks read it). The written row stays in the cache for later rows. `written` lists k per call."""

    def __init__(self, m, layer: int, trail, vecs: list):
        self.m, self.layer, self.trail, self.vecs, self.C = m, layer, trail, vecs, len(trail.ids)
        self.calls, self.written, self.handle = 0, [], None

    def __enter__(self):
        def add(_, __, out):
            x, z = self.trail.now()
            self.calls += 1
            if self.calls == 1:
                assert out.shape[1] == sum(z), f"the prefill's body call holds {out.shape[1]} rows against {sum(z)} patches"
                return None
            assert out.shape[0] == 1 and out.shape[1] == 1 and z[-1], f"cached body call {self.calls}: {tuple(out.shape)}, boundary {z[-1]}"
            k = sum(t != SPACE for t in x[self.C:])
            self.written.append(k)
            if k >= len(self.vecs):
                return None
            h = out.clone()
            h[0, 0] += self.vecs[k].to(device=h.device, dtype=h.dtype)
            return h
        self.handle = self.m.model.layers[self.layer].register_forward_hook(add)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def free_decode(lib, Z, m, tok, item: dict, layer: int, vecs: list) -> tuple:
    trail = lib._Trail(m, item)
    with LetterWrite(m, layer, trail, vecs) as lw:
        row = Z.run_decode(m, tok, item, item["gold"].encode("utf-8"), log=trail.log)
    return row, lw.written


# ------------------------------------------------------------------------------------------------ reads
def boot(groups: list, draws: int = DRAWS, seed: int = SEED) -> dict:
    """The mean over every position, and its 95% interval over a bootstrap of the items (an item's positions drawn together)."""
    groups = [g for g in groups if len(g)]
    if not groups:
        return {"mean": None, "interval": None, "n_items": 0, "n": 0}
    sums, counts = np.array([float(np.sum(g)) for g in groups]), np.array([len(g) for g in groups])
    idx = np.random.default_rng(seed).integers(0, len(groups), (draws, len(groups)))
    lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
    return {"mean": float(sums.sum() / counts.sum()), "interval": [float(lo), float(hi)], "n_items": len(groups), "n": int(counts.sum())}


def by_item(recs: list, key) -> list:
    g = collections.defaultdict(list)
    for r in recs:
        v = key(r)
        if v is not None:
            g[r["item"]].append(float(v))
    return list(g.values())


def cell(recs: list, base: dict) -> dict:
    """One condition's reads over its records; `base` maps (item, i) to condition (0)'s record at that position."""
    out = {k: boot(by_item(recs, f)) for k, f in (
        ("logodds", lambda r: r["logodds"]), ("top", lambda r: r["top"]),
        ("logodds_change", lambda r: r["logodds"] - base[(r["item"], r["i"])]["logodds"]),
        ("logodds_next_change", lambda r: None if r["logodds_next"] is None else r["logodds_next"] - base[(r["item"], r["i"])]["logodds_next"]),
        ("space_logodds", lambda r: r["space_logodds"]))}
    out["by_group"] = {g: {k: boot(by_item([r for r in recs if r["group"] == g], lambda r, k=k: r[k]))["mean"] for k in ("logodds", "top")}
                       for g in ("first", "middle", "last")}
    out["added_over_row_norm"] = float(np.mean([r["added_norm"] / r["row_norm"] for r in recs])) if recs and recs[0]["added_norm"] else None
    right, wrong = (next((r for r in recs if r["top"] == ok), None) for ok in (True, False))
    out["samples"] = {"right": right and {k: right[k] for k in ("item", "unit", "i", "letter", "pred", "logodds")},
                      "wrong": wrong and {k: wrong[k] for k in ("item", "unit", "i", "letter", "pred", "logodds")}}
    return out


def verdict(test: dict) -> dict:
    """The rules fixed before the run, on the test half's top shares."""
    none = test[str(LAYERS[0])]["none"]["top"]["mean"]
    rise = {L: {c: test[str(L)][c]["top"]["mean"] - none for c in ("exact", "connector")} for L in LAYERS}
    best = max(LAYERS, key=lambda L: rise[L]["exact"])
    if none >= 1 - MOVE_MIN:
        text = f"no room: the host already writes the letter at {none:.2f} of positions; the top-share reads do not count as a test, read the log-odds"
    elif rise[best]["exact"] < MOVE_MIN:
        text = (f"the write site is wrong: the exact letter at the deciding row raises the top share by at most {rise[best]['exact']:.2f} "
                f"(layer {best}) over {none:.2f}; next is the decoder's side")
    elif rise[best]["connector"] < rise[best]["exact"] / 2:
        text = (f"the read is the problem: at layer {best} the exact letter raises the top share by {rise[best]['exact']:.2f}, the connector "
                f"by {rise[best]['connector']:.2f}")
    else:
        text = (f"the connector carries the letter: at layer {best} it raises the top share by {rise[best]['connector']:.2f} against the exact "
                f"letter's {rise[best]['exact']:.2f}, over {none:.2f}")
    return {"none_top": none, "rise": rise, "best_layer": best, "text": text, "move_min": MOVE_MIN}


# ------------------------------------------------------------------------------------------------ one host
def host_run(lib, Z, name: str, m, tok, fit_items: list, rand_items: list, half: dict, out: pathlib.Path, save, rows_f) -> dict:
    import torch
    from infra.aws_pg.jobs.bytegraft_probe import LAMBDAS
    t0 = time.time()
    fit = forwards(lib, m, fit_items, LAYERS)
    fit_s = time.time() - t0
    save(f"{name}_fit_forwards", {"items": len(fit), "passes": sum(f["passes"] for f in fit), "correct": sum(f["correct"] for f in fit),
                                  "s_per_forward": round(fit_s / sum(f["passes"] for f in fit), 4)}, t0)

    t0 = time.time()
    n = len(fit)
    perm = np.random.default_rng(SEED).permutation(n)
    n_test = round(TEST_FRAC * n)
    n_val = round(VAL_FRAC * (n - n_test))
    word_of = np.concatenate([[k] * len(f["enc"]) for k, f in enumerate(fit)])
    X = np.concatenate([f["enc"] for f in fit])
    y = np.array([ord(c) - 97 for it in fit_items for c in it["word_or_sentence"]])
    part = np.empty(n, dtype=object)
    part[perm[:n_test]], part[perm[n_test:n_test + n_val]], part[perm[n_test + n_val:]] = "test", "val", "fit"
    read = ridge_fit(X, y, np.flatnonzero(part[word_of] == "fit"), np.flatnonzero(part[word_of] == "val"), LAMBDAS)
    held = np.flatnonzero(part[word_of] == "test")
    read_real = float((ridge_out(read, X[held]).argmax(1) == y[held]).mean())

    good = [k for k, f in enumerate(fit) if f["correct"]]
    ry = np.array([ord(c) - 97 for k in good for c in fit_items[k]["word_or_sentence"]], dtype=int)
    R = {L: np.concatenate([fit[k]["rows"][L] for k in good] + [np.zeros((0, X.shape[1]), dtype=np.float32)]) for L in LAYERS}
    D, typical, counts = {}, {}, np.bincount(ry, minlength=26)
    for L in LAYERS:
        D[L] = class_means(R[L], ry)[0] if good else np.zeros((26, X.shape[1]))
        norms = np.linalg.norm(D[L], axis=1)
        typical[L] = float(np.median(norms[counts >= MIN_ROWS])) if (counts >= MIN_ROWS).any() else None

    t1 = time.time()
    rand = forwards(lib, m, rand_items, LAYERS)
    rand_s = time.time() - t1
    P = [ridge_out(read, f["enc"]) for f in rand]
    truth = [np.array([ord(c) - 97 for c in it["word_or_sentence"]]) for it in rand_items]
    hit, true_letters = np.concatenate([p.argmax(1) == t for p, t in zip(P, truth)]), np.concatenate(truth)
    read_rand = float(hit.mean())
    by_letter = {chr(97 + c): float(hit[true_letters == c].mean()) for c in np.unique(true_letters)}
    np.savez(out / f"{name.replace('+', '_')}_states.npz", fit_enc=X.astype(np.float32), fit_letter=y, fit_word=word_of,
             **{f"fit_rows_{L}": R[L].astype(np.float32) for L in LAYERS}, fit_rows_letter=ry, read_W=read["W"], read_b=read["b"], read_mu=read["mu"], read_sd=read["sd"],
             **{f"write_{L}": D[L].astype(np.float32) for L in LAYERS}, write_counts=counts,
             rand_enc=np.concatenate([f["enc"] for f in rand]).astype(np.float32),
             **{f"rand_rows_{L}": np.concatenate([f["rows"][L] for f in rand]).astype(np.float32) for L in LAYERS})
    maps = {"read": {"lam": read["lam"], "real_heldout_accuracy": read_real, "random_accuracy": read_rand, "random_by_letter": by_letter,
                     "read_min": READ_MIN,
                     "bytes_fit": int((part[word_of] != "test").sum()), "bytes_heldout": len(held)},
            "write": {"items_correct": len(good), "of": n, "rows_per_letter": counts.tolist(), "typical_norm": typical},
            "random_forwards": {"items": len(rand), "passes": sum(f["passes"] for f in rand), "s_per_forward": round(rand_s / sum(f["passes"] for f in rand), 4)}}
    save(f"{name}_maps", maps, t0)
    if read_rand < READ_MIN or not good:
        return {"maps": maps, "stopped": f"read of the random strings {read_rand:.3f} below {READ_MIN}" if good else "no real-word item answered right"}

    dev = lambda v: torch.as_tensor(v, dtype=torch.float32, device=m.device)      # noqa: E731
    Dt = {L: dev(D[L]) for L in LAYERS}
    shuf = derangement(26, SEED)
    recs = []

    def run_cell(k, it, f, i, cond, L, g, vec):
        w, C = it["word_or_sentence"], f["C"]
        j, letter = 2 * i + 1, ord(w[i]) + 4
        logits = forward_at(lib, m, f["x"], f["mask"], C, j, L, vec)
        r = readout(lib, logits, C + j, letter, ord(w[i + 1]) + 4 if i + 1 < len(w) else None)
        rec = {"host": name, "item": it["id"], "unit": w, "half": half[it["id"]], "i": i, "n": len(w), "letter": w[i],
               "group": "first" if i == 0 else "last" if i == len(w) - 1 else "middle", "condition": cond, "layer": L, "gain": g, **r,
               "read_correct": bool(P[k][i].argmax() == ord(w[i]) - 97), "added_norm": None if vec is None else float(vec.norm()),
               "row_norm": None if L is None else float(np.linalg.norm(f["rows"][L][i]))}
        recs.append(rec)
        rows_f.write(json.dumps(rec) + "\n")

    def vectors(k, it, i, L, g):
        w, p = it["word_or_sentence"], dev(P[k])
        conn = g * (p[i] @ Dt[L])
        out = {"connector": conn, "exact": g * Dt[L][ord(w[i]) - 97], "shuffled": g * (p[i] @ Dt[L][shuf])}
        if i + 1 < len(w):
            out["wrong_byte"] = g * (p[i + 1] @ Dt[L])
        gen = torch.Generator().manual_seed(int(SEED + 1000003 * k + 1009 * i + L))
        r = torch.randn(conn.shape[0], generator=gen)
        out["random"] = dev(r / r.norm()) * conn.norm()
        return out

    t0 = time.time()
    order = [(k, it, f) for k, (it, f) in enumerate(zip(rand_items, rand))]
    for k, it, f in order:
        if half[it["id"]] != "fit":
            continue
        for i in range(len(it["word_or_sentence"])):
            run_cell(k, it, f, i, "none", None, None, None)
            for L in LAYERS:
                for g in GAINS:
                    v = vectors(k, it, i, L, g)
                    run_cell(k, it, f, i, "connector", L, g, v["connector"])
                    run_cell(k, it, f, i, "exact", L, g, v["exact"])
    rows_f.flush()
    fit_recs = [r for r in recs if r["half"] == "fit"]
    base = {(r["item"], r["i"]): r for r in fit_recs if r["condition"] == "none"}
    sweep = {str(L): {str(g): {c: cell([r for r in fit_recs if r["condition"] == c and r["layer"] == L and r["gain"] == g], base)
                               for c in ("connector", "exact")} for g in GAINS} for L in LAYERS}
    gain = {L: max(GAINS, key=lambda g: (sweep[str(L)][str(g)]["connector"]["logodds"]["mean"], -g)) for L in LAYERS}
    layer = max(LAYERS, key=lambda L: sweep[str(L)][str(gain[L])]["connector"]["logodds"]["mean"])
    save(f"{name}_fit_half", {"none": cell([r for r in fit_recs if r["condition"] == "none"], base), "sweep": sweep,
                              "gain": {str(L): g for L, g in gain.items()}, "free_running_layer": layer}, t0)

    t0 = time.time()
    for k, it, f in order:
        if half[it["id"]] != "test":
            continue
        for i in range(len(it["word_or_sentence"])):
            run_cell(k, it, f, i, "none", None, None, None)
            for L in LAYERS:
                v = vectors(k, it, i, L, gain[L])
                for c in CONDITIONS[1:]:
                    if c in v:
                        run_cell(k, it, f, i, c, L, gain[L], v[c])
    rows_f.flush()
    test_recs = [r for r in recs if r["half"] == "test"]
    base = {(r["item"], r["i"]): r for r in test_recs if r["condition"] == "none"}
    none = cell([r for r in test_recs if r["condition"] == "none"], base)
    test = {str(L): {"none": none, **{c: cell([r for r in test_recs if r["condition"] == c and r["layer"] == L], base) for c in CONDITIONS[1:]}}
            for L in LAYERS}
    v = verdict(test)
    save(f"{name}_test_half", {"verdict": v["text"], "gain": {str(L): g for L, g in gain.items()}}, t0)

    t0 = time.time()
    dec = []
    for k, it, f in order:
        if half[it["id"]] != "test":
            continue
        plain = Z.decode(m, tok, it)
        vecs = [gain[layer] * (dev(P[k])[i] @ Dt[layer]) for i in range(len(it["word_or_sentence"]))]
        row, written = free_decode(lib, Z, m, tok, it, layer, vecs)
        dec.append({"host": name, "item": it["id"], "unit": it["word_or_sentence"], "gold": it["gold"], "layer": layer, "gain": gain[layer],
                    "plain": plain["generated"].decode("utf-8", "replace"), "plain_correct": bool(plain["correct"]),
                    "connector": row["generated"].decode("utf-8", "replace"), "connector_correct": bool(row["correct"]),
                    "written": written, "letters_written": len({w for w in written if w < len(it["word_or_sentence"])})})
    with (out / "decodes.jsonl").open("a") as fh:
        fh.writelines(json.dumps(d) + "\n" for d in dec)
    free = {"layer": layer, "gain": gain[layer], "items": len(dec),
            "plain": boot([[100.0 * d["plain_correct"]] for d in dec]), "connector": boot([[100.0 * d["connector_correct"]] for d in dec]),
            "connector_minus_plain": boot([[100.0 * (d["connector_correct"] - d["plain_correct"])] for d in dec]),
            "letters_written_share": float(np.mean([d["letters_written"] / len(d["unit"]) for d in dec])) if dec else None,
            "samples": {"right": next((d for d in dec if d["connector_correct"]), None), "wrong": next((d for d in dec if not d["connector_correct"]), None)}}
    save(f"{name}_free_running", {k: free[k] for k in ("layer", "gain", "plain", "connector", "letters_written_share")}, t0)
    return {"maps": maps, "fit_half": {"sweep": sweep, "gain": {str(L): g for L, g in gain.items()}, "free_running_layer": layer},
            "test_half": test, "verdict": v, "free_running": free, "stopped": None}


def table(hosts: dict) -> str:
    f = lambda c: "-" if c["mean"] is None else f"{c['mean']:6.2f} [{c['interval'][0]:6.2f}, {c['interval'][1]:6.2f}]"   # noqa: E731
    lines = []
    for name, h in hosts.items():
        mp = h["maps"]
        lines.append(f"{name}: read {mp['read']['real_heldout_accuracy']:.3f} on held-out real words, {mp['read']['random_accuracy']:.3f} on "
                     f"random strings (stop below {READ_MIN}); write maps from {mp['write']['items_correct']} of {mp['write']['of']} real "
                     f"words answered right; typical norm {mp['write']['typical_norm']}")
        if h["stopped"]:
            lines.append(f"  stopped: {h['stopped']}")
            continue
        lines.append(f"  gains chosen on the fit half {h['fit_half']['gain']}; test half, per layer and condition: log-odds of the correct "
                     "letter | top share | change in log-odds against none | letter i+1's change | added norm / row norm")
        for L, conds in h["test_half"].items():
            for c, x in conds.items():
                ratio = "" if x["added_over_row_norm"] is None else f"{x['added_over_row_norm']:.2f}"
                lines.append(f"  L{L:>2s} {c:10s} {f(x['logodds'])} | {f(x['top'])} | {f(x['logodds_change'])} | "
                             f"{f(x['logodds_next_change'])} | {ratio}")
        fr = h["free_running"]
        lines.append(f"  free-running decode, layer {fr['layer']} gain {fr['gain']}, {fr['items']} test items: plain {f(fr['plain'])}, connector "
                     f"{f(fr['connector'])}, letters written {fr['letters_written_share']}")
        lines.append(f"  verdict: {h['verdict']['text']}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the job
def run(a) -> dict:
    import torch
    from infra.aws_pg.jobs.bytegraft_look2 import fetch_patch, read_bytes
    from infra.aws_pg.jobs.bytegraft_probe import MODELING_MD5, modeling_md5, pick_words
    from infra.aws_pg.jobs.bytegraft_rand import bank_files, build_items
    from infra.pg import bytegraft_lib as lib
    out, work = pathlib.Path(a.out), pathlib.Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if a.core == "real" else "cpu"
    (work / "lib.json").write_text(json.dumps({"core": a.core, "seed": 0, "device": device}))
    lib.boot(str(work / "lib.json"))
    I, M, Z = lib.core.items, lib.core.models, lib.core.score
    m_ = {"job": "bytegraft_connector", "status": "running", "steps": {}, "constants": {
        "layers": LAYERS, "gains": GAINS, "read_min": READ_MIN, "move_min": MOVE_MIN, "n_fit": a.n_fit, "seed": SEED}}

    def save(step, value, t0):
        m_["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
        (out / "metrics.json").write_text(json.dumps(m_, indent=1, default=str))
        print(f"[{step}] {json.dumps(value, default=str)[:400]}", flush=True)

    t0 = time.time()
    files = bank_files(a.bank, ("dev.jsonl", "train_rand_words.txt", "vocab.txt", "train_words.txt"), read_bytes)
    (work / "dev.jsonl").write_bytes(files["dev.jsonl"])
    dev = I.load_set(work / "dev.jsonl")
    exclude = set(files["train_rand_words.txt"].decode().split()) | {x["word_or_sentence"] for x in dev}
    rand_items = [x for x in build_items(I, dev, ("spell",), exclude) if x["condition"] == "rand"][:a.n_rand]
    picked = pick_words(files["vocab.txt"].decode().split(), files["train_words.txt"].decode().split(), a.n_fit)
    fit_items = spell_items(I, [w for w, _ in picked], "conn_fit")
    ids = sorted(x["id"] for x in rand_items)
    random.Random(f"{SEED}:connector:half").shuffle(ids)
    half = {x: "fit" if k < len(ids) // 2 else "test" for k, x in enumerate(ids)}
    (out / "items.jsonl").write_text("".join(json.dumps({**x, "half": half.get(x["id"])}) + "\n" for x in rand_items + fit_items))
    save("items", {"random": len(rand_items), "fit_words": len(fit_items), "by_source": dict(collections.Counter(s for _, s in picked)),
                   "halves": dict(collections.Counter(half.values())), "letters": sum(len(x["word_or_sentence"]) for x in rand_items)}, t0)

    p0 = fetch_patch(a.p0, work / "p0", M)
    hosts, stopped = {}, {}
    rows_f = (out / "rows.jsonl").open("w")
    for name in a.hosts.split(","):
        t0 = time.time()
        m = M.load(KEYS[name], device=device)
        if name == "S+P0":
            s_state = M.state_of(m)
            n_p0 = M.validate(p0, M.keys_shapes(s_state), cap=10 ** 12)
            M.load_state(m, M.apply(s_state, p0))
            del s_state
        md5 = modeling_md5(m)
        assert a.core != "real" or md5 == MODELING_MD5, f"{name} loaded modeling_bolmo.py with md5 {md5}, not {MODELING_MD5}"
        assert str(next(m.parameters()).dtype) == "torch.float32", name
        tok = lib.tokenizer(m)
        save(f"{name}_load", {"modeling_md5": md5, **({"p0_N": n_p0} if name == "S+P0" else {})}, t0)
        with torch.no_grad():
            hosts[name] = host_run(lib, Z, name, m, tok, fit_items, rand_items, half, out, save, rows_f)
        if hosts[name]["stopped"]:
            stopped[name] = hosts[name]["stopped"]
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    rows_f.close()
    m_["hosts"] = hosts
    text = table(hosts)
    (out / "table.txt").write_text(text + "\n")
    m_["status"] = "finished" if not stopped else f"partial: stopped {sorted(stopped)}"
    save("summary", {"stopped": stopped, "verdicts": {k: h["verdict"]["text"] for k, h in hosts.items() if not h["stopped"]}}, time.time())
    print(text, flush=True)
    if stopped:
        raise SystemExit(f"{m_['status']}: {stopped}")
    print("BYTEGRAFT_CONNECTOR_OK", flush=True)
    return m_


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/connector")
    ap.add_argument("--bank", required=True, help="the item-set folder, S3 or local: dev.jsonl, train_rand_words.txt, vocab.txt, train_words.txt, manifest.json")
    ap.add_argument("--p0", required=True, help="the stored commit folder of P0, written for S (S3 or local)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the dry run)')
    ap.add_argument("--hosts", default=",".join(HOSTS))
    ap.add_argument("--n-fit", type=int, default=N_FIT, help="real words whose spell prompts fit the read and the write")
    ap.add_argument("--n-rand", type=int, default=100, help="random-string spell items (rand_1's, in its order)")
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    run(a)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
