"""BYTEGRAFT letter probe (SPEC.md adoption L6, GRAFT.md G1; run `letters_1`; exploratory, no claim). The question: how much of a word's
middle letters is lost when its bytes are pooled into one row, in S, in F and in O. The chain a letter has to survive, read at every
state on held-out words: the byte encoder's state at the word's last byte ("enc_last", the state pooling hands to the body), the
body's input row (layer 0), each later body layer, at the word's last row and as the mean of its rows, for S and for F; beside O's
token rows at each layer.

The step's three lines (MISSION.md). Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one
seeded probe set. Intention: learn how much of the middle letters, which token rows are known to hold poorly (research pass 5 §A:
Hiraoka and Okazaki 2402.09808, Kaushal and Mahowald 2206.02608), survives pooling into a word's body row. The surprise is F's body
rows holding the middle letters where S's do not: then Stage 2 taught the encoder to pack the letters into the row, and a connector
from per-byte states competes with that packing. If neither S's nor F's rows hold them, the per-byte states are the only place the
letters live, and the connector's source is settled.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_probe --type g6e.4xlarge \\
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
        --s3-prefix results/bytegraft/probe/letters_1 \\
        --args " --out /work/out --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/"

Words: every word of the item-set folder's vocab.txt (the 1,000 published CUTE words) with 4 to 10 letters a to z (868, "published"),
then words of train_words.txt (149,998: the words of the CUTE-style training shard, which F's Stage 2 trained on) with 4 to 10 letters,
not in vocab.txt, drawn with SEED up to --n-words ("train_words"); each record also scores the two sources apart. Both files are
checked against the folder's manifest.json. Each word sits in one carrier, PREFIX + word + SUFFIX, in the tasks' quoting
(`" word "`); O, S and F read the same text. A word whose last byte, the space after it and the quote all close no patch in S or F
sits in no body row there; it is counted and left out of every model's probes. Split by stem (`stem`), so inflections of one word stay
on one side; stems drawn with SEED until FIT_FRAC of the words fit.

States, one plain forward per word and model, fp32, batch 1:
  O     the input of body layer 0 (the token embeddings, checked equal to the embedding row) and the output of each layer, at the
        word's last token ("last") and as the mean over its tokens ("mean"). The word's tokens are those whose character offsets meet
        its span, which is known by construction; [BOS] + ids, as `token_decode` reads.
  S, F  the body's input rows and the output of each layer, at the row of the patch that holds the word's last byte ("last") and as the
        mean over the rows of the patches that hold any of its bytes ("mean"), on the predictor's own parse; and the local encoder's
        per-byte output before pooling (`modeling_bolmo.py:740-741`, returned at :772, pooled at :761-766) at the word's bytes
        (`enc_bytes`). "enc_last" is the state at the word's last byte. "last" and "enc_last" are scored on the words whose last byte
        closes a patch, where body layer 0 "last" is out_projection of enc_last (:761-767); the other words are scored apart ("open").
        Two encoder sites are kept as labelled records, not in the chain: OWN, the state at letter k's own byte, which holds that
        byte's embedding, is the positive control (it must read at least CONTROL_MIN at every position with at least CONTROL_FIT fit
        words, else the run stops before writing tables); "enc_mean", the mean over the word's bytes, holds the bag of their byte
        embeddings. By construction (review N1): pos-1 at enc_last and at body layer 0 "last" on closing words holds the last letter's
        byte embedding; for a one-token word body layer 0 also holds the whole word's subword embedding.
  Checks: on each model's first word the hooked states are compared with the model's own `output_hidden_states` when it gives them;
        the md5 of the `modeling_bolmo.py` S and F loaded must be MODELING_MD5.
Targets: the letter at position k from the start ("pos+k") and from the end ("pos-k"), k 1 to 10, a 27-way class (26 letters and "none"
for a word shorter than k), scored only where the word has a letter there, as the argmax over the 26 letters; "middle", the letters at
positions 3 to n−2, scored by each position's pos+k probe; and "has_x", whether the word holds letter x, for PRESENCE. Words of
DECIDING letters or more are the deciding set; shorter words are scored apart ("short"). Every probe fits on all fit words.
Probes per state array: ridge regression onto one-hot classes (features standardized on the fit words; the ridge from LAMBDAS chosen per
target by squared error on a fixed 20% of the fit words, then refitted on all), and an MLP (one hidden layer, MLP sizes, steps and seed
fixed, every target a head on the shared hidden layer, cross-entropy). Controls: the most frequent class on the scored test words;
shuffled labels (the fit words' labels permuted, SHUFFLES permutations for ridge, one for the MLP); a random-embedding control, the same
two probes on a fixed random vector per key, keyed as each site's input is keyed: per token id (O), per patch text (S, F body sites),
per (byte, the id of the longest dolma2 token ending at it) for the encoder sites (`tokenization_bolmo.py:209-240`, the subword the
encoder adds to the byte, `modeling_bolmo.py:655-661`); none at OWN. Interval: 2.5 and 97.5 percentiles over DRAWS resamples of the test
words, SEED, the same resamples for every record. The best layer of a site is chosen per target on the ridge probe's validation
accuracy, never on test words, and both probes are reported at it.

Output in --out: metrics.json (status, words, exclusions, split, checks, seconds per forward, records, positive control, best),
items.jsonl (word, source, stem, O's tokens, S's and F's patches over the word, whether its last byte closes a patch, split),
states/<model>_<site>.npy (float32 [words, layers or bytes, width], items.jsonl's order, every word read; enc_bytes padded with zeros
past the word), predictions.npz, table.txt (the chain for the middle letters, then every position, the open words, the short words,
the positive control).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import pathlib
import random
import subprocess
import sys
import time

import numpy as np

SEED = 20261105
PREFIX, SUFFIX = 'Here is the word " ', ' ".'
LENGTHS = (4, 10)
N_WORDS = 3000
FIT_FRAC = 0.7
INNER_FRAC = 0.8                                      # of the fit words, the part that fits while the ridge is chosen on the rest
LAMBDAS = tuple(10.0 ** k for k in range(-3, 6))      # ridge per fitted word: λ·n is added to each squared singular value
DRAWS = 10_000
SHUFFLES = 10                                         # ridge label permutations; they share the probe's SVDs
MLP = {"hidden": 256, "steps": 300, "lr": 1e-3, "weight_decay": 1e-2}
DECIDING = 6
PRESENCE = "aeirs"                                    # the five letters held by 40% to 56% of the 3,000 words
NONE = 26
TO_Y = ("ies", "ied", "ier", "ily")                   # cities, studied, earlier, happily: the stem ends in y
SUFFIXES = ("ings", "ness", "ers", "est", "ing", "es", "ed", "er", "ly", "s")
OWN = "ctrl_own_byte"
CONTROL_MIN, CONTROL_FIT = 0.95, 300
MODELING_MD5 = "d09585a7b7f86d5cd58ff0f583e88841"
POS = [f"pos+{k}" for k in range(1, LENGTHS[1] + 1)] + [f"pos-{k}" for k in range(1, LENGTHS[1] + 1)]
TARGETS = POS + [f"has_{c}" for c in PRESENCE]
KEYS = {"O": "token_1b", "S": "stage1_1b", "F": "final_1b"}
WORD_FILES = ("vocab.txt", "train_words.txt")


def text_of(word: str) -> str:
    return PREFIX + word + SUFFIX


def eligible(word: str) -> bool:
    return LENGTHS[0] <= len(word) <= LENGTHS[1] and word.isascii() and word.isalpha() and word.islower()


def pick_words(published: list, train: list, n: int, seed: int = SEED) -> list:
    """[(word, source)]: every eligible published word, then eligible train words not among them, drawn with `seed`, up to `n`."""
    pub = sorted({w for w in published if eligible(w)})
    pool = sorted({w for w in train if eligible(w)} - set(pub))
    assert len(pub) < n <= len(pub) + len(pool), f"{len(pub)} published and {len(pool)} train words cannot make {n}"
    return [(w, "published") for w in pub] + [(w, "train_words") for w in random.Random(seed).sample(pool, n - len(pub))]


def stem(word: str) -> str:
    """One rule, applied once: an ending in TO_Y becomes y (cities, city: city); else the first of SUFFIXES the word ends in is cut when
    3 letters stay (buildings, building, build: build; makers, maker, making: mak); then a final e goes (make: mak) and one letter of a
    final doubled consonant (running: run). Crude on purpose: it can only put more words on one side (forest goes with for)."""
    for suf in TO_Y:
        if word.endswith(suf) and len(word) - len(suf) >= 2:
            return word[:-len(suf)] + "y"
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[:-len(suf)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    return word


def split_words(words: list, frac: float = FIT_FRAC, seed: int = SEED) -> np.ndarray:
    """True for the words that fit the probes: whole stems drawn in a seeded order until `frac` of the words fit, so no stem is on both
    sides. A repeated word is refused."""
    if len(set(words)) != len(words):
        raise ValueError(f"{len(words) - len(set(words))} repeated words; the split is by word")
    by: dict = {}
    for i, w in enumerate(words):
        by.setdefault(stem(w), []).append(i)
    fit = np.zeros(len(words), dtype=bool)
    for s in np.random.default_rng(seed).permutation(sorted(by)):
        if fit.sum() >= round(frac * len(words)):
            break
        fit[by[s]] = True
    return fit


def labels(words: list) -> dict:
    out = {}
    for k in range(1, LENGTHS[1] + 1):
        out[f"pos+{k}"] = np.array([ord(w[k - 1]) - 97 if len(w) >= k else NONE for w in words])
        out[f"pos-{k}"] = np.array([ord(w[-k]) - 97 if len(w) >= k else NONE for w in words])
    for c in PRESENCE:
        out[f"has_{c}"] = np.array([int(c in w) for w in words])
    return out


def n_classes(target: str) -> int:
    return 27 if target in POS else 2


def scored(target: str) -> int:
    """The classes the argmax runs over: the 26 letters for a position, both for a presence read."""
    return 26 if target in POS else 2


def class_name(target: str, c: int) -> str:
    return chr(97 + c) if target in POS else ("no", "yes")[c]


# ------------------------------------------------------------------------------------------------ positions and states
def o_positions(tok, words: list) -> list:
    """Per word, [BOS] + ids and the positions of the tokens whose character offsets meet the word's span in the carrier, a span known
    by construction (never found by searching decoded text: the carrier holds "word" itself). Raises when those tokens do not decode
    to the word (the space before it aside), when the offsets skip a token, or when the ids do not decode to the carrier text, so a
    token that crosses the word's ends or wrong offsets stop the job before any model loads."""
    ws, out = len(PREFIX), []
    for w in words:
        text, we = text_of(w), len(PREFIX) + len(w)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        js = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if s < we and e > ws]
        toks = tok.convert_ids_to_tokens([ids[j] for j in js])
        if ids != tok.encode(text, add_special_tokens=False) or tok.decode(ids, clean_up_tokenization_spaces=False) != text:
            raise ValueError(f"{w!r}: the tokenizer's ids do not give back the carrier text {text!r}")
        if not js or js != list(range(js[0], js[-1] + 1)) or tok.decode(ids[js[0]:js[-1] + 1], clean_up_tokenization_spaces=False).strip() != w:
            raise ValueError(f"{w!r}: tokens {toks} at offsets {[enc['offset_mapping'][j] for j in js]} do not decode to the word")
        out.append({"ids": [tok.bos_token_id] + ids, "pos": [j + 1 for j in js], "tokens": toks})
    return out


def word_rows(mask: np.ndarray, first: int, last: int):
    """The body rows of the patches that hold bytes first to last, or None when byte `last` is in no patch. `mask` is True at the last
    byte of each patch and at position 0 (BOS) (`modeling_bolmo.py:1034`; `_pool` keeps those positions in order, :680-692), so byte
    t >= 1 is in patch sum(mask[:t]). A byte after the last True is in no patch: in a prefill the last position is never a boundary
    (:400)."""
    assert first >= 1, first
    n = int(mask.sum())
    rows = list(range(int(mask[:first].sum()), int(mask[:last].sum()) + 1))
    return None if rows[-1] >= n else rows


def _layer_hooks(layers, got: dict) -> list:
    """Hooks that put the input of layer 0 at got[0] and the output of layer i at got[i + 1], each [1, rows, width]."""
    first = layers[0].register_forward_pre_hook(lambda m, a, kw: got.__setitem__(0, a[0] if a else kw["hidden_states"]), with_kwargs=True)
    return [first] + [layer.register_forward_hook(lambda m, a, out, i=i: got.__setitem__(i + 1, out[0] if isinstance(out, tuple) else out))
                      for i, layer in enumerate(layers)]


def hidden_check(out, got: dict, norm) -> str:
    """The hooked states against the model's own `output_hidden_states` from the same forward: every state but the last must be equal
    (else this raises); the last is equal, or the model's final norm of the hooked output, or the model's last_hidden_state of another
    shape (Bolmo's is per byte, after the local decoder)."""
    import torch
    hs = getattr(out, "hidden_states", None)
    if hs is None:
        return "not offered: the model returned no hidden_states"
    assert len(hs) == len(got), f"{len(hs)} hidden_states against {len(got)} hooked states"
    for i in range(len(hs) - 1):
        assert torch.equal(hs[i], got[i]), f"hidden_states[{i}] differs from the hooked state {i}"
    last, g = hs[-1], got[len(hs) - 1]
    if last.shape == g.shape and torch.equal(last, g):
        return f"equal at all {len(hs)} states"
    if last.shape == g.shape and torch.allclose(norm(g), last, rtol=1e-5, atol=1e-5):
        return f"equal at {len(hs) - 1} states; the last is the final norm of hooked state {len(hs) - 1}"
    assert last.shape != g.shape, f"hidden_states[{len(hs) - 1}] has the hooked state's shape but neither equals it nor its norm"
    return f"equal at {len(hs) - 1} states; the last, shape {tuple(last.shape)}, is the model's last_hidden_state, not a body state"


def modeling_md5(model) -> str:
    return hashlib.md5(pathlib.Path(inspect.getfile(type(model))).read_bytes()).hexdigest()


def _store(sites: dict, k: int, n: int, states: dict) -> None:
    for name, v in states.items():
        v = v.reshape(-1, v.shape[-1]).numpy()
        if name not in sites:
            sites[name] = np.zeros((n, *v.shape), dtype=np.float32)
        sites[name][k] = v


def read_bolmo(model, tok, words: list, prompt_ids) -> tuple:
    """({site: float32 [words, layers or bytes, width]}, one row per word, seconds in forwards, the hidden-state check). One plain
    forward per word on the predictor's parse, read from the local encoder's own output (h_byte before pooling, and the mask the body ran
    on). A word whose last byte is in no patch keeps zero body states and is flagged `no_patch`."""
    import torch
    inner, got = model.model, {}
    hooks = [inner.local_encoder.register_forward_hook(lambda m, a, out: got.__setitem__("enc", out))] + _layer_hooks(inner.layers, got)
    sites, rows_out, seconds, p0, check = {}, [], 0.0, 1 + len(PREFIX.encode()), None
    for k, w in enumerate(words):
        ids, last = prompt_ids(tok, text_of(w)), p0 + len(w) - 1
        assert ids[p0:last + 1] == [b + 4 for b in w.encode()], w
        got.clear()
        t0 = time.time()
        with torch.no_grad():
            out = model(torch.tensor([ids], device=model.device), use_cache=False, output_hidden_states=k == 0)
        seconds += time.time() - t0
        h_byte, _, _, mask = got["enc"]
        mask = mask[0].cpu().numpy().astype(bool)
        n_layers = len(inner.layers) + 1
        if k == 0:
            check = hidden_check(out, {i: got[i] for i in range(n_layers)}, inner.norm)
        rows = word_rows(mask, p0, last)
        body = torch.stack([got[i][0] for i in range(n_layers)]).float().cpu()
        assert body.shape[1] == int(mask.sum()) and h_byte.shape[1] == len(ids), (w, body.shape, int(mask.sum()), h_byte.shape)
        enc = torch.zeros(LENGTHS[1], h_byte.shape[-1])
        enc[:len(w)] = h_byte[0, p0:last + 1].float().cpu()
        zero = torch.zeros(body.shape[0], body.shape[-1])
        _store(sites, k, len(words), {"last": body[:, rows[-1]] if rows else zero, "mean": body[:, rows].mean(1) if rows else zero,
                                      "enc_bytes": enc})
        ends, expanded = np.flatnonzero(mask), tok.expand_byte_ids(ids)
        rows_out.append({"rows": rows, "no_patch": rows is None, "last_byte_is_boundary": bool(mask[last]),
                         "patches": [bytes(x - 4 for x in ids[ends[r - 1] + 1:ends[r] + 1]).decode() for r in rows or []],
                         "enc_keys": [(ids[t], expanded[t]) for t in range(p0, last + 1)]})
    for h in hooks:
        h.remove()
    return sites, rows_out, seconds, check


def read_o(model, words: list, pos: list) -> tuple:
    """({site: float32 [words, layers, width]}, seconds in forwards, the hidden-state check). Layer 0 at the last token is checked equal
    to the token's embedding row, so it is the token embedding of the word's last token alone."""
    import torch
    got, sites, seconds, check = {}, {}, 0.0, None
    hooks = _layer_hooks(model.model.layers, got)
    emb, n_layers = model.model.embed_tokens.weight, len(model.model.layers) + 1
    for k, (w, p) in enumerate(zip(words, pos)):
        got.clear()
        t0 = time.time()
        with torch.no_grad():
            out = model(torch.tensor([p["ids"]], device=model.device), use_cache=False, output_hidden_states=k == 0)
        seconds += time.time() - t0
        if k == 0:
            check = hidden_check(out, {i: got[i] for i in range(n_layers)}, model.model.norm)
        body = torch.stack([got[i][0] for i in range(n_layers)]).float()
        assert torch.equal(body[0, p["pos"][-1]], emb[p["ids"][p["pos"][-1]]].float()), f"{w}: layer 0 is not the token embedding"
        body = body.cpu()
        _store(sites, k, len(words), {"last": body[:, p["pos"][-1]], "mean": body[:, p["pos"]].mean(1)})
    for h in hooks:
        h.remove()
    return sites, seconds, check


def random_rows(keys: list, width: int, seed: int) -> dict:
    """The random-embedding control: one fixed Gaussian vector per distinct key, drawn in order of first appearance; {"last": the
    vector of each word's last key, "mean": the mean over its keys}, each [words, width]."""
    index: dict = {}
    for ks in keys:
        for x in ks:
            index.setdefault(x, len(index))
    table = np.random.default_rng(seed).standard_normal((len(index), width)).astype(np.float32)
    return {"last": np.stack([table[index[ks[-1]]] for ks in keys]), "mean": np.stack([table[[index[x] for x in ks]].mean(0) for ks in keys])}


# ------------------------------------------------------------------------------------------------ probes
def _permuted(y: np.ndarray, fit: np.ndarray, perm: np.ndarray) -> np.ndarray:
    y = y.copy()
    y[fit] = y[fit][perm]
    return y


def ridge_probe(X: np.ndarray, ys: dict, ix: dict, shuffles: int) -> dict:
    """{target: {"lam", "val_acc", "val", "test", "shuffled"}}: per target the ridge with the least squared error on ix["val"] after
    fitting ix["inner"] (the ridge's own loss; accuracy ties at 1.0 on separable known answers, and the largest tied ridge then lets the
    class prior win), its accuracy and predictions there, and the refit on every fit word scored on ix["test"]; "shuffled"
    holds the test predictions of the same probe on the fit words' labels permuted by each of the first `shuffles` permutations, each
    with its own ridge choice. Every column shares the two SVDs; features are standardized on the rows fitted."""
    kinds = [("true", t) for t in ys] + [(k, t) for k in range(shuffles) for t in ys]
    lab = {(kd, t): ys[t] if kd == "true" else _permuted(ys[t], ix["fit"], ix["perms"][kd]) for kd, t in kinds}
    cols, c0 = {}, 0
    for key in kinds:
        cols[key] = slice(c0, c0 + n_classes(key[1]))
        c0 += n_classes(key[1])
    Y = np.concatenate([np.eye(n_classes(key[1]))[lab[key]] for key in kinds], 1)

    def preds(fit, held):
        A, B = X[fit], X[held]
        mu, sd = A.mean(0), A.std(0)
        sd[sd == 0] = 1.0
        A, B = (A - mu) / sd, (B - mu) / sd
        ybar = Y[fit].mean(0)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        UtY, BV = U.T @ (Y[fit] - ybar), B @ Vt.T
        for lam in LAMBDAS:
            P = (BV * (s / (s * s + lam * len(A)))) @ UtY + ybar
            err = ((P - Y[held]) ** 2)
            yield ({key: P[:, sl][:, :scored(key[1])].argmax(1) for key, sl in cols.items()},
                   {key: err[:, sl].sum(1) for key, sl in cols.items()})

    val = list(preds(ix["inner"], ix["val"]))
    test = [p for p, _ in preds(ix["fit"], ix["test"])]
    out = {t: {"shuffled": []} for t in ys}
    for key in kinds:
        y, keep = lab[key][ix["val"]], lab[key][ix["val"]] != NONE
        acc = [float((v[key][keep] == y[keep]).mean()) for v, _ in val]
        j = min(range(len(LAMBDAS)), key=lambda i: float(val[i][1][key][keep].mean()))
        val_pred = val[j][0]
        if key[0] == "true":
            out[key[1]].update(lam=LAMBDAS[j], val_acc=acc[j], val=val_pred[key], test=test[j][key])
        else:
            out[key[1]]["shuffled"].append(test[j][key])
    return out


def mlp_probe(X: np.ndarray, ys: dict, fit: np.ndarray, test: np.ndarray, device: str, seed: int = SEED) -> dict:
    """{target: test predictions} from one MLP: standardized features, one hidden layer of MLP["hidden"] ReLU units, one head per
    target, the sum of the heads' cross-entropies, AdamW for MLP["steps"] full-batch steps, torch seeded with `seed`."""
    import torch
    torch.manual_seed(seed)
    A, B = X[fit], X[test]
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    A, B = (torch.tensor((v - mu) / sd, dtype=torch.float32, device=device) for v in (A, B))
    heads: dict = {}                                  # class count to its targets, so each group of heads is one cross-entropy call
    for t in ys:
        heads.setdefault(n_classes(t), []).append(t)
    width = sum(n * len(ts) for n, ts in heads.items())
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], MLP["hidden"]), torch.nn.ReLU(), torch.nn.Linear(MLP["hidden"], width)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=MLP["lr"], weight_decay=MLP["weight_decay"])
    Y = {n: torch.tensor(np.stack([ys[t][fit] for t in ts], 1), device=device).reshape(-1) for n, ts in heads.items()}

    def split(out):
        c0, got = 0, {}
        for n, ts in heads.items():
            got[n] = out[:, c0:c0 + n * len(ts)].reshape(len(out), len(ts), n)
            c0 += n * len(ts)
        return got

    for _ in range(MLP["steps"]):
        opt.zero_grad()
        sum(torch.nn.functional.cross_entropy(o.reshape(-1, n), Y[n]) * len(heads[n]) for n, o in split(net(A)).items()).backward()
        opt.step()
    with torch.no_grad():
        got = split(net(B))
    return {t: got[n][:, j, :scored(t)].argmax(1).cpu().numpy() for n, ts in heads.items() for j, t in enumerate(ts)}


def probe_group(X, ys: dict, ix: dict, device: str, control: bool) -> dict:
    """Both probes on one state array (or, for OWN, one array per target): {("ridge" | "mlp", target): predictions}. A control group
    (the random-embedding control) runs no shuffles."""
    out = {}
    for t, Xt in ({t: X[t] for t in ys} if isinstance(X, dict) else {None: X}).items():
        yt = {t: ys[t]} if t is not None else ys
        Xt = Xt.astype(np.float64)
        for tt, v in ridge_probe(Xt, yt, ix, 0 if control else SHUFFLES).items():
            out["ridge", tt] = v
        m = mlp_probe(Xt, yt, ix["fit"], ix["test"], device)
        sh = {} if control else mlp_probe(Xt, {tt: _permuted(y, ix["fit"], ix["perms"][0]) for tt, y in yt.items()}, ix["fit"], ix["test"], device)
        for tt in yt:
            out["mlp", tt] = {"test": m[tt], "shuffled": [sh[tt]] if sh else []}
    return out


def indices(fit_mask: np.ndarray, seed: int = SEED) -> dict:
    fit, test = np.flatnonzero(fit_mask), np.flatnonzero(~fit_mask)
    order = np.random.default_rng(seed + 1).permutation(fit)
    n_in = round(INNER_FRAC * len(fit))
    idx = np.random.default_rng(seed).integers(0, len(test), (DRAWS, len(test)))
    counts = np.stack([np.bincount(r, minlength=len(test)) for r in idx]).astype(np.float32)
    perm = np.random.default_rng(seed + 2)
    return {"fit": fit, "test": test, "inner": np.sort(order[:n_in]), "val": np.sort(order[n_in:]),
            "perms": [perm.permutation(len(fit)) for _ in range(SHUFFLES)], "counts": counts}


# ------------------------------------------------------------------------------------------------ scores
def _score(num: np.ndarray, den: np.ndarray, counts: np.ndarray) -> tuple:
    """Accuracy num/den summed over test words, and its interval over the resampled test words; a resample that draws none of the scored
    words (a small set, such as the open words) says nothing and is left out."""
    d = counts @ den.astype(np.float32)
    lo, hi = np.percentile((counts @ num.astype(np.float32))[d > 0] / d[d > 0], [2.5, 97.5])
    return float(num.sum() / den.sum()), [float(lo), float(hi)]


def _middle(pred: dict, lab: dict, rows: np.ndarray, lengths: np.ndarray) -> tuple:
    """(correct, scored) per word for the letters at positions 3 to n−2, each scored by its own pos+k predictions `pred`."""
    num, den = np.zeros(len(rows)), np.zeros(len(rows))
    for k in range(3, LENGTHS[1] - 1):
        on = lengths[rows] - 2 >= k
        if f"pos+{k}" in pred:
            num += on * (pred[f"pos+{k}"] == lab[f"pos+{k}"][rows])
        den += on
    return num, den


def scored_sets(model: str, site: str, deciding: np.ndarray, closing: dict) -> dict:
    """The test words a record scores. S's and F's "last" and "enc_last" read the word's own last byte only when that byte closes a
    patch (review C1), so their deciding and short sets keep those words and "open" holds the deciding words where it does not."""
    sets = {"deciding": deciding, "short": ~deciding}
    if model in closing and site in ("last", "enc_last"):
        c = closing[model]
        sets = {"deciding": deciding & c, "short": ~deciding & c, "open": deciding & ~c}
    return sets


def records(key: tuple, got: dict, lab: dict, ix: dict, words: list, lengths: np.ndarray, sources: np.ndarray, closing: dict) -> list:
    """One record per probe, target (and "middle") and scored set, with the two word sources scored apart (review N3)."""
    model, site, layer, control = key
    test, out = ix["test"], []
    sets = scored_sets(model, site, lengths[test] >= DECIDING, {m: c[test] for m, c in closing.items()})
    src = sources[test]
    for probe in ("ridge", "mlp"):
        targets = [t for t in TARGETS if (probe, t) in got]
        for t in targets + (["middle"] if "pos+3" in targets else []):
            if t == "middle":
                pred = {tt: got[probe, tt]["test"] for tt in targets}
                num, den = _middle(pred, lab, test, lengths)
                shuffled = [_middle({tt: got[probe, tt]["shuffled"][s] for tt in targets}, lab, test, lengths) for s in
                            range(len(got[probe, "pos+3"]["shuffled"]))]
                maj = {f"pos+{k}": np.full(len(test), np.bincount(lab[f"pos+{k}"][test][lengths[test] - 2 >= k], minlength=27)[:26].argmax())
                       for k in range(3, LENGTHS[1] - 1)}
                maj_num, _ = _middle(maj, lab, test, lengths)
                val_acc = None
                if probe == "ridge":
                    vn, vd = _middle({tt: got[probe, tt]["val"] for tt in targets}, lab, ix["val"], lengths)
                    val_acc = float(vn.sum() / vd.sum())
                for name, on in sets.items():
                    if (den * on).sum() == 0:
                        continue
                    acc, iv = _score(num * on, den * on, ix["counts"])
                    out.append({"model": model, "site": site, "layer": layer, "control": control, "probe": probe, "target": t, "set": name,
                                "n_words": int(((den > 0) & on).sum()), "n_letters": int((den * on).sum()), "acc": acc, "interval": iv,
                                "majority": float((maj_num * on).sum() / (den * on).sum()), "val_acc": val_acc,
                                "shuffled": [float((n * on).sum() / (d * on).sum()) for n, d in shuffled],
                                "by_source": {s: float((num * on * (src == s)).sum() / (den * on * (src == s)).sum())
                                              for s in sorted(set(src)) if (den * on * (src == s)).sum()}})
                continue
            g, y = got[probe, t], lab[t][test]
            for name, on in sets.items():
                den = on & (y != NONE)
                if den.sum() == 0:
                    continue
                right = (g["test"] == y) & den
                acc, iv = _score(right, den, ix["counts"])
                sample = lambda ok: next(({"word": words[test[i]], "true": class_name(t, y[i]), "pred": class_name(t, g["test"][i])}
                                          for i in np.flatnonzero(den) if right[i] == ok), None)
                out.append({"model": model, "site": site, "layer": layer, "control": control, "probe": probe, "target": t, "set": name,
                            "n_words": int(den.sum()), "acc": acc, "interval": iv,
                            "majority": float(np.bincount(y[den], minlength=27).max() / den.sum()), "val_acc": g.get("val_acc"),
                            "ridge": g.get("lam"), "shuffled": [float(((s == y) & den).sum() / den.sum()) for s in g["shuffled"]],
                            "by_source": {s: float((right & (src == s)).sum() / (den & (src == s)).sum()) for s in sorted(set(src))
                                          if (den & (src == s)).sum()},
                            "right": sample(True), "wrong": sample(False)})
    return out


def positive_control(results: list, fit_long: dict) -> dict:
    """OWN must read at least CONTROL_MIN, ridge and MLP, on the deciding words, at every position with at least CONTROL_FIT fit words
    long enough to have it, and in the middle; positions with fewer are reported, not held to it."""
    rows = [{k: r[k] for k in ("model", "probe", "target", "acc", "n_words")} | {"held": r["target"] == "middle" or fit_long[r["target"]] >= CONTROL_FIT}
            for r in results if r["site"] == OWN and r["set"] == "deciding"]
    failed = [r for r in rows if r["held"] and r["acc"] < CONTROL_MIN]
    return {"min": CONTROL_MIN, "fit_words_needed": CONTROL_FIT, "passed": not failed and bool(rows), "failed": failed, "rows": rows}


def best(results: list) -> list:
    """Per model, site, control, probe, target and set, the record at the layer whose ridge record has the best validation accuracy
    for that target (one layer for both probes)."""
    ridge = {}
    for r in results:
        if r["probe"] == "ridge":
            k = (r["model"], r["site"], r["control"], r["target"], r["set"])
            if k not in ridge or r["val_acc"] > ridge[k]["val_acc"]:
                ridge[k] = r
    pick = {(r["model"], r["site"], r["control"], r["target"], r["set"], r["layer"]) for r in ridge.values()}
    return [r for r in results if (r["model"], r["site"], r["control"], r["target"], r["set"], r["layer"]) in pick]


FAMILIES = [("O", "last"), ("O", "mean"), ("S", "enc_last"), ("S", "last"), ("S", "mean"), ("F", "enc_last"), ("F", "last"), ("F", "mean")]


def tables(results: list, picked: list, counts: dict, n_layers: int) -> str:
    """The headline: the middle letters of the deciding words at every state of the chain (the encoder at the last byte, body layer 0,
    each later layer) for S's and F's last row (closing words) and mean, and O's last token and mean, with the random-embedding control
    and the most frequent class. Then every position at each site's best layer (chosen on validation), the open words, the short
    words, and the positive control. A cell is test accuracy, or accuracy@layer."""
    at = {(r["model"], r["site"], r["layer"], r["control"], r["probe"], r["target"], r["set"]): r for r in results}
    bt = {(r["model"], r["site"], r["control"], r["probe"], r["target"], r["set"]): r for r in picked}
    f3 = lambda r: "-" if r is None else f"{r['acc']:.3f}"
    head = ["enc"] + [str(i) for i in range(n_layers)] + ["random", "majority"]
    lines = ["Headline: middle letters (positions 3 to n-2), words of 6 letters or more; test accuracy at each state: enc = the encoder at "
             "the word's last byte, 0 = the body's input row (O: token embedding), 1 to 16 = after each layer",
             "closing words (last byte ends a patch) among the deciding test words: " + ", ".join(f"{m} {c}" for m, c in counts.items()),
             f"{'':20s}" + "".join(f"{h:>7s}" for h in head)]
    for p in ("ridge", "mlp"):
        for m, s in [("S", "last"), ("F", "last"), ("S", "mean"), ("F", "mean"), ("O", "last"), ("O", "mean")]:
            enc = at.get((m, "enc_last", None, None, p, "middle", "deciding")) if s == "last" and m != "O" else None
            cells = [enc] + [at.get((m, s, L, None, p, "middle", "deciding")) for L in range(n_layers)]
            rnd = at.get((m, s, None, "random", p, "middle", "deciding"))
            maj = next((c for c in cells if c is not None), None)
            lines.append(f"{m} {s:5s} {p:5s}{'':7s}" + "".join(f"{f3(c):>7s}" for c in cells + [rnd])
                         + f"{maj['majority'] if maj else float('nan'):>7.3f}")

    def cell(m, s, c, p, t, st):
        if t == "has":
            got = [bt.get((m, s, c, p, f"has_{x}", st)) for x in PRESENCE]
            return "-" if None in got else f"{np.mean([g['acc'] for g in got]):.3f}"
        r = bt.get((m, s, c, p, t, st))
        return "-" if r is None else f"{r['acc']:.3f}@{r['layer'] if r['layer'] is not None else '-'}"

    def block(title, cols, st, fams):
        out = [title, f"{'':24s}" + "".join(f"{c:>10s}" for c in cols)]
        for m, s in fams:
            for c in (None, "random"):
                for p in ("ridge", "mlp"):
                    if any((m, s, c, p, t, st) in bt for t in cols):
                        out.append(f"{m} {s:8s} {c or '':6s} {p:5s} " + "".join(f"{cell(m, s, c, p, t, st):>10s}" for t in cols))
        maj = [bt.get((fams[0][0], fams[0][1], None, "ridge", t, st)) for t in cols]
        out.append(f"{fams[0][0] + ' ' + fams[0][1] + ' majority':24s}" + "".join(f"{v['majority']:>10.3f}" if v else f"{'-':>10s}" for v in maj))
        return "\n".join(out)

    edges = ["pos+1", "pos+2", "middle", "pos-2", "pos-1", "has"]
    short = [f"pos+{k}" for k in range(1, 6)] + [f"pos-{k}" for k in range(1, 6)]
    own = [r for r in picked if r["site"] == OWN and r["set"] == "deciding"]
    return "\n\n".join(["\n".join(lines)] + [
        block("Every position at each site's best layer, words of 6 letters or more (S, F last and enc_last: closing words)", POS + ["middle", "has"],
              "deciding", FAMILIES),
        block("Open words: words of 6 letters or more whose last byte does not close a patch (S, F last and enc_last)", edges, "open",
              [x for x in FAMILIES if x[0] != "O" and x[1] != "mean"]),
        block("Words of 4 and 5 letters", short + ["has"], "short", FAMILIES),
        "Positive control (the encoder state at letter k's own byte; holds that byte's embedding), deciding words:\n"
        + "\n".join(f"{m} {p:5s} " + " ".join(f"{t}:{r['acc']:.3f}" for t, r in sorted(((r["target"], r) for r in own if r["model"] == m and r["probe"] == p),
                                                                                     key=lambda x: (POS + ["middle"]).index(x[0])))
                    for m in "SF" for p in ("ridge", "mlp"))])


# ------------------------------------------------------------------------------------------------ the job
def word_files(a, work: pathlib.Path) -> pathlib.Path:
    """The folder with vocab.txt and train_words.txt, each checked against the item-set folder's manifest.json."""
    folder = pathlib.Path(a.bank) if a.bank else work / "words"
    if a.bank_s3:
        folder.mkdir(parents=True, exist_ok=True)
        for f in WORD_FILES + ("manifest.json",):
            subprocess.run(["aws", "s3", "cp", a.bank_s3.rstrip("/") + "/" + f, str(folder / f), "--region", "us-east-1", "--only-show-errors"],
                           check=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    for f in WORD_FILES:
        got = hashlib.sha256((folder / f).read_bytes()).hexdigest()
        assert got == manifest[f], f"{f}: sha256 {got[:12]}, manifest {manifest[f][:12]}"
    return folder


def run(a) -> dict:
    import torch
    from infra.pg.bytegraft_kernel import load_core
    from infra.pg.bytegraft_score import prompt_ids
    core = load_core(a.core)
    device = "cuda" if a.core == "real" else "cpu"
    out, work = pathlib.Path(a.out), pathlib.Path(a.work)
    (out / "states").mkdir(parents=True, exist_ok=True)
    folder = word_files(a, work)
    m = {"job": "bytegraft_probe", "status": "running", "carrier": [PREFIX, SUFFIX], "mlp": MLP, "presence": PRESENCE, "steps": {}, "results": []}

    def save(step=None, value=None, t0=None):
        if step:
            m["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
            print(f"[{step}] {json.dumps(value)[:300]}", flush=True)
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    t0 = time.time()
    picked = pick_words((folder / "vocab.txt").read_text().split(), (folder / "train_words.txt").read_text().split(), a.n_words, a.seed)
    words, sources = [w for w, _ in picked], [s for _, s in picked]
    o_tok = core.models.tokenizer_for(KEYS["O"], None)
    pos = o_positions(o_tok, words)
    m["words"] = {"files": {f: str(folder / f) for f in WORD_FILES}, "n": len(words), "by_source": {s: sources.count(s) for s in sorted(set(sources))},
                  "seed": a.seed}
    save("words", {"n": len(words), "o_tokens_per_word": np.bincount([len(p["pos"]) for p in pos]).tolist()}, t0)

    states, items = {}, [{"word": w, "source": s, "stem": stem(w), "O_tokens": p["tokens"]} for w, s, p in zip(words, sources, pos)]
    for name in ("O", "S", "F"):
        t0 = time.time()
        model = core.models.load(KEYS[name], device=device)
        dtype = str(next(model.parameters()).dtype)
        assert dtype == "torch.float32", f"{name} loaded as {dtype}"
        load_s = time.time() - t0
        if name == "O":
            sites, seconds, check = read_o(model, words, pos)
            extra = {}
        else:
            md5 = modeling_md5(model)
            assert a.core != "real" or md5 == MODELING_MD5, f"{name} loaded modeling_bolmo.py with md5 {md5}, not {MODELING_MD5}"
            sites, rows, seconds, check = read_bolmo(model, core.models.tokenizer_for(KEYS[name], model), words, prompt_ids)
            for item, r in zip(items, rows):
                item.update({f"{name}_patches": r["patches"], f"{name}_last_byte_is_boundary": r["last_byte_is_boundary"],
                             f"{name}_no_patch": r["no_patch"], "enc_keys": [list(k) for k in r["enc_keys"]]})
            extra = {"modeling_md5": md5, "rows_per_word": np.bincount([len(r["rows"] or []) for r in rows]).tolist(),
                     "last_byte_is_boundary": sum(r["last_byte_is_boundary"] for r in rows), "no_patch": sum(r["no_patch"] for r in rows)}
        for site, arr in sites.items():
            np.save(out / "states" / f"{name}_{site}.npy", arr)
        states[name] = sites
        save(f"read_{name}", {"forwards": len(words), "load_s": round(load_s, 1), "s_per_forward": round(seconds / len(words), 4),
                              "dtype": dtype, "hidden_states_check": check, "shapes": {s: list(v.shape) for s, v in sites.items()}, **extra}, t0)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    keep = np.array([not (x["S_no_patch"] or x["F_no_patch"]) for x in items])
    m["excluded"] = {"rule": "the word's last byte, the space after it and the quote close no patch in S or F, so no body row holds it",
                     "n": int((~keep).sum()), "words": [x["word"] for x, k in zip(items, keep) if not k]}
    kidx = np.flatnonzero(keep)
    words_k, lengths = [words[i] for i in kidx], np.array([len(words[i]) for i in kidx])
    fit_mask, lab = split_words(words_k, FIT_FRAC, a.seed), labels(words_k)
    for i, f in zip(kidx, fit_mask):
        items[i]["split"] = "fit" if f else "test"
    with open(out / "items.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)
    stems = [stem(w) for w in words_k]
    fit_words, fit_stems = {w for w, f in zip(words_k, fit_mask) if f}, {s for s, f in zip(stems, fit_mask) if f}
    groups_n = np.bincount(np.unique(stems, return_inverse=True)[1])
    m["split"] = {"by": "stem", "fit": int(fit_mask.sum()), "test": int((~fit_mask).sum()), "frac": FIT_FRAC, "stems": len(set(stems)),
                  "stems_with_2_or_more_words": int((groups_n > 1).sum()), "words_in_them": int(groups_n[groups_n > 1].sum()),
                  "stems_on_both_sides": len(fit_stems & {s for s, f in zip(stems, fit_mask) if not f}),
                  "test_words_with_a_fit_word_starting_with_their_stem": sum(any(x.startswith(s) for x in fit_words)
                                                                             for w, s, f in zip(words_k, stems, fit_mask) if not f),
                  "deciding_test_words": int((lengths[~fit_mask] >= DECIDING).sum())}
    assert m["split"]["stems_on_both_sides"] == 0, f"{m['split']['stems_on_both_sides']} stems have words on both sides of the split"
    closing = {n: np.array([items[i][f"{n}_last_byte_is_boundary"] for i in kidx]) for n in ("S", "F")}
    deciding_test = lengths[~fit_mask] >= DECIDING
    m["closing"] = {n: {"all_words": int(c.sum()), "of": len(c), "deciding_test_words": int((c[~fit_mask] & deciding_test).sum()),
                        "of_deciding_test_words": int(deciding_test.sum())} for n, c in closing.items()}
    save("split", {"split": m["split"], "excluded": m["excluded"]["n"], "closing": m["closing"]}, time.time())

    ix, preds, rng = indices(fit_mask, a.seed), {}, iter(range(a.seed + 10, a.seed + 1000))
    sources_k = np.array([sources[i] for i in kidx])
    pos_only = {t: lab[t] for t in POS}
    width = states["O"]["last"].shape[-1]
    fit_long = {t: int((lengths[ix["fit"]] >= int(t[4:])).sum()) for t in POS}
    for name, sites in states.items():
        t0 = time.time()
        sites = {s: v[kidx] for s, v in sites.items()}
        groups = [((name, s, layer, None), sites[s][:, layer], lab) for s in ("last", "mean") for layer in range(sites[s].shape[1])]
        if name == "O":
            keys = {"body": [[pos[i]["ids"][j] for j in pos[i]["pos"]] for i in kidx]}
        else:
            enc, w = sites["enc_bytes"], np.arange(len(words_k))
            own = {**{f"pos+{k}": enc[:, k - 1] for k in range(1, LENGTHS[1] + 1)},
                   **{f"pos-{k}": np.where((lengths >= k)[:, None], enc[w, np.maximum(lengths - k, 0)], 0.0) for k in range(1, LENGTHS[1] + 1)}}
            groups += [((name, "enc_last", None, None), enc[w, lengths - 1], lab),
                       ((name, "enc_mean", None, None), enc.sum(1) / lengths[:, None], lab),
                       ((name, OWN, None, None), own, pos_only)]
            keys = {"body": [items[i][f"{name}_patches"] for i in kidx], "enc": [[tuple(k) for k in items[i]["enc_keys"]] for i in kidx]}
        for base, ks in keys.items():
            r = random_rows(ks, width, next(rng))
            site_of = {"last": "last", "mean": "mean"} if base == "body" else {"last": "enc_last", "mean": "enc_mean"}
            groups += [((name, site, None, "random"), r[k], lab) for k, site in site_of.items()]
        for key, X, ys in groups:
            got = probe_group(X, ys, ix, device, key[3] == "random")
            m["results"] += records(key, got, lab, ix, words_k, lengths, sources_k, closing)
            for (probe, t), g in got.items():
                preds["|".join(map(str, key + (probe, t)))] = g["test"].astype(np.int8)
        save(f"probe_{name}", {"groups": len(groups), "records": sum(r["model"] == name for r in m["results"])}, t0)
    np.savez_compressed(out / "predictions.npz", test_words=np.array([words_k[i] for i in ix["test"]]), **preds)
    m["best"] = best(m["results"])
    m["positive_control"] = positive_control(m["results"], fit_long)
    if not m["positive_control"]["passed"]:
        m["status"] = "positive_control_failed"
        save()
        raise SystemExit(f"the positive control read below {CONTROL_MIN}: {m['positive_control']['failed'][:5]}; no table written")
    text = tables(m["results"], m["best"], {n: f"{c['deciding_test_words']} of {c['of_deciding_test_words']}" for n, c in m["closing"].items()},
                  states["S"]["last"].shape[1])
    (out / "table.txt").write_text(text + "\n")
    m["status"] = "finished"
    save()
    print(text, flush=True)
    print("BYTEGRAFT_PROBE_OK", flush=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/probe")
    ap.add_argument("--bank-s3", default=None, help="the item-set folder on S3; vocab.txt, train_words.txt and manifest.json are read")
    ap.add_argument("--bank", default=None, help="a local folder with those three files in place of --bank-s3 (the offline run)")
    ap.add_argument("--core", default="real", help='"real", or "module:attr" naming a fake core (the offline run)')
    ap.add_argument("--n-words", type=int, default=N_WORDS)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    from infra.aws_pg.jobs.bytegraft_args import write_args
    write_args(a)
    assert (a.bank is None) != (a.bank_s3 is None), "one of --bank and --bank-s3"
    if a.core == "real":
        from infra.pg.diff_harvest import hf_online_setup
        hf_online_setup()
    run(a)


if __name__ == "__main__":
    if "--core" not in sys.argv or sys.argv[sys.argv.index("--core") + 1] == "real":
        from infra.pg import bytegraft_venv
        bytegraft_venv.ensure()
    main()
