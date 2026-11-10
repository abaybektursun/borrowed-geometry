"""BYTEGRAFT letter probe (SPEC.md adoption L6, GRAFT.md G1; run `letters_1`; exploratory, no claim). Which letter sits at each position
of a word, read from O's rows, S's and F's body rows, and S's and F's byte encoder per-byte states, on held-out words.

The step's three lines (MISSION.md). Conventional version: a probing study over many targets, layers and seeds. Doing it: no; one
seeded probe set. Intention: learn whether the letters at middle positions, which token rows are known to hold poorly (research pass 5
§A: Hiraoka and Okazaki 2402.09808, Kaushal and Mahowald 2206.02608), are held by the byte encoder's per-byte states and lost in the
body's rows; the surprise is middle letters reading as well from the body as from the encoder, which would say the body already has
what character edits need and the graft's target is wrong.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_probe --type g6e.4xlarge \\
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
        --s3-prefix results/bytegraft/probe/letters_1 \\
        --args " --out /work/out --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/"

Words: every word of the item-set folder's vocab.txt (the 1,000 published CUTE words) with 4 to 10 letters a to z (868, "published"),
then words of train_words.txt (149,998: the words of the CUTE-style training shard, which F's Stage 2 trained on) with 4 to 10 letters,
not in vocab.txt, drawn with SEED up to --n-words ("train_words"). Both files are checked against the folder's manifest.json. Each word
sits in one carrier, PREFIX + word + SUFFIX, in the tasks' quoting (`" word "`); O, S and F read the same text. Split by stem (`stem`:
strip one of the suffixes ing, es, ed, er, ly, s when 3 letters stay, then a final e, then one letter of a final doubled consonant), so
no stem has words on both sides; stems drawn with SEED until FIT_FRAC of the words fit.

States, one plain forward per word and model, fp32, batch 1:
  O     the input of body layer 0 (the token embeddings, checked equal to the embedding row) and the output of each layer, at the
        word's last token ("last") and as the mean over its tokens ("mean"). The word's tokens are those whose character offsets meet
        its span, which is known by construction; [BOS] + ids, as `token_decode` reads.
  S, F  the body's input rows and the output of each layer, at the row of the patch that holds the word's last byte ("last") and as the
        mean over the rows of the patches that hold any of its bytes ("mean"), on the predictor's own parse; and the local encoder's
        per-byte output before pooling (`modeling_bolmo.py:740-741`, returned at :772, pooled at :761-766) at each byte of the word:
        "enc_own" reads the letter at position k from the state at that letter's own byte, "enc_last" from the state at the word's last
        byte (what the pooled last patch receives), "enc_mean" from the mean over the word's bytes.
Targets: the letter at position k from the start ("pos+k") and from the end ("pos-k"), k 1 to 10, a 27-way class (26 letters and "none"
for a word shorter than k), scored only where the word has a letter there, as the argmax over the 26 letters; "middle", the letters at
positions 3 to n−2, scored by each position's pos+k probe; and "has_x", whether the word holds letter x, for PRESENCE. Words of
DECIDING letters or more are the deciding set; shorter words are scored apart ("short"). Every probe fits on all fit words.
Probes per state array: ridge regression onto one-hot classes (features standardized on the fit words; the ridge from LAMBDAS chosen per
target by squared error on a fixed 20% of the fit words, then refitted on all), and an MLP (one hidden layer, MLP sizes, steps and seed fixed, every
target a head on the shared hidden layer, cross-entropy). Controls: the most frequent class on the scored test words; shuffled labels
(the fit words' labels permuted, SHUFFLES permutations for ridge, one for the MLP); a random-embedding control, the same two probes on a
fixed random vector per token (O), per patch text (S, F body sites) or per byte (S, F encoder sites, last and mean; at "enc_own" a
random vector per byte gives the letter by construction, so it is not run). Interval: 2.5 and 97.5 percentiles over DRAWS resamples
of the test words, SEED, the same resamples for every record. The best layer of a site is chosen per target on the ridge probe's
validation accuracy, never on test words, and both probes are reported at it.

Output in --out: metrics.json (status, words, split, seconds per forward, records, best), items.jsonl (word, source, stem, split, O's
tokens, S's and F's patches over the word), states/<model>_<site>.npy (float32 [words, layers or bytes, width], items.jsonl's order;
enc_bytes padded with zeros past the word), predictions.npz, table.txt (the headline, then every position for the deciding and the
short words).
"""
from __future__ import annotations

import argparse
import hashlib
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
SUFFIXES = ("ing", "es", "ed", "er", "ly", "s")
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
    """One of SUFFIXES stripped when 3 letters stay, then a final e, then one letter of a final doubled consonant: making, makes, maker
    and make give mak; running and run give run. Crude on purpose; it can only put more words on one side."""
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
    stems = [stem(w) for w in words]
    by: dict = {}
    for i, s in enumerate(stems):
        by.setdefault(s, []).append(i)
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


def word_rows(mask: np.ndarray, first: int, last: int) -> list:
    """The body rows of the patches that hold bytes first to last. `mask` is True at the last byte of each patch and at position 0
    (BOS) (`modeling_bolmo.py:1034`; `_pool` keeps those positions in order, :680-692), so byte t >= 1 is in patch sum(mask[:t]). A
    byte after the last True is in no patch: in a prefill the last position is never a boundary (:400), so the carrier ends after the
    word, and such a byte raises."""
    n = int(mask.sum())
    rows = list(range(int(mask[:first].sum()), int(mask[:last].sum()) + 1))
    if not first >= 1 or rows[-1] >= n:
        raise ValueError(f"bytes {first} to {last} against a parse of {n} patches ending at {np.flatnonzero(mask).tolist()}")
    return rows


def _layer_hooks(layers, got: dict) -> list:
    """Hooks that put the input of layer 0 at got[0] and the output of layer i at got[i + 1], each [1, rows, width]."""
    first = layers[0].register_forward_pre_hook(lambda m, a, kw: got.__setitem__(0, a[0] if a else kw["hidden_states"]), with_kwargs=True)
    return [first] + [layer.register_forward_hook(lambda m, a, out, i=i: got.__setitem__(i + 1, out[0] if isinstance(out, tuple) else out))
                      for i, layer in enumerate(layers)]


def _store(sites: dict, k: int, n: int, states: dict) -> None:
    for name, v in states.items():
        v = v.reshape(-1, v.shape[-1]).numpy()
        if name not in sites:
            sites[name] = np.zeros((n, *v.shape), dtype=np.float32)
        sites[name][k] = v


def read_bolmo(model, tok, words: list, prompt_ids) -> tuple:
    """({site: float32 [words, layers or bytes, width]}, one row per word, seconds in forwards). One plain forward per word on the
    predictor's parse, read from the local encoder's own output (h_byte before pooling, and the mask the body ran on)."""
    import torch
    inner, got = model.model, {}
    hooks = [inner.local_encoder.register_forward_hook(lambda m, a, out: got.__setitem__("enc", out))] + _layer_hooks(inner.layers, got)
    sites, rows_out, seconds, p0 = {}, [], 0.0, 1 + len(PREFIX.encode())
    for k, w in enumerate(words):
        ids, last = prompt_ids(tok, text_of(w)), p0 + len(w) - 1
        assert ids[p0:last + 1] == [b + 4 for b in w.encode()], w
        got.clear()
        t0 = time.time()
        with torch.no_grad():
            model(torch.tensor([ids], device=model.device), use_cache=False)
        seconds += time.time() - t0
        h_byte, _, _, mask = got["enc"]
        mask = mask[0].cpu().numpy().astype(bool)
        rows = word_rows(mask, p0, last)
        body = torch.stack([got[i][0] for i in range(len(inner.layers) + 1)]).float().cpu()
        assert body.shape[1] == int(mask.sum()) and h_byte.shape[1] == len(ids), (w, body.shape, int(mask.sum()), h_byte.shape)
        enc = torch.zeros(LENGTHS[1], h_byte.shape[-1])
        enc[:len(w)] = h_byte[0, p0:last + 1].float().cpu()
        _store(sites, k, len(words), {"last": body[:, rows[-1]], "mean": body[:, rows].mean(1), "enc_bytes": enc})
        ends = np.flatnonzero(mask)
        rows_out.append({"rows": rows, "last_byte_is_boundary": bool(mask[last]),
                         "patches": [bytes(x - 4 for x in ids[ends[r - 1] + 1:ends[r] + 1]).decode() for r in rows]})
    for h in hooks:
        h.remove()
    return sites, rows_out, seconds


def read_o(model, words: list, pos: list) -> tuple:
    """({site: float32 [words, layers, width]}, seconds in forwards). Layer 0 at the last token is checked equal to the token's
    embedding row, so it is the token embedding of the word's last token alone."""
    import torch
    got, sites, seconds = {}, {}, 0.0
    hooks = _layer_hooks(model.model.layers, got)
    emb = model.model.embed_tokens.weight
    for k, (w, p) in enumerate(zip(words, pos)):
        got.clear()
        t0 = time.time()
        with torch.no_grad():
            model(torch.tensor([p["ids"]], device=model.device), use_cache=False)
        seconds += time.time() - t0
        body = torch.stack([got[i][0] for i in range(len(model.model.layers) + 1)]).float()
        assert torch.equal(body[0, p["pos"][-1]], emb[p["ids"][p["pos"][-1]]].float()), f"{w}: layer 0 is not the token embedding"
        body = body.cpu()
        _store(sites, k, len(words), {"last": body[:, p["pos"][-1]], "mean": body[:, p["pos"]].mean(1)})
    for h in hooks:
        h.remove()
    return sites, seconds


def random_rows(keys: list, width: int, seed: int) -> dict:
    """The random-embedding control: one fixed Gaussian vector per distinct key (token id, patch text or byte), drawn in order of first
    appearance; {"last": the vector of each word's last key, "mean": the mean over its keys}, each [words, width]."""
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
    """Both probes on one state array (or, for "enc_own", one array per target): {("ridge" | "mlp", target): predictions}. A control
    group (the random-embedding control) runs no shuffles."""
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
    """Accuracy num/den summed over test words, and its interval over the resampled test words."""
    lo, hi = np.percentile((counts @ num.astype(np.float32)) / (counts @ den.astype(np.float32)), [2.5, 97.5])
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


def records(key: tuple, got: dict, lab: dict, ix: dict, words: list, lengths: np.ndarray) -> list:
    """One record per probe, target (and "middle") and scored set ("deciding": words of DECIDING letters or more, "short": the rest)."""
    model, site, layer, control = key
    test, out = ix["test"], []
    sets = {"deciding": lengths[test] >= DECIDING, "short": lengths[test] < DECIDING}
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
                                "shuffled": [float((n * on).sum() / (d * on).sum()) for n, d in shuffled]})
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
                            "right": sample(True), "wrong": sample(False)})
    return out


FAMILIES = [("O", "last"), ("O", "mean"), ("S", "last"), ("S", "mean"), ("F", "last"), ("F", "mean"), ("S", "enc_own"), ("S", "enc_last"),
            ("S", "enc_mean"), ("F", "enc_own"), ("F", "enc_last"), ("F", "enc_mean")]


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


def tables(rows: list) -> str:
    """The headline (deciding words: first, second, middle, second-last and last letter, and presence averaged over PRESENCE), then
    every position for the deciding and for the short words. A cell is accuracy@layer; each family has its random-embedding row, and
    the last rows give the most frequent class and the ridge shuffled mean for O's last row."""
    at = {(r["model"], r["site"], r["control"], r["probe"], r["target"], r["set"]): r for r in rows}

    def cell(m, s, c, p, t, st):
        if t == "has":
            got = [at.get((m, s, c, p, f"has_{x}", st)) for x in PRESENCE]
            return "     -   " if None in got else f"{np.mean([g['acc'] for g in got]):.3f}    "
        r = at.get((m, s, c, p, t, st))
        return "     -   " if r is None else f"{r['acc']:.3f}@{r['layer'] if r['layer'] is not None else '-':<3}"

    def block(title, cols, st):
        lines = [title, f"{'':24s}" + "".join(f"{c:>10s}" for c in cols)]
        for m, s in FAMILIES:
            for c in (None, "random"):
                for p in ("ridge", "mlp"):
                    if any((m, s, c, p, t, st) in at for t in cols):
                        lines.append(f"{m} {s:8s} {c or '':6s} {p:5s} " + "".join(f"{cell(m, s, c, p, t, st):>10s}" for t in cols))
        for label, f in (("majority", lambda r: r["majority"]), ("shuffled", lambda r: np.mean(r["shuffled"]))):
            vals = [at.get(("O", "last", None, "ridge", t, st)) for t in cols]
            lines.append(f"{'O last ' + label:24s}" + "".join(f"{f(v):>10.3f}" if v and (label == 'majority' or v['shuffled']) else f"{'-':>10s}"
                                                          for v in vals))
        return "\n".join(lines)

    return "\n\n".join([
        block("Headline: words of 6 letters or more, accuracy@layer (layer chosen on the ridge probe's validation accuracy)",
              ["pos+1", "pos+2", "middle", "pos-2", "pos-1", "has"], "deciding"),
        block("Every position, words of 6 letters or more", POS, "deciding"),
        block("Every position, words of 4 and 5 letters", [f"pos+{k}" for k in range(1, 6)] + [f"pos-{k}" for k in range(1, 6)], "short")])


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
    lengths = np.array([len(w) for w in words])
    fit_mask = split_words(words, FIT_FRAC, a.seed)
    stems = [stem(w) for w in words]
    lab = labels(words)
    o_tok = core.models.tokenizer_for(KEYS["O"], None)
    pos = o_positions(o_tok, words)
    m["words"] = {"files": {f: str(folder / f) for f in WORD_FILES}, "n": len(words), "by_source": {s: sources.count(s) for s in sorted(set(sources))},
                  "lengths": {str(n): int((lengths == n).sum()) for n in range(LENGTHS[0], LENGTHS[1] + 1)}, "seed": a.seed}
    fit_stems, test_stems = {s for s, f in zip(stems, fit_mask) if f}, {s for s, f in zip(stems, fit_mask) if not f}
    m["split"] = {"by": "stem", "fit": int(fit_mask.sum()), "test": int((~fit_mask).sum()), "frac": FIT_FRAC, "stems": len(set(stems)),
                  "stems_on_both_sides": len(fit_stems & test_stems), "deciding_test_words": int((lengths[~fit_mask] >= DECIDING).sum())}
    assert m["split"]["stems_on_both_sides"] == 0, f"{m['split']['stems_on_both_sides']} stems have words on both sides of the split"
    save("words", {"n": len(words), "o_tokens_per_word": np.bincount([len(p["pos"]) for p in pos]).tolist()}, t0)

    states, items = {}, [{"word": w, "source": s, "stem": st, "split": "fit" if f else "test", "O_tokens": p["tokens"]}
                         for w, s, st, f, p in zip(words, sources, stems, fit_mask, pos)]
    for name in ("O", "S", "F"):
        t0 = time.time()
        model = core.models.load(KEYS[name], device=device)
        dtype = str(next(model.parameters()).dtype)
        assert dtype == "torch.float32", f"{name} loaded as {dtype}"
        load_s = time.time() - t0
        if name == "O":
            sites, seconds = read_o(model, words, pos)
            extra = {}
        else:
            sites, rows, seconds = read_bolmo(model, core.models.tokenizer_for(KEYS[name], model), words, prompt_ids)
            for item, r in zip(items, rows):
                item[f"{name}_patches"], item[f"{name}_last_byte_is_boundary"] = r["patches"], r["last_byte_is_boundary"]
            extra = {"rows_per_word": np.bincount([len(r["rows"]) for r in rows]).tolist(),
                     "last_byte_is_boundary": sum(r["last_byte_is_boundary"] for r in rows)}
        for site, arr in sites.items():
            np.save(out / "states" / f"{name}_{site}.npy", arr)
        states[name] = sites
        save(f"read_{name}", {"forwards": len(words), "load_s": round(load_s, 1), "s_per_forward": round(seconds / len(words), 4),
                              "dtype": dtype, "shapes": {s: list(v.shape) for s, v in sites.items()}, **extra}, t0)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    with open(out / "items.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in items)

    ix, preds, rng = indices(fit_mask, a.seed), {}, iter(range(a.seed + 10, a.seed + 1000))
    pos_only = {t: lab[t] for t in POS}
    width = states["O"]["last"].shape[-1]
    for name, sites in states.items():
        t0 = time.time()
        groups = [((name, s, layer, None), sites[s][:, layer], lab) for s in ("last", "mean") for layer in range(sites[s].shape[1])]
        if name == "O":
            keys = {"last": [[p["ids"][j] for j in p["pos"]] for p in pos]}
        else:
            enc, w = sites["enc_bytes"], np.arange(len(words))
            own = {**{f"pos+{k}": enc[:, k - 1] for k in range(1, LENGTHS[1] + 1)},
                   **{f"pos-{k}": np.where((lengths >= k)[:, None], enc[w, np.maximum(lengths - k, 0)], 0.0) for k in range(1, LENGTHS[1] + 1)}}
            groups += [((name, "enc_last", None, None), enc[w, lengths - 1], lab),
                       ((name, "enc_mean", None, None), enc.sum(1) / lengths[:, None], lab),
                       ((name, "enc_own", None, None), own, pos_only)]
            keys = {"last": [x[f"{name}_patches"] for x in items], "enc_last": [list(wd) for wd in words]}
        for base, ks in keys.items():
            r = random_rows(ks, width, next(rng))
            sites_r = {"last": "last", "mean": "mean"} if base == "last" else {"last": "enc_last", "mean": "enc_mean"}
            groups += [((name, site, None, "random"), r[k], lab) for k, site in sites_r.items()]
        for key, X, ys in groups:
            got = probe_group(X, ys, ix, device, key[3] == "random")
            m["results"] += records(key, got, lab, ix, words, lengths)
            for (probe, t), g in got.items():
                preds["|".join(map(str, key + (probe, t)))] = g["test"].astype(np.int8)
        save(f"probe_{name}", {"groups": len(groups), "records": sum(r["model"] == name for r in m["results"])}, t0)
    np.savez_compressed(out / "predictions.npz", test_words=np.array([words[i] for i in ix["test"]]), **preds)
    m["best"] = best(m["results"])
    text = tables(m["best"])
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
