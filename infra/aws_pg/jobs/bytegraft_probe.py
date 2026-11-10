"""BYTEGRAFT letter probe (SPEC.md adoption L6; run `letters_1`; exploratory, no claim). Do the states of O, S and F at a word carry
which letters the word holds? A linear probe per model, site and layer, scored on held-out words.

    BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_probe --type g6e.4xlarge \\
        --weights models--allenai--Bolmo-1B-Stage1,models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B,models--allenai--dolma2-tokenizer \\
        --s3-prefix results/bytegraft/probe/letters_1 \\
        --args " --out /work/out --bank-s3 s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/"

Words: every word of the item-set folder's vocab.txt (the 1,000 published CUTE words) with 4 to 10 letters a to z (868, "published"), then
words of train_words.txt (149,998: the words of the CUTE-style training shard, which F's Stage 2 trained on) with 4 to 10 letters, not in
vocab.txt, drawn with SEED up to --n-words ("train_words"). Both files are checked against the folder's manifest.json. Each word sits
in one carrier, PREFIX + word + SUFFIX, in the tasks' quoting (`" word "`); O, S and F read the same text. Split by word, FIT_FRAC to
fit and the rest to test, SEED.

States, one plain forward per word and model, fp32, batch 1:
  O     the input of body layer 0 (the token embeddings, checked equal to the embedding row) and the output of each layer, at the
        word's last token ("last") and as the mean over its tokens ("mean"). The word's tokens are those whose character offsets meet
        its span, which is known by construction; [BOS] + ids, as `token_decode` reads.
  S, F  the body's input rows and the output of each layer, at the row of the patch that holds the word's last byte ("last") and as the
        mean over the rows of the patches that hold any of its bytes ("mean"), on the predictor's own parse; and the local encoder's
        per-byte output before pooling (`modeling_bolmo.py:740-741`, returned at :772, pooled at :761-766), at the bytes of letters 1 to
        4 and of the last letter ("enc_at_1" to "enc_at_4", "enc_at_last") and as the mean over the word's bytes ("enc_mean").
Probes, on the CPU: ridge regression onto one-hot classes, predicted class the argmax, for letters 1 to 4 and the last letter (26
classes each) and the length (7 classes). Features standardized on the fit words; the ridge chosen from LAMBDAS on a fixed 20% of the
fit words, then refitted on all of them. Controls per probe: the most frequent class on the test words, and the same probe with the
fit words' labels shuffled across words, the ridge chosen on the shuffled labels, mean and maximum over SHUFFLES seeded permutations
(one permutation is noisy: on the offline fake's O layer 0, last letter, 3 of 400 seeds read 0 of 180 test words and 255 read 6). Interval: 2.5 and 97.5 percentiles
of the test accuracy over DRAWS resamples of the test words, SEED; the same resamples for every record, so records can be paired.

Output in --out: metrics.json (status, words, split, seconds per forward, one record per model, site, layer and target, the best layer
per model and site chosen on the validation part of the fit words, never on the test words), items.jsonl (word, source, split, O's tokens, S's and F's patches over the word), states/<model>_<site>.npy
(float32 [words, layers, width], items.jsonl's order), predictions.npz (the test words' predicted class per record), table.txt.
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
SHUFFLES = 10                                         # label permutations behind the shuffled control; they share the probe's SVDs
TARGETS = {"letter_1": 26, "letter_2": 26, "letter_3": 26, "letter_4": 26, "letter_last": 26, "length": LENGTHS[1] - LENGTHS[0] + 1}
KEYS = {"O": "token_1b", "S": "stage1_1b", "F": "final_1b"}
ENC_SITES = ("enc_at_1", "enc_at_2", "enc_at_3", "enc_at_4", "enc_at_last", "enc_mean")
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


def split_words(words: list, frac: float = FIT_FRAC, seed: int = SEED) -> np.ndarray:
    """True for the words that fit the probes. The split is by word, so a repeated word is refused."""
    if len(set(words)) != len(words):
        raise ValueError(f"{len(words) - len(set(words))} repeated words; the split is by word")
    fit = np.zeros(len(words), dtype=bool)
    fit[np.random.default_rng(seed).permutation(len(words))[:round(frac * len(words))]] = True
    return fit


def labels(words: list) -> dict:
    at = {"letter_1": 0, "letter_2": 1, "letter_3": 2, "letter_4": 3, "letter_last": -1}
    out = {t: np.array([ord(w[k]) - 97 for w in words]) for t, k in at.items()}
    out["length"] = np.array([len(w) - LENGTHS[0] for w in words])
    return out


def class_name(target: str, c: int) -> str:
    return str(c + LENGTHS[0]) if target == "length" else chr(97 + c)


# ------------------------------------------------------------------------------------------------ positions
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
    """({site: float32 [words, layers, width]}, one row per word, seconds in forwards). One plain forward per word on the predictor's
    parse, read from the local encoder's own output (h_byte before pooling, and the mask the body ran on)."""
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
        hb = h_byte[0].float().cpu()
        _store(sites, k, len(words), {"last": body[:, rows[-1]], "mean": body[:, rows].mean(1),
                                      **{f"enc_at_{j + 1}": hb[p0 + j] for j in range(4)}, "enc_at_last": hb[last],
                                      "enc_mean": hb[p0:last + 1].mean(0)})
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


# ------------------------------------------------------------------------------------------------ probes
def ridge_predict(X: np.ndarray, Y: np.ndarray, fit: np.ndarray, held: np.ndarray, lams=LAMBDAS) -> list:
    """Predictions on the `held` rows for each λ of a ridge fit on the `fit` rows: features standardized on the fit rows, Y centred
    (an intercept with no penalty), one SVD for every λ and every column of Y."""
    A, B = X[fit], X[held]
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    A, B = (A - mu) / sd, (B - mu) / sd
    ybar = Y[fit].mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    UtY, BV = U.T @ (Y[fit] - ybar), B @ Vt.T
    return [BV @ ((s / (s * s + lam * len(A)))[:, None] * UtY) + ybar for lam in lams]


def probe(X: np.ndarray, lab: dict, ix: dict) -> dict:
    """{(kind, target): (λ, predicted class on the test words)} for one state array X [words, width], kind "true" or k, the fit words'
    labels permuted by ix["perms"][k]. The ridge is the one with the best accuracy on ix["val"] after fitting ix["inner"], ties to the
    larger ridge; the probe is then refitted on every fit word. Every kind shares the two SVDs."""
    ys, blocks, cols, c0 = {}, [], {}, 0
    for kind in ("true", *range(len(ix["perms"]))):
        for t, n_cls in TARGETS.items():
            y = lab[t].copy()
            if kind != "true":
                y[ix["fit"]] = y[ix["fit"]][ix["perms"][kind]]
            ys[kind, t] = y
            blocks.append(np.eye(n_cls)[y])
            cols[kind, t] = slice(c0, c0 + n_cls)
            c0 += n_cls
    Y = np.concatenate(blocks, 1)
    pv = ridge_predict(X, Y, ix["inner"], ix["val"])
    pt = ridge_predict(X, Y, ix["fit"], ix["test"])
    out = {}
    for key, sl in cols.items():
        acc = [float((p[:, sl].argmax(1) == ys[key][ix["val"]]).mean()) for p in pv]
        j = max(range(len(LAMBDAS)), key=lambda i: (acc[i], i))
        out[key] = (LAMBDAS[j], pt[j][:, sl].argmax(1), acc[j])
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


def interval(correct: np.ndarray, counts: np.ndarray) -> tuple:
    lo, hi = np.percentile(counts @ correct.astype(np.float32) / len(correct), [2.5, 97.5])
    return float(lo), float(hi)


def records(model: str, site: str, layer, X: np.ndarray, lab: dict, ix: dict, words: list, sources: list, preds: dict) -> list:
    got, out = probe(X.astype(np.float64), lab, ix), []
    test_words, test_src = [words[i] for i in ix["test"]], [sources[i] for i in ix["test"]]
    for t in TARGETS:
        y = lab[t][ix["test"]]
        lam, pred, val_acc = got["true", t]
        correct = pred == y
        shuffled = [float((got[k, t][1] == y).mean()) for k in range(len(ix["perms"]))]
        sample = lambda ok: next(({"word": w, "true": class_name(t, a), "pred": class_name(t, b)}
                                  for w, a, b, c in zip(test_words, y, pred, correct) if c == ok), None)
        counts = np.bincount(y, minlength=TARGETS[t])
        by_src = {s: [float(correct[[x == s for x in test_src]].mean()), int(sum(x == s for x in test_src))] for s in sorted(set(test_src))}
        out.append({"model": model, "site": site, "layer": layer, "target": t, "n_fit": len(ix["fit"]), "n_test": len(y),
                    "acc": float(correct.mean()), "interval": interval(correct, ix["counts"]),
                    "majority": float(counts.max() / len(y)), "majority_class": class_name(t, int(counts.argmax())),
                    "shuffled": float(np.mean(shuffled)), "shuffled_max": max(shuffled), "ridge": lam, "val_acc": val_acc,
                    "ridge_shuffled": [got[k, t][0] for k in range(len(ix["perms"]))], "acc_by_source": by_src,
                    "right": sample(True), "wrong": sample(False)})
        preds[f"{model}|{site}|{layer}|{t}"] = pred.astype(np.int8)
    return out


def best_table(results: list) -> tuple:
    """(rows, text): per target, per model and site, the layer with the best accuracy on the fit words' validation part (`val_acc`), so
    the test accuracy shown was not chosen on the test words; and O's token embedding (layer 0, last)."""
    rows, lines = [], []
    groups = sorted({(r["model"], r["site"]) for r in results}, key=lambda g: ("OSF".index(g[0]), g[1]))
    for t in TARGETS:
        for m, site in groups + [("O", "token_embedding")]:
            pick = [r for r in results if r["target"] == t and r["model"] == m and
                    (r["site"] == site or (site == "token_embedding" and r["site"] == "last" and r["layer"] == 0))]
            if not pick:
                continue
            r = max(pick, key=lambda x: x["val_acc"])
            rows.append({k: r[k] for k in ("target", "model", "site", "layer", "val_acc", "acc", "interval", "majority", "shuffled",
                                           "shuffled_max")} | {"group": site})
            lines.append(f"{t:12s} {m} {site:16s} layer {str(r['layer']):>4}  test acc {r['acc']:.3f} [{r['interval'][0]:.3f}, "
                         f"{r['interval'][1]:.3f}]  majority {r['majority']:.3f}  shuffled {r['shuffled']:.3f} (max {r['shuffled_max']:.3f})")
    return rows, "\n".join(lines)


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
    m = {"job": "bytegraft_probe", "status": "running", "carrier": [PREFIX, SUFFIX], "steps": {}, "results": []}

    def save(step=None, value=None, t0=None):
        if step:
            m["steps"][step] = {"seconds": round(time.time() - t0, 1), **value}
            print(f"[{step}] {json.dumps(value)[:300]}", flush=True)
        (out / "metrics.json").write_text(json.dumps(m, indent=1))

    t0 = time.time()
    picked = pick_words((folder / "vocab.txt").read_text().split(), (folder / "train_words.txt").read_text().split(), a.n_words, a.seed)
    words, sources = [w for w, _ in picked], [s for _, s in picked]
    fit_mask = split_words(words, FIT_FRAC, a.seed)
    lab = labels(words)
    o_tok = core.models.tokenizer_for(KEYS["O"], None)
    pos = o_positions(o_tok, words)
    m["words"] = {"files": {f: str(folder / f) for f in WORD_FILES}, "n": len(words), "by_source": {s: sources.count(s) for s in sorted(set(sources))},
                  "lengths": {str(n): sum(len(w) == n for w in words) for n in range(LENGTHS[0], LENGTHS[1] + 1)}, "seed": a.seed}
    m["split"] = {"fit": int(fit_mask.sum()), "test": int((~fit_mask).sum()), "frac": FIT_FRAC,
                  "fit_and_test_share_a_word": bool(set(np.array(words)[fit_mask]) & set(np.array(words)[~fit_mask]))}
    assert not m["split"]["fit_and_test_share_a_word"]
    save("words", {"n": len(words), "o_tokens_per_word": np.bincount([len(p["pos"]) for p in pos]).tolist()}, t0)

    states, items = {}, [{"word": w, "source": s, "split": "fit" if f else "test", "O_tokens": p["tokens"]}
                         for w, s, f, p in zip(words, sources, fit_mask, pos)]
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

    ix, preds = indices(fit_mask, a.seed), {}
    for name, sites in states.items():
        t0 = time.time()
        for site, arr in sites.items():
            for layer in range(arr.shape[1]):
                m["results"] += records(name, site, None if site in ENC_SITES else layer, arr[:, layer], lab, ix, words, sources, preds)
        save(f"probe_{name}", {"records": sum(r["model"] == name for r in m["results"])}, t0)
    np.savez_compressed(out / "predictions.npz", test_words=np.array([words[i] for i in ix["test"]]), **preds)
    m["best"], text = best_table(m["results"])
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
