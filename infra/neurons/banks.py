"""Banks: what the jobs write and the verdicts read. The harvest bank's topk and stats, the corpus and its windows, the contexts format, the falls
banks, the S3 pull command and the sha256 check.

Replaces (logic moved here, behaviour unchanged): neurons_harvest (context, pole_contexts, the topk/ and stats/ layout readers), neurons_corpus
(sha256_file, load_tok), mechanics (scale_from_q999, window_ids, natural_windows, repeat_flag), the falls readers of studies/reuse/scripts/verdict.py
(fall_stats, set_of, arm_key, read_arms) and studies/instruments/results/e1/read/recount_e1.py (side_falls), and the bank checks of the
mechanics verdict (load_bank's file list).

Layouts.
  harvest   <bank>/manifest.json; <bank>/topk/layer_<LL>.npz: tok [W, 2, 50] int64 (-1 empty), a, g, u [W, 2, 50] float32 (pole axis 0 is a > 0,
            axis 1 is a < 0); <bank>/stats/layer_<LL>.npz: max_abs, q99, q999, q9999 [W, 2], hist [W, 2, 400], ...
  corpus    <dir>/manifest.json; <dir>/tok/<tokenizer>/tokens.npy (sha256 in the manifest) and doc_offsets.npy.
  contexts  <run>/contexts/<pole>.jsonl, one line per context with at least CONTEXT_FIELDS.
  falls     reuse: falls/<case>.npz with arm [n], a_before [N], a_after [n, N], set_layer, set_neuron [n, m] (-1 padding);
            instruments E1: cases/<case>.npz with <side>_arms [n], <side>_a_before [N], <side>_a_after [n, N].
S3: one `aws s3 cp --recursive` per prefix, profile fuelos, region us-east-1, then every file listed in the bank index checked by sha256.
Fail loud: no try/except, no fallback; asserts carry their reason.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np

CONTEXT_FIELDS = ("pole", "rank", "tok", "doc", "pos", "before", "token", "after", "a")
CTX_BEFORE, CTX_AFTER = 64, 16
PROFILE, REGION = "fuelos", "us-east-1"


# ------------------------------------------------------------------------------------------ files
def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path) -> dict:
    return json.loads(pathlib.Path(path).read_text())


def read_jsonl(path) -> list:
    return [json.loads(x) for x in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def missing(root, names) -> list:
    """The names under root that do not exist: a verdict stops (exit 5) on any."""
    root = pathlib.Path(root)
    return [str(root / n) for n in names if not (root / n).exists()]


def s3_pull(src: str, dst) -> list:
    """argv for one recursive copy of an S3 prefix to a local folder (the caller runs it; a fresh prefix per attempt)."""
    assert src.startswith("s3://") and src.endswith("/"), f"an S3 prefix ends in /: {src}"
    return ["aws", "s3", "cp", "--recursive", src, str(dst), "--profile", PROFILE, "--region", REGION]


def verify(root, index: dict) -> dict:
    """index {relative path: sha256}: every file present with its sha256; asserts on the first difference."""
    root = pathlib.Path(root)
    for rel, want in sorted(index.items()):
        got = sha256(root / rel)
        assert got == want, f"{root / rel}: sha256 {got} is not the index's {want}"
    return {"n_files": len(index), "ok": True}


# ------------------------------------------------------------------------------------------ the harvest bank and the corpus
def harvest_layer(bank, layer: int, part: str) -> dict:
    """topk or stats of one layer, every array loaded."""
    assert part in ("topk", "stats"), part
    with np.load(pathlib.Path(bank) / part / f"layer_{layer:02d}.npz") as z:
        return {k: z[k] for k in z.files}


def scale_from_q999(q999) -> np.ndarray:
    """The scale (glossary): the larger of a neuron's two per-pole 99.9th percentiles of |a|; NaN where non-finite or not positive."""
    q = np.asarray(q999, np.float64)
    assert q.ndim == 2 and q.shape[1] == 2, q.shape
    s = np.maximum(q[:, 0], q[:, 1])
    return np.where(np.isfinite(s) & (s > 0), s, np.nan)


def load_corpus(corpus_dir, tokname: str) -> dict:
    d = pathlib.Path(corpus_dir)
    man = read_json(d / "manifest.json")
    rec = man["tokenizers"][tokname]
    got = sha256(d / "tok" / tokname / "tokens.npy")
    assert got == rec["sha256_of_tokens_npy"], f"{tokname}: tokens.npy sha256 {got} is not the manifest's"
    tokens, offsets = np.load(d / "tok" / tokname / "tokens.npy"), np.load(d / "tok" / tokname / "doc_offsets.npy")
    assert tokens.size == rec["n_tokens"] == int(offsets[-1]), (tokens.size, rec["n_tokens"], int(offsets[-1]))
    return {"tokname": tokname, "manifest": man, "tokens": tokens, "doc_offsets": offsets, "tokens_sha256": got, "tokenizer_dir": str(d / "tok" / tokname / "tokenizer")}


def sampling_ids(special_ids, n_vocab: int, corpus_tokens, n_top: int) -> tuple:
    """(V, record): the ids below n_vocab that are not special, have a non-zero corpus count and are not among the corpus's n_top most frequent
    ids (stable order): the random-sequence vocabulary of the screens (mechanics.sampling_ids with the special ids given)."""
    special = {int(i) for i in special_ids}
    V0 = np.array([i for i in range(n_vocab) if i not in special], np.int64)
    t = np.asarray(corpus_tokens)
    assert t.min() >= 0 and t.max() < n_vocab, (t.min(), t.max(), n_vocab)
    cnt = np.bincount(t, minlength=n_vocab)
    top = np.argsort(-cnt, kind="stable")[:n_top]
    zero, intop = cnt[V0] == 0, np.isin(V0, top)
    V = V0[~zero & ~intop]
    return V, {"n_nonspecial": int(V0.size), "n_zero_count": int(zero.sum()), "n_top_excluded": int((intop & ~zero).sum()), "n_top": int(n_top),
               "n_sampling": int(V.size)}


def window_ids(tokens, t: int, hw: int, length: int) -> np.ndarray:
    """The `length` corpus tokens ending at global token t, never before t's harvest window start."""
    t = int(t)
    return np.asarray(tokens[max(t - length + 1, t - t % hw):t + 1], np.int64)


def natural_windows(tokens, n_windows: int, hw: int, n: int, length: int, seed: int = 4):
    """(window indices, ids [n, length]): the first `length` tokens of n distinct harvest windows drawn by default_rng(seed)."""
    assert length <= hw and n_windows * hw <= len(tokens), (length, hw, n_windows, len(tokens))
    w = np.random.default_rng(seed).choice(n_windows, n, replace=False)
    return w, np.stack([np.asarray(tokens[i * hw:i * hw + length], np.int64) for i in w])


def repeat_flag(w) -> bool:
    """The marked (last) token's 3-gram occurs earlier in the window."""
    x = np.asarray(w, np.int64)
    m = x.size - 1
    return m >= 3 and bool(((x[:m - 2] == x[m - 2]) & (x[1:m - 1] == x[m - 1]) & (x[2:m] == x[m])).any())


def context(tokens, offsets, t: int, decode) -> dict:
    """64 tokens before and 16 after global token t, never crossing its document's bounds."""
    d = int(np.searchsorted(offsets, t, "right") - 1)
    s, e = int(offsets[d]), int(offsets[d + 1])
    return {"doc": d, "pos": t - s, "before": decode(tokens[max(s, t - CTX_BEFORE):t]), "token": decode(tokens[t:t + 1]),
            "after": decode(tokens[t + 1:min(e, t + 1 + CTX_AFTER)])}


def pole_contexts(topk: dict, n: int, s: int, tokens, offsets, decode, pole: str, limit=None) -> list:
    """The bank's strongest passages of one pole as context rows (rank order, stopping at the first empty slot)."""
    rows = []
    for r in range(topk["tok"].shape[-1] if limit is None else limit):
        t = int(topk["tok"][n, s, r])
        if t < 0:
            break
        rows.append({"pole": pole, "rank": r, "tok": t, **context(tokens, offsets, t, decode), "a": float(topk["a"][n, s, r]),
                     "g": float(topk["g"][n, s, r]), "u": float(topk["u"][n, s, r])})
    return rows


def write_contexts(path, rows: list):
    for r in rows:
        assert all(k in r for k in CONTEXT_FIELDS), (path, [k for k in CONTEXT_FIELDS if k not in r])
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_contexts(path) -> list:
    rows = read_jsonl(path)
    assert all(all(k in r for k in CONTEXT_FIELDS) for r in rows), f"{path}: a context row lacks a field of {CONTEXT_FIELDS}"
    assert [r["rank"] for r in rows] == sorted(r["rank"] for r in rows), f"{path}: ranks out of order"
    return rows


# ------------------------------------------------------------------------------------------ falls banks
def fall_stats(before, after) -> dict:
    """The fall over contexts with a_P > 0, with the record's a_P means."""
    b, a = np.asarray(before, np.float64), np.asarray(after, np.float64)
    p = b > 0
    f = (b[p] - a[p]) / b[p]
    return {"mean": float(f.mean()) if p.any() else float("nan"), "median": float(np.median(f)) if p.any() else float("nan"), "n_pos": int(p.sum()),
            "n": int(b.size), "a_before_mean": float(np.asarray(before).mean()), "a_after_mean": float(np.asarray(after).mean())}


def arm_key(arm: str, m: int = 50) -> str:
    return "identity" if arm == "identity" else f"{arm}_direct_m{m}"


def set_of(z, i: int) -> set:
    return {(int(l), int(k)) for l, k in zip(z["set_layer"][i], z["set_neuron"][i]) if l >= 0}


def falls(path, arms, m: int = 50) -> tuple:
    """A reuse falls npz: {arm: fall_stats} for the arms named, and s = |own ∩ cross| / m when both sets are banked."""
    z = np.load(path)
    names = list(z["arm"])
    out = {x: fall_stats(z["a_before"], z["a_after"][names.index(arm_key(x, m))]) for x in arms}
    s = None
    if arm_key("own", m) in names and arm_key("cross", m) in names:
        s = len(set_of(z, names.index(arm_key("own", m))) & set_of(z, names.index(arm_key("cross", m)))) / m
    return out, s


def side_falls(z, side: str) -> tuple:
    """An instruments case npz side: {arm name: mean fall} over every arm, a_before, and the count of contexts with a_P > 0."""
    names = [str(x) for x in z[f"{side}_arms"]]
    b, A = z[f"{side}_a_before"].astype(np.float64), z[f"{side}_a_after"].astype(np.float64)
    return {n: fall_stats(b, A[i])["mean"] for i, n in enumerate(names)}, b, int((b > 0).sum())


def selfcheck() -> dict:
    import tempfile
    out = {}
    tokens = np.arange(40) % 7
    offsets = np.array([0, 10, 25, 40])
    c = context(tokens, offsets, 12, lambda ids: ",".join(map(str, ids)))
    assert c["doc"] == 1 and c["pos"] == 2 and c["before"] == "3,4" and c["token"] == "5"
    assert window_ids(np.arange(100), 37, 16, 8).tolist() == [32, 33, 34, 35, 36, 37]
    assert repeat_flag([1, 2, 3, 9, 1, 2, 3]) and not repeat_flag([1, 2, 3, 9, 1, 2, 4])
    assert np.isnan(scale_from_q999([[0.0, 0.0], [np.nan, 1.0]])).all() and scale_from_q999([[1.0, 3.0]])[0] == 3.0
    V, rec = sampling_ids([0, 1], 10, np.array([2, 2, 2, 3, 3, 4, 5, 9]), 1)
    assert V.tolist() == [3, 4, 5, 9] and rec["n_zero_count"] == 3
    out["corpus"] = "contexts stay inside the document; windows stay inside the harvest window; the repeat flag reads the 3-gram"
    d = pathlib.Path(tempfile.mkdtemp())
    np.savez(d / "f.npz", arm=np.array(["identity", "own_direct_m50", "cross_direct_m50"]), a_before=np.array([1.0, 2.0, -1.0]),
             a_after=np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 0.0], [0.5, 2.0, 0.0]]),
             set_layer=np.array([[-1] * 50, list(range(50)), list(range(50))]), set_neuron=np.array([[-1] * 50, [0] * 50, [0] * 25 + [1] * 25]))
    f, s = falls(d / "f.npz", ("identity", "own", "cross"))
    assert f["identity"]["mean"] == 0 and f["own"]["mean"] == 0.75 and f["cross"]["mean"] == 0.25 and f["own"]["n_pos"] == 2 and s == 0.5
    rows = [{"pole": "L01N2+", "rank": r, "tok": r, "doc": 0, "pos": r, "before": "", "token": "x", "after": "", "a": 1.0} for r in range(3)]
    write_contexts(d / "c.jsonl", rows)
    assert read_contexts(d / "c.jsonl") == rows
    (d / "x").write_bytes(b"abc")
    assert verify(d, {"x": hashlib.sha256(b"abc").hexdigest()})["ok"] and missing(d, ["x", "y"]) == [str(d / "y")]
    assert s3_pull("s3://b/p/", d)[-4:] == ["--profile", "fuelos", "--region", "us-east-1"]
    out["files"] = "falls recomputed from the npz; contexts round-trip with their fields; sha256 index and missing-file list"
    return out
