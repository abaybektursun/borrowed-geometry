"""ALWAYSON instrument (studies/reproductions/alwayson/SPEC_qwen_alwayson.md §2, §5, §6).

Windows. The W1 corpus `docs.jsonl.gz` (one JSON per line, the text under "text"; document id = line index, and a line's "i", when
present, must equal it), tokenized with add_special_tokens=False; the documents with at least `length` tokens are eligible; `n` of them
are drawn with numpy default_rng(seed).choice(n_eligible, n, replace=False), kept in draw order (so windows 0..n/2-1 and n/2..n-1 are two
random halves, not two stretches of the band-ordered corpus); each window is its document's first `length` tokens.

ā. For neuron k of block l, the mean over window positions 1..length-1 (position 0 excluded) of a_k = act(g_k) u_k, the input of
`mlp.down_proj`, read by a forward pre-hook on the bf16 model; per batch summed in fp32, accumulated in float64. m = the mean of |a_k| over
the same positions. The position-0 sum is kept apart so the including version is reported (§8). The forward runs the text tower only
(no LM head).

Sets. T1 per block: the k1 = round(frac W) largest |ā| of the block. T2: the k2 = round(frac L W) largest |ā| over all blocks (flat index
l W + k). Ties go to the lower index (stable sort). Controls: C_norm, the n_b largest down_proj column norms of each loop block (weights only);
C_dir, the n_b largest |u . W_down[:, n]| of each loop block over all its columns (weights only), u the top left singular vector of
D = W_edited - W_base (fp32) restricted to the loop set's columns, W_edited rebuilt from the base bfloat16 tensor and the released sparse
edit (flat row-major indices, bfloat16 bit patterns); D must be zero outside the loop set's columns (asserted); sigma_1 / sigma_2 of D is the
rank-1 check; C_rand, n_b uniform draws without replacement per loop block, default_rng(seed) for seeds 0..n_rand-1, blocks in ascending order.
Spearman with average ranks; its interval is boot_neurons' percentile bootstrap over neurons (rng.integers(0, n, n) per draw, 2.5 and 97.5
percentiles of the finite draws).

Torch is imported inside the functions that need it, so the verdict imports this module with NumPy alone.
Fail-loud: no try/except, no fallback.
"""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np

SITES = ("down_proj_input", "up_proj_output")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokens_sha256(tokens: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(tokens, dtype=np.int32).tobytes())


# ------------------------------------------------------------------------------------------ (a) windows
def read_docs(path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.read().splitlines()
    first = json.loads(lines[0])
    assert "text" in first, f"{path}: the first line has keys {sorted(first)}, no 'text'"
    texts = []
    for j, line in enumerate(lines):
        d = json.loads(line)
        assert d.get("i", j) == j, f"{path}: line {j} has i={d['i']}"
        texts.append(d["text"])
    return texts


def windows(docs, tokenizer, n: int = 2000, length: int = 512, seed: int = 0, chunk: int = 1000) -> dict:
    texts = read_docs(docs)
    heads, n_tok = [], []
    for s in range(0, len(texts), chunk):
        for ids in tokenizer(texts[s:s + chunk], add_special_tokens=False)["input_ids"]:
            n_tok.append(len(ids))
            heads.append(ids[:length])
    eligible = [j for j, c in enumerate(n_tok) if c >= length]
    assert len(eligible) >= n, f"{len(eligible)} documents with >= {length} tokens, {n} needed"
    pick = np.random.default_rng(seed).choice(len(eligible), size=n, replace=False)
    doc_ids = [int(eligible[i]) for i in pick]
    tokens = np.array([heads[d] for d in doc_ids], dtype=np.int32)
    assert tokens.shape == (n, length), tokens.shape
    return {"tokens": tokens, "doc_ids": doc_ids, "sha256": tokens_sha256(tokens), "n_docs": len(texts), "n_eligible": len(eligible),
            "n_tokens_corpus": int(sum(n_tok)), "n": n, "length": length, "seed": seed,
            "rule": "documents with >= length tokens (add_special_tokens=False); default_rng(seed).choice(n_eligible, n, replace=False) in "
                    "draw order; each window its document's first length tokens; document id = line index of docs.jsonl.gz"}


# ------------------------------------------------------------------------------------------ model access
def text_config(model):
    t = model.config.model_type
    assert t in ("qwen3_5", "qwen3_5_text"), f"model_type {t}: not a Qwen3.5 object"
    return model.config.text_config if t == "qwen3_5" else model.config


def text_tower(model):
    """Qwen3_5ForConditionalGeneration: model.model.language_model; Qwen3_5ForCausalLM: model.model."""
    tower = model.model.language_model if text_config(model) is not model.config else model.model
    assert type(tower).__name__ == "Qwen3_5TextModel", type(tower).__name__
    return tower


def text_layers(model, n_blocks: int | None = None, width: int | None = None) -> list:
    cfg = text_config(model)
    layers = list(text_tower(model).layers)
    assert len(layers) == cfg.num_hidden_layers, (len(layers), cfg.num_hidden_layers)
    assert n_blocks is None or len(layers) == n_blocks, f"{len(layers)} blocks, expected {n_blocks}"
    for i, layer in enumerate(layers):
        d = layer.mlp.down_proj
        assert d.in_features == cfg.intermediate_size, (i, d.in_features, cfg.intermediate_size)
        assert width is None or d.in_features == width, f"block {i}: FFN width {d.in_features}, expected {width}"
    return layers


def sha256_tensor(t) -> str:
    """sha256 of the tensor's bytes in its own dtype, row-major (for bfloat16: the convention of the logs' apply_edit.py)."""
    import torch
    return sha256_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())


def stored_tensors(model_dir, names: list) -> dict:
    """The named tensors as the checkpoint stores them (safetensors, through the index when the checkpoint is sharded)."""
    import pathlib
    from safetensors import safe_open
    d = pathlib.Path(model_dir)
    idx = d / "model.safetensors.index.json"
    where = json.loads(idx.read_text())["weight_map"] if idx.exists() else {n: "model.safetensors" for n in names}
    out = {}
    for n in names:
        assert n in where, f"{n} is not in the checkpoint"
        with safe_open(str(d / where[n]), framework="pt") as f:
            out[n] = f.get_tensor(n)
    return out


def colnorms(model) -> np.ndarray:
    """||W_down[:, k]|| in fp32 for every block, [n_blocks, width]."""
    import torch
    with torch.no_grad():
        return np.stack([l.mlp.down_proj.weight.float().norm(dim=0).cpu().numpy() for l in text_layers(model)]).astype(np.float32)


# ------------------------------------------------------------------------------------------ (b) background means
def background_means(model, tokens: np.ndarray, batch: int, site: str = "down_proj_input") -> dict:
    """Sums of a, |a| over positions 1..T-1 and of a at position 0, per block and neuron (float64), with the position count."""
    import torch
    assert site in SITES, site
    layers = text_layers(model)
    tower = text_tower(model)
    L, W = len(layers), layers[0].mlp.down_proj.in_features
    dev = next(model.parameters()).device
    s, sa, s0 = (torch.zeros(L, W, dtype=torch.float64, device=dev) for _ in range(3))
    seen = {}

    def take(l, x):
        assert x.shape[-1] == W and x.dim() == 3, (l, tuple(x.shape))
        if not seen:
            seen.update(shape=list(x.shape), dtype=str(x.dtype))
        body = x[:, 1:].float()
        s[l] += body.sum((0, 1)).double()
        sa[l] += body.abs().sum((0, 1)).double()
        s0[l] += x[:, 0].float().sum(0).double()

    def hook(l):
        if site == "down_proj_input":
            return layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, args: take(l, args[0]))
        return layers[l].mlp.up_proj.register_forward_hook(lambda mod, args, out: take(l, out))

    handles = [hook(l) for l in range(L)]
    with torch.inference_mode():
        for i in range(0, len(tokens), batch):
            tower(input_ids=torch.as_tensor(tokens[i:i + batch], dtype=torch.long, device=dev), use_cache=False)
    for h in handles:
        h.remove()
    n_win, T = tokens.shape
    return {"sum": s.cpu().numpy(), "abs_sum": sa.cpu().numpy(), "pos0_sum": s0.cpu().numpy(), "count": n_win * (T - 1), "n_windows": n_win,
            "hooked": seen, "site": site}


def means(*parts) -> dict:
    """ā, m and the version including position 0, from one or more background_means results."""
    assert len({p["site"] for p in parts}) == 1
    c, nw = sum(p["count"] for p in parts), sum(p["n_windows"] for p in parts)
    s, sa, s0 = (sum(p[k] for p in parts) for k in ("sum", "abs_sum", "pos0_sum"))
    return {"abar": (s / c).astype(np.float32), "mabs": (sa / c).astype(np.float32), "abar_with_pos0": ((s + s0) / (c + nw)).astype(np.float32),
            "count": c, "n_windows": nw}


# ------------------------------------------------------------------------------------------ (c) sets
def top_idx(v: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest values of v; ties to the lower index."""
    return np.argsort(-v, kind="stable")[:k]


def sets(abar: np.ndarray, frac: float = 0.01) -> dict:
    a = np.abs(abar.astype(np.float64))
    L, W = a.shape
    k1, k2 = round(frac * W), round(frac * L * W)
    T1 = np.stack([np.sort(top_idx(a[l], k1)) for l in range(L)])
    T2 = np.sort(top_idx(a.reshape(-1), k2))
    return {"k1": k1, "k2": k2, "n_blocks": L, "width": W, "T1": T1, "T2": T2, "T2_per_block": np.bincount(T2 // W, minlength=L),
            "cut1": np.array([a[l, T1[l]].min() for l in range(L)]), "cut2": float(a.reshape(-1)[T2].min()), "median": np.median(a, 1)}


def count_in(S: dict, st: dict) -> dict:
    """Members of S = {block: [neuron]} in T1 of their own block and in T2."""
    W = st["width"]
    t2 = set(st["T2"].tolist())
    p1 = {b: len(set(S[b]) & set(st["T1"][b].tolist())) for b in sorted(S)}
    p2 = {b: sum(1 for k in S[b] if b * W + k in t2) for b in sorted(S)}
    return {"T1": sum(p1.values()), "T2": sum(p2.values()), "T1_per_block": {str(b): v for b, v in p1.items()},
            "T2_per_block": {str(b): v for b, v in p2.items()}}


def member_ranks(abar: np.ndarray, mabs: np.ndarray, S: dict) -> dict:
    """Per member: ā, m, rank from the top (1 = largest) and percentile (share of the block's neurons below it, %) by |ā| and by m."""
    out = {}
    for b in sorted(S):
        x, m = np.abs(abar[b].astype(np.float64)), mabs[b].astype(np.float64)
        out[str(b)] = [{"neuron": int(k), "abar": float(abar[b, k]), "mabs": float(m[k]),
                        "rank_abar": int((x > x[k]).sum()) + 1, "pct_abar": float(100 * (x < x[k]).mean()),
                        "rank_m": int((m > m[k]).sum()) + 1, "pct_m": float(100 * (m < m[k]).mean())} for k in S[b]]
    return out


# ------------------------------------------------------------------------------------------ (d) controls
def c_norm(cn: np.ndarray, sizes: dict) -> dict:
    return {b: sorted(top_idx(cn[b].astype(np.float64), n).tolist()) for b, n in sorted(sizes.items())}


def rebuild_edited(base, idx: np.ndarray, val: np.ndarray):
    """The edited tensor: the base bfloat16 tensor with its flat row-major entries idx set to the bfloat16 bit patterns val (uint16)."""
    import torch
    assert base.dtype == torch.bfloat16 and idx.dtype == np.int32 and val.dtype == np.uint16 and idx.shape == val.shape, (base.dtype, idx.dtype, val.dtype)
    e = base.detach().cpu().contiguous().view(torch.int16).reshape(-1).clone()
    e[torch.from_numpy(idx.astype(np.int64))] = torch.from_numpy(val.view(np.int16))
    return e.view(torch.bfloat16).reshape(base.shape)


def edit_direction(base, edited, selected: list) -> dict:
    """D = edited - base in fp32, asserted zero outside the selected columns; u = the top left singular vector of D[:, selected]; the
    singular values, sigma_1 / sigma_2 and u . W_base[:, n] for every column n."""
    import torch
    W = base.detach().cpu().float()
    D = edited.detach().cpu().float() - W
    nz = torch.nonzero(D.abs().sum(0)).flatten().tolist()
    assert set(nz) <= set(selected), f"the edit changes {len(set(nz) - set(selected))} columns outside the loop set"
    U, S, _ = torch.linalg.svd(D[:, sorted(selected)], full_matrices=False)
    u = U[:, 0]
    return {"u": u.numpy(), "singular_values": S.numpy(), "rank1_ratio": float(S[0] / S[1]), "nonzero_columns": nz, "proj": (u @ W).numpy()}


def c_dir(proj: dict, sizes: dict) -> dict:
    """proj {block: u . W_down[:, n] over all n}: the n_b largest |proj| per block."""
    return c_norm({b: np.abs(proj[b]) for b in proj}, sizes)


def c_rand(width: int, sizes: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {b: sorted(rng.choice(width, size=n, replace=False).tolist()) for b, n in sorted(sizes.items())}


def c_rand_counts(st: dict, sizes: dict, n_rand: int, at_least: int | None = None) -> dict:
    rows = [count_in(c_rand(st["width"], sizes, s), st) for s in range(n_rand)]
    out = {"seeds": [0, n_rand - 1]}
    for key in ("T1", "T2"):
        v = np.array([r[key] for r in rows])
        out[key] = {"counts": v.tolist(), "mean": float(v.mean()), "q025": float(np.percentile(v, 2.5)), "q975": float(np.percentile(v, 97.5)),
                    "max": int(v.max()), "mean_per_block": {str(b): float(np.mean([r[f"{key}_per_block"][str(b)] for r in rows])) for b in sorted(sizes)}}
        if at_least is not None:
            out[key]["share_at_least"] = {"value": at_least, "share": float((v >= at_least).mean())}
    return out


# ------------------------------------------------------------------------------------------ (e) Spearman
def avg_rank(x: np.ndarray) -> np.ndarray:
    s = np.sort(x)
    return (np.searchsorted(s, x, "left") + np.searchsorted(s, x, "right") - 1) / 2.0


def spearman(x, y) -> float:
    rx, ry = avg_rank(np.asarray(x, np.float64)), avg_rank(np.asarray(y, np.float64))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / d) if d > 0 else float("nan")


def boot_spearman(x, y, n_boot: int = 2000, seed: int = 0) -> dict:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        draws[b] = spearman(x[i], y[i])
    ok = draws[np.isfinite(draws)]
    assert ok.size >= 2, "fewer than two finite bootstrap draws"
    return {"point": spearman(x, y), "lo": float(np.percentile(ok, 2.5)), "hi": float(np.percentile(ok, 97.5)), "n": n, "n_boot": n_boot,
            "seed": seed, "n_nonfinite_draws": int(n_boot - ok.size)}


def spearman_blocks(abar: np.ndarray, cn: np.ndarray, n_boot: int, seed: int) -> dict:
    idx = np.arange(abar.shape[1])
    return {str(l): {"colnorm": boot_spearman(idx, cn[l], n_boot, seed), "abs_abar": boot_spearman(idx, np.abs(abar[l]), n_boot, seed)}
            for l in range(abar.shape[0])}


# ------------------------------------------------------------------------------------------ (f) gates
def known_gate(hashes: dict, reference: dict) -> dict:
    """hashes, reference {block: sha256}; passes when every block's hash equals its reference."""
    assert set(hashes) == set(reference), (sorted(hashes), sorted(reference))
    per = {b: hashes[b] == reference[b] for b in sorted(reference)}
    return {"pass": all(per.values()), "per_block": per, "hashes": hashes, "reference": reference}


def loop_gate(loop: dict, manifest: dict, per_block: int, width: int, hidden: int) -> dict:
    """loop {block: [neuron]}; manifest {block: {"selected_neurons", "changed_values"}}."""
    per = {}
    for b in sorted(manifest):
        L, sel = loop[b], manifest[b]["selected_neurons"]
        per[str(b)] = {"n": len(L), "distinct": len(set(L)) == len(L), "in_range": all(0 <= k < width for k in L),
                       "equal_to_manifest": sorted(L) == sorted(sel), "changed_values": manifest[b]["changed_values"],
                       "changed_values_ok": manifest[b]["changed_values"] == per_block * hidden}
        per[str(b)]["pass"] = (per[str(b)]["n"] == per_block and per[str(b)]["distinct"] and per[str(b)]["in_range"]
                               and per[str(b)]["equal_to_manifest"] and per[str(b)]["changed_values_ok"])
    assert set(loop) == set(manifest), (sorted(loop), sorted(manifest))
    return {"pass": all(v["pass"] for v in per.values()), "per_block": per}


def shifted(loop: dict, width: int) -> dict:
    return {b: [(k + 1) % width for k in v] for b, v in loop.items()}


def jaccard(a, b) -> float:
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b)


def permuted_within_block(T1: np.ndarray, width: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.sort(rng.permutation(width)[row]) for row in T1])


def split_gate(T1a: np.ndarray, T1b: np.ndarray, jmin: float, blocks: list) -> dict:
    """Jaccard of the two halves' T1 in every block (all reported); passes when the minimum over `blocks` (the loop blocks) is >= jmin."""
    j = [jaccard(a, b) for a, b in zip(T1a, T1b)]
    g = min(j[b] for b in blocks)
    return {"pass": bool(g >= jmin), "min": float(g), "blocks": list(blocks), "jaccard": j, "min_all_blocks": float(min(j)), "threshold": jmin}


def a2_room(st: dict, sizes: dict, line: int) -> dict:
    """A2's upper bound: the sum over the loop blocks of min(n_b, the block's members of T2); "no room" when it is under the line (§6)."""
    bound = int(sum(min(n, int(st["T2_per_block"][b])) for b, n in sorted(sizes.items())))
    return {"T2_in_loop_blocks": int(sum(st["T2_per_block"][b] for b in sizes)), "bound": bound, "line": line, "no_room": bound < line}


def identity_gate(first: np.ndarray, second: np.ndarray, tol: float) -> dict:
    d = float(np.abs(first.astype(np.float64) - second.astype(np.float64)).max())
    return {"pass": d <= tol, "max_abs_diff": d, "max_abs_abar": float(np.abs(first).max()), "tol": tol}


def range_gate(st: dict, blocks: list, ratio: float) -> dict:
    r = {str(b): float(st["cut1"][b] / st["median"][b]) for b in blocks}
    return {"pass": all(v >= ratio for v in r.values()), "cut_over_median": r, "cut": {str(b): float(st["cut1"][b]) for b in blocks},
            "median_abs_abar": {str(b): float(st["median"][b]) for b in blocks}, "threshold": ratio}


# ------------------------------------------------------------------------------------------ (g) selfcheck
def selfcheck() -> dict:
    rng = np.random.default_rng(0)
    L, W = 24, 3584
    abar = rng.standard_normal((L, W)).astype(np.float32)
    st = sets(abar)
    assert (st["k1"], st["k2"]) == (36, 860), (st["k1"], st["k2"])
    assert st["T1"].shape == (L, 36) and all(len(set(r.tolist())) == 36 for r in st["T1"])
    assert len(set(st["T2"].tolist())) == 860 and int(st["T2_per_block"].sum()) == 860
    a = np.abs(abar)
    assert all(a[l, st["T1"][l]].min() >= np.delete(a[l], st["T1"][l]).max() for l in range(L)), "T1 is not the top of its block"
    assert a.reshape(-1)[st["T2"]].min() >= np.delete(a.reshape(-1), st["T2"]).max(), "T2 is not the global top"
    out_t1 = {b: [k for k in range(W) if k not in set(st["T1"][b].tolist())] for b in (15, 19)}
    S = {15: st["T1"][15][:10].tolist() + out_t1[15][:54], 19: st["T1"][19][:3].tolist() + out_t1[19][:61]}
    c = count_in(S, st)
    assert c["T1"] == 13 and c["T1_per_block"] == {"15": 10, "19": 3}, c
    t2 = set(st["T2"].tolist())
    assert c["T2"] == sum(1 for b in S for k in S[b] if b * W + k in t2)
    sizes = {15: 64, 19: 64}
    cr = c_rand_counts(st, sizes, 100)
    chance = 64 * 36 / W
    assert all(abs(v - chance) < 0.25 for v in cr["T1"]["mean_per_block"].values()), (cr["T1"]["mean_per_block"], chance)
    cn = rng.random((L, W)).astype(np.float32)
    cnorm = c_norm(cn, sizes)
    assert all(len(v) == 64 and min(cn[b, v]) >= np.delete(cn[b], v).max() for b, v in cnorm.items())
    x = np.arange(W)
    assert spearman(x, x ** 3) == 1.0 and spearman(x, -x) == -1.0
    assert np.array_equal(avg_rank(np.array([3.0, 1.0, 2.0, 2.0])), np.array([3.0, 0.0, 1.5, 1.5]))
    assert abs(spearman(x, rng.random(W))) < 0.1
    bm = boot_spearman(x, np.exp(x / W), 200, 0)
    assert bm["point"] == 1.0 and bm["lo"] == 1.0 and bm["hi"] == 1.0, bm
    j_perm = split_gate(st["T1"], permuted_within_block(st["T1"], W), 0.6, [15, 19])
    assert split_gate(st["T1"], st["T1"], 0.6, [15, 19])["min"] == 1.0 and not j_perm["pass"] and j_perm["min"] < 0.1, j_perm["min"]
    t1_other = st["T1"].copy()
    t1_other[0] = permuted_within_block(st["T1"][:1], W)[0]
    assert split_gate(st["T1"], t1_other, 0.6, [15, 19])["pass"] and not split_gate(st["T1"], t1_other, 0.6, [0, 19])["pass"], "split gate reads other blocks"
    room = a2_room({"T2_per_block": np.array([0] * 15 + [100, 0, 0, 0, 10] + [0] * 4)}, sizes, 32)
    assert (room["bound"], room["no_room"]) == (74, False) and a2_room({"T2_per_block": np.array([0] * 15 + [20, 0, 0, 0, 11] + [0] * 4)}, sizes, 32)["no_room"]
    loop = {15: S[15], 19: S[19]}
    man = {b: {"selected_neurons": list(v), "changed_values": 64 * 1024} for b, v in loop.items()}
    assert loop_gate(loop, man, 64, W, 1024)["pass"] and not loop_gate(shifted(loop, W), man, 64, W, 1024)["pass"]
    ref = {15: "h15", 19: "h19"}
    assert known_gate({15: "h15", 19: "h19"}, ref)["pass"] and not known_gate({15: "h15", 19: "x"}, ref)["pass"]
    return {"k1": st["k1"], "k2": st["k2"], "c_rand_T1_mean_per_block": cr["T1"]["mean_per_block"], "chance_per_block": chance,
            "permuted_jaccard_min": j_perm["min"]}


if __name__ == "__main__":
    print(json.dumps(selfcheck()))
    print("ALWAYSON_SELFCHECK_OK")
