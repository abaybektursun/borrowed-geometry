"""RLN-2 (studies/rlneurons/SPEC2.md): the base model and the RL model on the same tokens, per neuron.

Both models are loaded on one GPU. For every sequence the base forward stores each layer's MLP activation a (the
input of mlp.down_proj); the RL forward compares its own a with it, layer by layer. Position 0 of every sequence
(and the BOS, if the tokenizer has one) is excluded.

Text sets
  C      the first --c-windows windows of the fixed corpus (general text).
  Mrl    the RL model's saved MATH-500 generations, prompt + text, cut at --max-len tokens.
  Mbase  the base model's saved MATH-500 generations, the same way.

Per neuron and set (float64 sums): n, Σx, Σy, Σx², Σy², Σxy (x base, y RL).
Per pole and set: firing counts fx, fy, fxy at the thresholds μ ± 3σ of the BASE model on C (pass 1 on C gives
the thresholds; pass 2 on C gives its counts).
Per pole and model, over Mrl+Mbase: the 20 strongest positions (math_topk).
Per problem and model: the mean a over the prompt tokens (prompt_mean_*.npy, float16).
Then: pole selection by the frozen rule (SPEC2 §3) and contexts for the selected poles (math text) and for the
pole lists of --lists (general corpus, from the banked harvests' topk).

    python -m infra.aws_pg.jobs.rln_math --out <dir> --corpus <uri> --lists <uri> --gen-rl <uri> --gen-base <uri>
        --topk base=<uri>,rl=<uri>,t14=<uri>,t15=<uri>

Fail loud: no try/except, no fallback.
"""
import argparse
import json
import pathlib
import time

import numpy as np

BASE = ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f")
RL = ("allenai/Olmo-3.1-7B-RL-Zero-Math", "364820b002fc8e81d11a81c7fc9dd6b49c83cd05")
K_MATH = 20
N_SEL, N_CTRL, MIN_FIRE = 1000, 500, 50


# ------------------------------------------------------------------ pure pieces (self-tested before any model loads)
class Moments:
    """Float64 sums per neuron for one layer and one set."""

    def __init__(self, torch, width, device):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.n, self.s = 0, {k: z(width) for k in ("x", "y", "xx", "yy", "xy")}
        self.f = {k: torch.zeros(width, 2, dtype=torch.int64, device=device) for k in ("x", "y", "xy")}

    def add(self, x, y, thr=None):
        """x, y: [T, width] float64. thr: None or (hi[width], lo[width])."""
        self.n += x.shape[0]
        self.s["x"] += x.sum(0); self.s["y"] += y.sum(0)
        self.s["xx"] += (x * x).sum(0); self.s["yy"] += (y * y).sum(0); self.s["xy"] += (x * y).sum(0)
        if thr is not None:
            hi, lo = thr
            for j, (fx, fy) in enumerate(((x > hi, y > hi), (x < lo, y < lo))):
                self.f["x"][:, j] += fx.sum(0); self.f["y"][:, j] += fy.sum(0); self.f["xy"][:, j] += (fx & fy).sum(0)

    def arrays(self):
        return {**{"s_" + k: v.cpu().numpy() for k, v in self.s.items()},
                **{"f_" + k: v.cpu().numpy() for k, v in self.f.items()}, "n": np.int64(self.n)}


def stats(a: dict) -> dict:
    """mean, std, Pearson r and slope of y on x from the sums (numpy, any leading shape)."""
    n = float(a["n"])
    mx, my = a["s_x"] / n, a["s_y"] / n
    vx, vy = a["s_xx"] / n - mx * mx, a["s_yy"] / n - my * my
    cov = a["s_xy"] / n - mx * my
    return {"mx": mx, "my": my, "sx": np.sqrt(np.maximum(vx, 0)), "sy": np.sqrt(np.maximum(vy, 0)),
            "r": cov / np.sqrt(np.maximum(vx * vy, 1e-300)), "slope": cov / np.maximum(vx, 1e-300)}


class TopK:
    """The K strongest positions per pole for one layer and one model."""

    def __init__(self, torch, width, k, device):
        self.t, self.k = torch, k
        self.v = torch.full((k, width, 2), -float("inf"), dtype=torch.float32, device=device)
        self.i = torch.full((k, width, 2), -1, dtype=torch.int64, device=device)

    def add(self, a, g0):
        """a: [T, width] float32; g0: global index of a[0]."""
        t = self.t
        idx = (g0 + t.arange(a.shape[0], device=a.device)).view(-1, 1).expand(-1, a.shape[1])
        for j, v in enumerate((a, -a)):
            vv, ii = t.cat([self.v[:, :, j], v]), t.cat([self.i[:, :, j], idx])
            top = vv.topk(self.k, dim=0)
            self.v[:, :, j], self.i[:, :, j] = top.values, ii.gather(0, top.indices)

    def arrays(self):
        return (self.v.permute(1, 2, 0).cpu().numpy(), self.i.permute(1, 2, 0).cpu().numpy())   # [width, 2, K]


def select(fx, fy, fxy, seed=0):
    """SPEC2 §3. fx, fy, fxy: [L, W, 2] firing counts on the math sets. Returns {list name: [(l, n, s), ...]}."""
    elig = (fx + fy) >= MIN_FIRE
    jac = fxy / np.maximum(fx + fy - fxy, 1)
    lr = np.log((fy + 1.0) / (fx + 1.0))
    flat = np.flatnonzero(elig.ravel())
    assert flat.size >= N_SEL + N_CTRL, f"only {flat.size} eligible poles"
    pick = lambda score: flat[np.argsort(score.ravel()[flat], kind="stable")[:N_SEL]]
    out = {"low_jaccard": pick(jac), "fires_more": pick(-lr), "fires_less": pick(lr)}
    taken = np.unique(np.concatenate(list(out.values())))
    rest = np.setdiff1d(flat, taken)
    out["control"] = np.sort(np.random.default_rng(seed).choice(rest, N_CTRL, replace=False))
    return {k: [tuple(int(q) for q in np.unravel_index(i, fx.shape)) for i in v] for k, v in out.items()}


def selftest(torch):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4000, 7, generator=g, dtype=torch.float64)
    y = 2.0 * x + 0.5 * torch.randn(4000, 7, generator=g, dtype=torch.float64)
    m = Moments(torch, 7, "cpu")
    hi, lo = x.mean(0) + 3 * x.std(0), x.mean(0) - 3 * x.std(0)
    for c in range(0, 4000, 1000):
        m.add(x[c:c + 1000], y[c:c + 1000], (hi, lo))
    st = stats(m.arrays())
    ref = np.array([np.corrcoef(x[:, j], y[:, j])[0, 1] for j in range(7)])
    assert np.abs(st["r"] - ref).max() < 1e-9 and np.abs(st["slope"] - 2.0).max() < 0.05, st
    assert int(m.f["x"][:, 0].sum()) == int((x > hi).sum()) and int(m.f["xy"][:, 1].sum()) == int(((x < lo) & (y < lo)).sum())
    ident = Moments(torch, 7, "cpu"); ident.add(x, x, (hi, lo))
    si = stats(ident.arrays())
    assert np.abs(si["r"] - 1).max() < 1e-12 and (ident.f["x"] == ident.f["xy"]).all(), "identity pair must give r = 1"
    shuf = Moments(torch, 7, "cpu"); shuf.add(x, x[torch.randperm(4000, generator=g)])
    assert np.abs(stats(shuf.arrays())["r"]).max() < 0.1, "a shuffled pair must give r near 0"
    a = torch.randn(300, 5, generator=g)
    tk = TopK(torch, 5, 4, "cpu")
    for c in range(0, 300, 100):
        tk.add(a[c:c + 100], 1000 + c)
    v, i = tk.arrays()
    for n in range(5):
        assert set(i[n, 0].tolist()) == set((1000 + a[:, n].topk(4).indices).tolist())
        assert set(i[n, 1].tolist()) == set((1000 + (-a[:, n]).topk(4).indices).tolist())
    rng = np.random.default_rng(1)
    fx = rng.integers(0, 400, (2, 3000, 2)).astype(np.float64); fy = fx.copy(); fxy = fx.copy()
    fy[0, :5, 0] = fx[0, :5, 0] * 50 + 5000; fxy[1, :5, 1] = 0; fx[1, :5, 1] += 60
    s = select(fx, fy, np.minimum(fxy, np.minimum(fx, fy)))
    assert {(0, n, 0) for n in range(5)} <= set(s["fires_more"]) and {(1, n, 1) for n in range(5)} <= set(s["low_jaccard"])
    assert not set(s["control"]) & (set(s["fires_more"]) | set(s["fires_less"]) | set(s["low_jaccard"]))
    print("[rln] selftest ok", flush=True)


# ------------------------------------------------------------------ job
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--lists", required=True, help="JSON {name: {'pair': [a, b], 'poles': ['L..N..+', ...]}}")
    ap.add_argument("--gen-rl", required=True)
    ap.add_argument("--gen-base", required=True)
    ap.add_argument("--topk", required=True, help="name=uri,... harvest out dirs for the --lists pairs")
    ap.add_argument("--c-windows", type=int, default=512)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--limit-docs", type=int, default=0, help="smoke only: first N documents of each math set")
    ap.add_argument("--rl-repo", default=RL[0], help="the second model (y); default the RL-Zero-Math model")
    ap.add_argument("--rl-rev", default=RL[1])
    ap.add_argument("--no-contexts", action="store_true", help="statistics only: skip selection and contexts")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import torch
    from infra.aws_pg.jobs.neurons_harvest import download, fetch, fetch_corpus
    from infra.pg import neurons_corpus as NC
    from infra.pg import neurons_harvest as NH
    selftest(torch)
    assert torch.cuda.is_available()
    dev = "cuda"
    RLM = (a.rl_repo, a.rl_rev)
    rec = {"args": vars(a), "base": BASE, "rl": RLM, "started_utc": NH.utc()}

    def status(phase, **kw):
        rec.update(kw); rec["phase"], rec["updated_utc"] = phase, NH.utc()
        NH.dump(out / "metrics.json", rec)
        print(f"[rln] {phase}", flush=True)

    status("inputs")
    corpus = NC.load_tok(fetch_corpus(a.corpus, "olmo3"), "olmo3")
    lists = json.loads(fetch(a.lists, "lists.json").read_text())
    gens = {k: [json.loads(x) for x in fetch(u, f"gen_{k}.jsonl").read_text().splitlines()]
            for k, u in (("Mrl", a.gen_rl), ("Mbase", a.gen_base))}
    for k in gens:
        gens[k].sort(key=lambda r: r["problem_index"])
        assert len(gens[k]) == 500 and [r["problem_index"] for r in gens[k]] == list(range(500)), k
        if a.limit_docs:
            gens[k] = gens[k][:a.limit_docs]

    status("download")
    models, toks = {}, {}
    for key, (repo, rev) in (("base", BASE), ("rl", RLM)):
        local, sha, rec[f"download_{key}"] = download(repo, rev)
        assert sha == rev, (sha, rev)
        models[key], toks[key] = NH.load_model(local, "O7")
    tok = toks["base"]
    va, vb = tok.get_vocab(), toks["rl"].get_vocab()
    rec["vocab_entries_differing"] = sorted(k for k in set(va) | set(vb) if va.get(k) != vb.get(k))[:50]
    assert models["base"].get_input_embeddings().weight.shape == models["rl"].get_input_embeddings().weight.shape
    bos = tok.bos_token_id
    off = 0 if bos is None else 1
    layers = {k: NH.text_tower(m).layers for k, m in models.items()}
    L, W = len(layers["base"]), layers["base"][0].mlp.down_proj.in_features
    taps = {k: NH.MLPTap(layers[k]) for k in models}
    nb = sum(not torch.equal(p, q) for p, q in zip(models["base"].parameters(), models["rl"].parameters()))
    assert nb > 0, "the two models have identical weights"
    rec["n_param_tensors_differing"] = nb

    # ---- sequences ---------------------------------------------------------------------------------------
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    seqs, first20 = {"C": [], "Mrl": [], "Mbase": []}, {}
    ctok = corpus["tokens"]
    for w in range(a.c_windows):
        seqs["C"].append({"ids": ctok[w * a.window:(w + 1) * a.window].astype(np.int64), "n_prompt": 0})
    for k, rows in gens.items():
        hit = 0
        for r in rows:
            p, t = enc(r["prompt"]), enc(r["text"])
            hit += p[:20] == r["prompt_first20"]
            ids = np.array((p + t)[:a.max_len], np.int64)
            seqs[k].append({"ids": ids, "n_prompt": min(len(p), a.max_len), "score": int(r["score"]),
                            "n_full": len(p) + len(t)})
        first20[k] = hit / len(rows)
        assert first20[k] >= 0.95, f"{k}: only {first20[k]:.3f} of prompts re-tokenize to the saved first 20 ids"
    rec["prompt_first20_match"] = first20
    # the second model must read the very same ids as the same text (its tokenizer may add special tokens)
    used = np.unique(np.concatenate([q["ids"] for v in seqs.values() for q in v]))
    bad = [int(i) for i in used if tok.convert_ids_to_tokens(int(i)) != toks["rl"].convert_ids_to_tokens(int(i))]
    assert not bad, f"{len(bad)} used token ids mean something else to the second model: {bad[:10]}"
    rec["n_token_ids_used"] = int(used.size)
    rec["n_tokens"] = {k: int(sum(len(s["ids"]) for s in v)) for k, v in seqs.items()}
    rec["n_truncated"] = {k: int(sum(s.get("n_full", 0) > a.max_len for s in v)) for k, v in seqs.items()}
    # the math token stream (Mrl then Mbase) with document offsets, for contexts
    mdocs = seqs["Mrl"] + seqs["Mbase"]
    moff = np.concatenate([[0], np.cumsum([len(s["ids"]) for s in mdocs])]).astype(np.int64)
    mtok = np.concatenate([s["ids"] for s in mdocs])
    np.savez_compressed(out / "math_tokens.npz", tokens=mtok.astype(np.int32), doc_offsets=moff,
                        n_prompt=np.array([s["n_prompt"] for s in mdocs]), score=np.array([s["score"] for s in mdocs]),
                        n_rl_docs=len(seqs["Mrl"]))

    mom = {s: [Moments(torch, W, dev) for _ in range(L)] for s in ("C", "Mrl", "Mbase")}
    topk = {m: [TopK(torch, W, K_MATH, dev) for _ in range(L)] for m in ("base", "rl")}
    pmean = {m: np.zeros((len(seqs["Mrl"]), L, W), np.float16) for m in ("base", "rl")}
    nll = {s: {m: [0.0, 0] for m in ("base", "rl")} for s in seqs}
    thr = [None] * L

    def run_set(name, counts: bool, moments: bool, math_g0=None):
        t0, g0 = time.time(), math_g0
        for d, s in enumerate(seqs[name]):
            ids = torch.from_numpy(s["ids"]).to(dev)
            x = (ids if bos is None else torch.cat([torch.tensor([bos], device=dev), ids])).unsqueeze(0)
            keep = slice(off + 1, None)                    # drop the BOS and position 0 of the sequence
            store = [None] * L

            def fb(lyr, g, u, av):
                store[lyr] = av[0, keep]

            def fr(lyr, g, u, av):
                xb, yr = store[lyr], av[0, keep]
                store[lyr] = None
                if moments or counts:
                    m = mom[name][lyr]
                    xd, yd = xb.double(), yr.double()
                    if moments:
                        m.add(xd, yd, thr[lyr] if counts else None)
                    else:                                  # counts only (C pass 2): add firing counts, no sums
                        keep_n, keep_s = m.n, {k: v.clone() for k, v in m.s.items()}
                        m.add(xd, yd, thr[lyr])
                        m.n, m.s = keep_n, keep_s
                if g0 is not None:
                    topk["base"][lyr].add(xb.float(), g0 + 1)
                    topk["rl"][lyr].add(yr.float(), g0 + 1)
                    if name == "Mrl" and s["n_prompt"] > 1:
                        pmean["base"][d, lyr] = xb[:s["n_prompt"] - 1].float().mean(0).cpu().numpy()
                        pmean["rl"][d, lyr] = yr[:s["n_prompt"] - 1].float().mean(0).cpu().numpy()

            for mk, fn in (("base", fb), ("rl", fr)):
                lg = taps[mk].run(fn, lambda: NH.forward(models[mk], x, logits=True)).logits[0, off:-1]
                tgt = x[0, off + 1:]
                for c in range(0, tgt.numel(), 1024):      # float32 cross-entropy in chunks, to bound memory
                    nll[name][mk][0] += float(torch.nn.functional.cross_entropy(lg[c:c + 1024].float(), tgt[c:c + 1024],
                                                                                reduction="sum"))
                nll[name][mk][1] += int(tgt.numel())
                del lg
            if g0 is not None:
                g0 += len(s["ids"])
            if d % 50 == 0:
                status(f"{name} {'counts' if counts and not moments else 'pass'} {d}/{len(seqs[name])}",
                       seconds=round(time.time() - t0, 1))
        return g0

    with torch.inference_mode():
        run_set("C", counts=False, moments=True)
        for lyr in range(L):
            m = mom["C"][lyr]
            mu = m.s["x"] / m.n
            sd = (m.s["xx"] / m.n - mu * mu).clamp_min(0).sqrt()
            thr[lyr] = (mu + 3 * sd, mu - 3 * sd)
        nll_c1 = {m: v[0] / v[1] for m, v in nll["C"].items()}
        g = run_set("Mrl", counts=True, moments=True, math_g0=0)
        g = run_set("Mbase", counts=True, moments=True, math_g0=g)
        assert g == mtok.size
        run_set("C", counts=True, moments=False)

    status("write")
    rec["nll"] = {s: {m: v[0] / v[1] for m, v in d.items()} for s, d in nll.items()}
    rec["nll"]["C_pass1"] = nll_c1
    # positive control: on its own solutions the RL model must predict better than the base model
    rec["pc_rl_better_on_Mrl"] = rec["nll"]["Mrl"]["rl"] < rec["nll"]["Mrl"]["base"]
    for sname in mom:
        arr = [m.arrays() for m in mom[sname]]
        np.savez_compressed(out / f"moments_{sname}.npz", **{k: np.stack([q[k] for q in arr]) for k in arr[0]})
    np.savez_compressed(out / "thresholds.npz", hi=np.stack([t[0].cpu().numpy() for t in thr]),
                        lo=np.stack([t[1].cpu().numpy() for t in thr]))
    tk = {}
    for m in topk:
        vi = [t.arrays() for t in topk[m]]
        tk[m] = {"a": np.stack([q[0] for q in vi]), "tok": np.stack([q[1] for q in vi])}
        np.savez_compressed(out / f"math_topk_{m}.npz", **tk[m])
        np.save(out / f"prompt_mean_{m}.npy", pmean[m])
    del models
    torch.cuda.empty_cache()

    # ---- selection and contexts ---------------------------------------------------------------------------
    if a.no_contexts:
        rec["complete"] = True
        status("done")
        print("RLN_MATH_OK", json.dumps(rec["nll"]), flush=True)
        return
    status("contexts")
    cnt = {k: sum(np.stack([m.f[k].cpu().numpy() for m in mom[s]]) for s in ("Mrl", "Mbase")).astype(np.float64)
           for k in ("x", "y", "xy")}
    sel = select(cnt["x"], cnt["y"], cnt["xy"])
    decode = NH.decoder(tok)
    with open(out / "contexts_math.jsonl", "w") as fh:
        for name, poles in sel.items():
            for (l, n, s) in poles:
                row = {"list": name, "pole": NH.pole_id(l, n, s),
                       "fx": cnt["x"][l, n, s], "fy": cnt["y"][l, n, s], "fxy": cnt["xy"][l, n, s]}
                for m in ("base", "rl"):
                    row[m] = [{"rank": r, "tok": int(t), "a": float(tk[m]["a"][l, n, s, r]) * (1 if s == 0 else -1),
                               **NH.context(mtok, moff, int(t), decode)}
                              for r, t in enumerate(tk[m]["tok"][l, n, s]) if t >= 0]
                fh.write(json.dumps(row) + "\n")
    uris = dict(x.split("=", 1) for x in a.topk.split(","))
    cache = {}

    def harvest_layer(name, l):
        if (name, l) not in cache:
            p = fetch(f"{uris[name].rstrip('/')}/topk/layer_{l:02d}.npz", f"topk/{name}/layer_{l:02d}.npz")
            z = np.load(p)
            cache[(name, l)] = {k: z[k] for k in ("tok", "a", "g", "u")}
        return cache[(name, l)]

    with open(out / "contexts_corpus.jsonl", "w") as fh:
        for name, spec in lists.items():
            for p in spec["poles"]:
                l, n, s = NH.parse_pole(p)
                row = {"list": name, "pole": p, "pair": spec["pair"]}
                for side, h in zip(("A", "B"), spec["pair"]):
                    row[side] = NH.pole_contexts(harvest_layer(h, l), n, s, ctok, corpus["doc_offsets"], decode)
                fh.write(json.dumps(row) + "\n")
    rec["n_selected"] = {k: len(v) for k, v in sel.items()}
    rec["complete"] = True
    status("done")
    print("RLN_MATH_OK", json.dumps(rec["nll"]), flush=True)


if __name__ == "__main__":
    main()
