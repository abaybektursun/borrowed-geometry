"""JMECH-6 stage 1 (Olmo-3 7B): do weights-only scores (with and without lens directions) name the heads that move the
source word, across categories? Spec: studies/jmech/e6/SPEC.md (frozen) with Amendments 1 and 2.
Built from studies/jmech/e2/run_e2.py (validated); the edge value swap, run_from and the partial forwards are unchanged.

  python run_e6.py --out OUT --stage repro   E2's eight countries and templates only: the G_repro run (stops there)
  python run_e6.py --out OUT --stage main    C1, C2, N1, N2, N3, N4 with all measurements
  --dry                                       tiny random Olmo-3-config model + random lens, real tokenizer
  --fail slot|qmask_plus|qmask_minus|arch|group   (dry) registered failing inputs: wrong head slot (G_self), query mask off
                                              by one (G_patch), value read from a normalised stream (G_arch), grouped
                                              value heads (G_arch config assertion)

Edge value swap: for a patched head H at layer L the eager attention function is wrapped; the head output at the masked
query positions (q > E, E = source position of the context) is recomputed from that layer's attention weights with the
value at E replaced by the donor's (text donor = the value the other word has at E in the same template; self donor =
own value, which must change nothing). Writes OUT/STATUS, weights_scores.npz (before any screen forward), arrays.npz,
meta.json, samples.json. Fails loud.
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items as ITEMS  # noqa: E402

MODEL = "allenai/Olmo-3-1025-7B"
MODEL_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_SHA = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
BOS = 100257
SPLIT_SEED = 20261112
N_RDIR, N_PAPER = 256, 2000
DONORS = ["text", "self"]
MAPS_K, COPY_K = 20, 5               # BASELINES.md
EXPECTED8 = ["France", "Germany", "Italy", "China", "Japan", "Brazil", "Spain", "Greece"]
TEXT14_RUN2 = 16.833171844482422
MAIN_CATS = ["C1", "C2", "N1", "N2", "N3", "N4"]
RANKINGS = ["fit", "id", "rot", "maps", "copy", "paper", "sgn", "fitatt", "shuf"]

X = SimpleNamespace()
PATCH, REC, CALLS = {}, {"on": False}, [0]
ARR, META, SAMPLES = {}, {"checks": {}, "timing": {}, "categories": {}}, {}


def status(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(os.path.join(X.out, "STATUS"), "a") as f:
        f.write(line + "\n")


def save():
    tmp = os.path.join(X.out, "arrays.tmp.npz")
    np.savez(tmp, **ARR)
    os.replace(tmp, os.path.join(X.out, "arrays.npz"))
    json.dump(META, open(os.path.join(X.out, "meta.json"), "w"), indent=1, ensure_ascii=False)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ model, attention wrapper, partial forward
def load(dry, device, fail):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    if dry:
        torch.manual_seed(0)
        cfg = AutoConfig.from_pretrained(MODEL, revision=MODEL_SHA)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 6
        cfg.num_attention_heads = cfg.num_key_value_heads = 4
        if fail == "group":
            cfg.num_key_value_heads = 2
        cfg.layer_types = cfg.layer_types[:6]
        cfg.initializer_range = 0.5          # so that the random model's answers differ between source words
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float()
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32,
                                                     attn_implementation="eager")
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.lm_head.weight.dtype == torch.float32
    return tok, model, {l: J.to(device) for l, J in lens.items()}


def install_wrapper():
    from transformers.models.olmo3 import modeling_olmo3 as mo
    orig = mo.eager_attention_forward

    def wrapped(module, query, key, value, attention_mask, **kw):
        out, w = orig(module, query, key, value, attention_mask, **kw)   # out [B, T, nH, hd]; w [B, nH, T, T]
        CALLS[0] += 1
        l, E = module.layer_idx, X.E
        if REC["on"]:
            REC["v"][l] = value[:, :, E].clone()                          # [B, nH, hd] value at the source token
            REC["w"][l] = w[:, :, :, E].clone()                           # [B, nH, T] attention of each query to E
            if REC.get("full"):
                REC["V"][l], REC["W"][l] = value.clone(), w.clone()
        p = PATCH.get(l)
        if p is not None:
            M, Vd, Q, shift = p                                           # M [B, nH] bool, Vd [B, nH, hd], Q [T] bool
            vr = value.clone()
            vr[:, :, E] = torch.where(M[:, :, None], Vd, value[:, :, E])
            new = torch.matmul(w, vr).transpose(1, 2)
            if shift:                                                     # registered failing input of G_self
                new, M = new.roll(shift, 2), M.roll(shift, 1)
            out = torch.where(Q[None, :, None, None] & M[:, None, :, None], new, out)
        return out, w

    mo.eager_attention_forward = wrapped


class Skip(torch.nn.Module):
    def forward(self, hidden_states, *a, **k):
        return hidden_states


def run_from(start, h0):
    layers = X.model.model.layers
    if start:
        X.model.model.layers = torch.nn.ModuleList([X.skip] * start + list(layers)[start:])
    lg = X.model(inputs_embeds=h0, use_cache=False, logits_to_keep=1).logits[:, -1]
    X.model.model.layers = layers
    return lg


def forward_ids(ids):
    return X.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]


def lensvec(tids, l):
    return X.WU[tids] @ X.lens[l]


def qmask(T):
    p = torch.arange(T, device=X.dev)
    return {"qmask_plus": p > X.E + 1, "qmask_minus": p >= X.E}.get(X.fail, p > X.E)


# ------------------------------------------------------------------ batched patched forwards
def run_rows(C, S, T, A, M, K, start, label=""):
    """Rows (s, t, context a, head mask M [nL, nH], donor kind K, start layer). Every row starts from the clean residual
    of prompt (s, a) at its start layer. Returns logits at C.ans_ids [R, nT], top-5 ids and probs [R, 5]."""
    R, nT = len(S), len(C.ans_ids)
    lo, ti, tp = np.zeros((R, nT), np.float32), np.zeros((R, 5), np.int32), np.zeros((R, 5), np.float32)
    AI = torch.tensor(C.ans_ids, device=X.dev)
    t0 = last = time.time()
    done = 0
    for a in sorted(set(A.tolist())):
        X.E = C.E[a]
        Q = qmask(C.T[a])
        for st in sorted(set(start[A == a].tolist())):
            idx = np.where((A == a) & (start == st))[0]
            for i in range(0, len(idx), X.bs):
                ii = idx[i:i + X.bs]
                s_, t_, k_ = (torch.from_numpy(v[ii]).long().to(X.dev) for v in (S, T, K))
                Mb = M[torch.from_numpy(ii)].to(X.dev)
                PATCH.clear()
                for l in range(st, X.nL):
                    Ml = Mb[:, l]
                    if Ml.any():
                        V = C.VE[a][:, l]                                  # [nS, nH, hd] values at E, template a
                        Vd = torch.where((k_ == 0)[:, None, None], V[t_], V[s_])
                        PATCH[l] = (Ml, Vd, Q, X.shift)
                lg = run_from(st, C.hin[a][s_, st])
                PATCH.clear()
                lo[ii] = lg[:, AI].cpu().numpy()
                top = lg.softmax(-1).topk(5, -1)
                ti[ii], tp[ii] = top.indices.cpu().numpy(), top.values.cpu().numpy()
                done += len(ii)
                if time.time() - last > 60:
                    status(f"  {label}: {done}/{R} rows, {done / (time.time() - t0):.0f} rows/s")
                    last = time.time()
    return lo, ti, tp


def rows_for(items, Ms, kinds, starts):
    nC, nI = Ms.shape[0], len(items)
    return (np.tile(items[:, 0], nC), np.tile(items[:, 1], nC), np.tile(items[:, 2], nC),
            Ms.repeat_interleave(nI, 0), np.repeat(np.asarray(kinds), nI), np.repeat(np.asarray(starts), nI))


def start_of(Ms):
    return [int(m.any(1).nonzero()[0, 0]) for m in Ms]


def set_mask(heads):
    Ms = torch.zeros(X.nL, X.nH, dtype=torch.bool)
    for h in heads:
        Ms[h // X.nH, h % X.nH] = True
    return Ms


def onehot(heads):
    return torch.stack([set_mask([h]) for h in heads])


def layer_matched(rng, Ms):
    out = torch.zeros_like(Ms)
    for l in range(X.nL):
        n = int(Ms[l].sum())
        if n:
            out[l, torch.from_numpy(rng.choice(X.nH, n, replace=False))] = True
    return out


def run_configs(C, items, confs, label):
    Ms = torch.stack([m for _, m, _ in confs])
    kinds = [DONORS.index(k) for _, _, k in confs]
    r = run_rows(C, *rows_for(items, Ms, kinds, start_of(Ms)), label=label)
    nC, nI = len(confs), len(items)
    return [x.reshape(nC, nI, *x.shape[1:]) for x in r] + [Ms.numpy()]


def topk_sets(score, ks):
    order = np.argsort(-score.ravel(), kind="stable")
    return order, {k: set_mask(order[:k].tolist()) for k in ks}


# ------------------------------------------------------------------ term bookkeeping (mirrors analyze.py)
def in_off_means(lo, items, C):
    s, t, a = items.T
    delta = lo - C.clean[s, a]
    at, as_ = C.answer[t], C.answer[s]
    ar = np.arange(len(s))[:, None]
    m = delta[..., ar, at] - delta[..., ar, as_]
    ok = C.valid[s, a][:, None] & C.valid[s] & C.valid[t] & (at != as_)
    eye = np.arange(m.shape[-1])[None, :] == a[:, None]
    inm = ok & eye
    assert inm.sum() > 0
    return (m * inm).sum((-1, -2)) / inm.sum()


# ------------------------------------------------------------------ categories
def good_answer(top1_id, accepted):
    """JMECH-1 prefix rule: the decoded clean top-1 is >= 2 characters and a prefix of an accepted answer; a single
    character counts only if it equals an accepted answer exactly (needed for digit answers; no E2 answer is one character)."""
    s = X.tok.decode([top1_id]).strip().lower()
    return (len(s) >= 2 and any(x.lower().startswith(s) for x in accepted)) or any(x.lower() == s for x in accepted)


def setup_category(key, spec_name):
    spec = ITEMS.CATS[spec_name]
    rels = list(spec["templates"])
    tpl = spec["templates"]
    Es, keeps = [], []
    for r in rels:
        E, keep, _ = ITEMS.layout(X.tok, BOS, tpl[r], spec["words"])
        Es.append(E)
        keeps.append(keep)
    names = [w for w in spec["words"] if all(w in k for k in keeps)]
    nA, nCtx = len(names), len(rels)
    C = SimpleNamespace(key=key, spec_name=spec_name, rels=rels, templates=tpl, names_all=names, T=[], tokens=[], E=Es,
                        kind=spec["kind"])
    ids_all = [torch.tensor([keeps[a][w] for w in names], device=X.dev) for a in range(nCtx)]
    src = ids_all[0][:, Es[0]]
    for a in range(nCtx):
        assert (ids_all[a][:, Es[a]] == src).all(), (key, rels[a])
        C.T.append(ids_all[a].shape[1])
        C.tokens.append([X.tok.decode([i]) if j != Es[a] else "{source}" for j, i in enumerate(ids_all[a][0].tolist())])
    logits, hin, attnE, VE, rms = [], [], [], [], []
    for a in range(nCtx):
        X.E = Es[a]
        hrec, hooks = {}, []
        for l in range(X.nL):
            def pre(m, args, kwargs, l=l):
                hrec[l] = (args[0] if args else kwargs["hidden_states"]).detach().clone()
            hooks.append(X.blocks[l].register_forward_pre_hook(pre, with_kwargs=True))
        nrm = {}
        hooks.append(X.model.model.norm.register_forward_pre_hook(
            lambda m, i: nrm.__setitem__("x", i[0][:, -1].clone())))
        REC.update(on=True, v={}, w={}, full=False)
        lg = forward_ids(ids_all[a])
        REC["on"] = False
        for h in hooks:
            h.remove()
        logits.append(lg)
        hin.append(torch.stack([hrec[l] for l in range(X.nL)], 1))           # [nA, nL, T, d] block inputs
        attnE.append(torch.stack([REC["w"][l] for l in range(X.nL)], 1))     # [nA, nL, nH, T]
        VE.append(torch.stack([REC["v"][l] for l in range(X.nL)], 1))        # [nA, nL, nH, hd]
        rms.append(nrm["x"].pow(2).mean(-1).sqrt())                           # [nA] final-layer residual RMS, last token
    valid = np.zeros((nA, nCtx), bool)
    top1 = np.zeros((nA, nCtx), np.int64)
    C.clean_top5 = {}
    for ai in range(nCtx):
        top = logits[ai].softmax(-1).topk(5, -1)
        for e in range(nA):
            t1 = top.indices[e, 0].item()
            valid[e, ai], top1[e, ai] = (True if X.dry else good_answer(t1, spec["words"][names[e]][ai])), t1
            C.clean_top5[(e, ai)] = [[X.tok.decode([j]), round(p, 4)] for j, p in
                                     zip(top.indices[e].tolist(), top.values[e].tolist())]
    C.ans_ids = sorted(set(top1.ravel().tolist()))
    aidx = {t: i for i, t in enumerate(C.ans_ids)}
    AI = torch.tensor(C.ans_ids, device=X.dev)
    C.valid_all, C.answer_all = valid, np.vectorize(aidx.get)(top1)
    C.clean_all = np.stack([logits[ai][:, AI].cpu().numpy() for ai in range(nCtx)], 1)   # [nA, nCtx, nT]
    allv = [e for e in range(nA) if valid[e].all()]
    C.n_valid_all = len(allv)
    C.per_class_valid = None
    if spec["classes"]:
        cls = {e: ITEMS.class_of(spec_name, names[e]) for e in allv}
        per = [[e for e in allv if cls[e] == c] for c in range(2)]
        C.per_class_valid = [len(p) for p in per]
        n = min(spec["n_per_class"], *C.per_class_valid)
        sel = sorted(per[0][:n] + per[1][:n])
    else:
        sel = allv[:spec["n_sel"]]
    status(f"[{key}] candidates={nA} valid on all {nCtx} contexts={len(allv)} per_class={C.per_class_valid} "
           f"selected={[names[e] for e in sel]} answer tokens={len(C.ans_ids)}")
    if spec_name == "E2" and not X.dry:
        assert [names[e] for e in sel] == EXPECTED8, [names[e] for e in sel]
    C.sel, C.names = sel, [names[e] for e in sel]
    C.ok_run = len(allv) >= 8 and len(sel) >= 2
    if not C.ok_run:
        return C
    st = torch.tensor(sel, device=X.dev)
    C.src = [int(src[e]) for e in sel]
    C.ids = [x[st] for x in ids_all]
    C.hin = [x[st] for x in hin]
    C.attnE = [x[st] for x in attnE]
    C.VE = [x[st] for x in VE]
    C.rms_ref = float(torch.stack([r[st] for r in rms]).mean())
    C.clean, C.valid, C.answer = C.clean_all[sel], valid[sel], C.answer_all[sel]
    C.ans_tok = np.array(C.ans_ids)[C.answer]                                 # [nS, nCtx] answer token ids
    nS = len(sel)
    # pairs whose answers differ in at least one context (all pairs for the entity categories)
    pairs = [(i, j) for i, j in itertools.combinations(range(nS), 2) if (C.answer[i] != C.answer[j]).any()]
    C.pairs_all = pairs
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(pairs))
    nd = len(pairs) // 2
    C.pairs_disc = [pairs[i] for i in sorted(perm[:nd])]
    C.pairs_held = [pairs[i] for i in sorted(perm[nd:])]
    mk = lambda pp: np.array([(s, t, a) for i, j in pp for s, t in ((i, j), (j, i)) for a in range(nCtx)])
    C.disc, C.held = mk(C.pairs_disc), mk(C.pairs_held)
    # attention to the source token (clean pass): mean over later queries, and the last token
    al, ll = [], []
    for a in range(nCtx):
        w = C.attnE[a]                                                        # [nS, nL, nH, T]
        al.append(w[..., C.E[a] + 1:].mean(-1).mean(0))
        ll.append(w[..., -1].mean(0))
    C.att_later = torch.stack(al).mean(0).cpu().numpy()
    C.att_last = torch.stack(ll).mean(0).cpu().numpy()
    return C


def describe(C):
    d = {"kind": C.kind, "spec_name": C.spec_name, "rels": C.rels, "templates": C.templates, "E": C.E, "T": C.T,
         "candidates": C.names_all, "selected": C.names, "sel_idx": C.sel, "n_valid_all": C.n_valid_all,
         "per_class_valid": C.per_class_valid, "answer_ids": C.ans_ids,
         "answer_tokens": [X.tok.decode([t]) for t in C.ans_ids], "prompt_tokens": C.tokens,
         "clean_top5": {f"{C.names_all[e]}|{C.rels[a]}": v for (e, a), v in C.clean_top5.items()},
         "ok_run": C.ok_run}
    if C.ok_run:
        d.update({"pairs_disc": C.pairs_disc, "pairs_held": C.pairs_held, "n_pairs": len(C.pairs_all),
                  "rms_ref": C.rms_ref, "source_token_ids": C.src})
    return d


def store_basics(C):
    k = C.key
    for name in ["clean_all", "valid_all", "answer_all"]:
        ARR[f"{k}_{name}"] = getattr(C, name)
    META["categories"][k] = describe(C)
    if C.ok_run:
        for name in ["disc", "held", "att_later", "att_last"]:
            ARR[f"{k}_{name}"] = getattr(C, name)


# ------------------------------------------------------------------ weights-only scores
def cat_inputs(C):
    """Per-category tensors for the scores: pair indices, answer-embedding differences for the signed score."""
    d = SimpleNamespace()
    pr = C.pairs_all
    d.si = torch.tensor([s for s, _ in pr], device=X.dev)
    d.ti = torch.tensor([t for _, t in pr], device=X.dev)
    d.src = torch.tensor(C.src, device=X.dev)
    nCtx = len(C.rels)
    A = torch.tensor(C.ans_tok, device=X.dev)                                  # [nS, nCtx]
    D, n = torch.zeros(len(pr), X.d, device=X.dev), 0
    for a in range(nCtx):
        diff = (A[d.ti, a] != A[d.si, a])
        D += diff[:, None] * (X.WU[A[d.ti, a]] - X.WU[A[d.si, a]])
        n += int(diff.sum())
    assert n > 0
    d.D, d.n_terms, d.A = D, n, A
    d.rms = C.rms_ref
    g = torch.Generator(device=X.dev).manual_seed(SPLIT_SEED + 5)             # shuffled-pair null: random vocabulary tokens
    d.shuf_si = torch.randint(0, 100256, (len(pr),), generator=g, device=X.dev)
    d.shuf_ti = torch.randint(0, 100256, (len(pr),), generator=g, device=X.dev)
    b0 = X.blocks[0]
    E0 = X.model.model.embed_tokens.weight[d.src]
    d.x_emb = E0                                                              # layer-0 heads read the embedding
    d.x_mlp0 = E0 + b0.post_feedforward_layernorm(b0.mlp(E0))                 # E + MLP0(E), BASELINES.md
    return d


unit = lambda x: x / x.norm(dim=-1, keepdim=True)


def head_scores(d, L, WVh, WOh, gpost, Rdir, Q):
    """All weights-only scores of one head (WVh [hd, d] rows of v_proj, WOh [d, hd] columns of o_proj) for one category."""
    lam = max(L - 1, 0)
    ov = lambda Z: ((Z @ WVh.T) @ WOh.T) * gpost
    med = ov(Rdir).norm(dim=-1).median()
    Vf = lensvec(d.src, lam)
    Vs = lensvec(torch.cat([d.shuf_si, d.shuf_ti]), lam)
    ns = len(d.shuf_si)
    U = {"fit": unit(Vf[d.ti] - Vf[d.si]), "id": unit(X.WU[d.src][d.ti] - X.WU[d.src][d.si]),
         "rot": unit((Vf[d.ti] - Vf[d.si]) @ Q.T), "shuf": unit(Vs[ns:] - Vs[:ns])}
    out = {k: float((ov(u).norm(dim=-1) / med).mean()) for k, u in U.items()}
    gf = X.model.model.norm.weight
    out["sgn"] = float(((ov(U["fit"]) * gf / d.rms) * d.D).sum() / d.n_terms)  # final norm frozen at the reference RMS
    x = d.x_emb if L == 0 else d.x_mlp0
    o = ov(x)                                                                 # [nS, d]
    for name, vec, k in (("maps", o, MAPS_K), ("copy", X.model.model.norm(o), COPY_K)):
        lg = vec @ X.WU.T                                                     # [nS, V]
        ranks = torch.stack([1 + (lg > lg.gather(1, d.A[:, a:a + 1])).sum(1) for a in range(d.A.shape[1])])  # [nCtx, nS]
        frac = float((ranks <= k).float().mean())
        out[name + "_frac"] = frac
        out[name] = frac - 1e-3 * float(ranks.float().log10().mean())          # tie-break: mean log10 rank
    return out


def weights_scores(Cs):
    g = torch.Generator(device=X.dev).manual_seed(SPLIT_SEED)
    Rdir = unit(torch.randn(N_RDIR, X.d, generator=g, device=X.dev))
    R2 = unit(torch.randn(N_PAPER, X.d, generator=g, device=X.dev))
    Q, _ = torch.linalg.qr(torch.randn(X.d, X.d, generator=g, device=X.dev))
    paper_ids = torch.randint(0, min(100256, X.WU.shape[0]), (N_PAPER,), generator=g, device=X.dev)
    D = {C.key: cat_inputs(C) for C in Cs}
    names = ["fit", "id", "rot", "shuf", "sgn", "maps", "copy", "maps_frac", "copy_frac"]
    sc = {f"{C.key}_{n}": np.zeros((X.nL, X.nH), np.float32) for C in Cs for n in names}
    pp = {k: np.zeros((X.nL, X.nH), np.float32) for k in ["gain", "lp"]}
    ar = torch.arange(N_PAPER, device=X.dev)
    for L in range(X.nL):
        lam = max(L - 1, 0)
        b = X.blocks[L]
        gpost, WV, WO = b.post_attention_layernorm.weight, b.self_attn.v_proj.weight, b.self_attn.o_proj.weight
        Vp = unit(lensvec(paper_ids, lam))
        for H in range(X.nH):
            sl = slice(H * X.hd, (H + 1) * X.hd)
            for C in Cs:
                for n, v in head_scores(D[C.key], L, WV[sl], WO[:, sl], gpost, Rdir, Q).items():
                    sc[f"{C.key}_{n}"][L, H] = v
            ov = lambda Z: ((Z @ WV[sl].T) @ WO[:, sl].T) * gpost
            Xv, Xr = ov(Vp), ov(R2)
            pp["gain"][L, H] = float(Xv.norm(dim=-1).mean() / Xr.norm(dim=-1).mean())
            mrr = []
            for Z, base in ((Xv, Vp), (Xr, R2)):
                Cm = unit(Z) @ base.T
                rank = 1 + (Cm > Cm[ar, ar][:, None]).sum(1)
                mrr.append(float((1.0 / rank.float()).mean()))
            pp["lp"][L, H] = mrr[0] - mrr[1]
    # paper broadcast criterion, layers at 38-92% of depth only (rank among those heads; the rest cannot be selected)
    band = np.array([0.38 <= L / X.nL <= 0.92 for L in range(X.nL)])[:, None] & np.ones((1, X.nH), bool)
    def rk(x):
        v = np.where(band, x, -np.inf).ravel()
        r = np.argsort(np.argsort(-v)).reshape(x.shape)
        return r
    sc["paper"] = np.where(band, -np.maximum(rk(pp["gain"]), rk(pp["lp"])), -1e9).astype(np.float32)
    sc["paper_gain"], sc["paper_lp"], sc["paper_band"] = pp["gain"], pp["lp"], band
    return sc, D, (Rdir, Q)


def shuffle_check(Cs, D, Rdir, Q):
    """Every score must change when the weights of the scored head are shuffled (a score that ignores the head is a bug)."""
    g = torch.Generator(device=X.dev).manual_seed(11)
    res = []
    for L, H in [(0, 0), (X.nL // 2, 1), (X.nL - 1, X.nH - 1)]:
        b = X.blocks[L]
        sl = slice(H * X.hd, (H + 1) * X.hd)
        WV, WO, gp = b.self_attn.v_proj.weight[sl], b.self_attn.o_proj.weight[:, sl], b.post_attention_layernorm.weight
        for C in Cs[:2]:
            a = head_scores(D[C.key], L, WV, WO, gp, Rdir, Q)
            pv = WV.flatten()[torch.randperm(WV.numel(), generator=g, device=X.dev)].view_as(WV)
            po = WO.flatten()[torch.randperm(WO.numel(), generator=g, device=X.dev)].view_as(WO)
            bs = head_scores(D[C.key], L, pv, po, gp, Rdir, Q)
            for n in ["fit", "id", "rot", "shuf", "sgn", "maps", "copy"]:
                res.append({"cat": C.key, "layer": L, "head": H, "score": n, "orig": a[n], "shuffled": bs[n],
                            "changed": a[n] != bs[n]})
    bad = [r for r in res if not r["changed"]]
    META["checks"]["score_shuffle"] = {"n": len(res), "unchanged": bad}
    status(f"check: {len(res)} head scores recomputed with the head's weights shuffled; unchanged: {len(bad)}")
    assert not bad, bad


# ------------------------------------------------------------------ checks
def arch_check(C):
    """G_arch on real prompts: per-head pieces from the weights (value from v_proj of the raw block input, attention
    weights of the same forward, W_O slice per head) summed over heads vs the attention block's output; recorded
    value tensor vs v_proj(block input)."""
    cfg = X.model.config
    nkv = cfg.num_key_value_heads
    META["arch"] = {"num_attention_heads": X.nH, "num_key_value_heads": nkv, "value_heads_per_group": X.nH // nkv}
    assert nkv == X.nH, f"value-head grouping {X.nH // nkv} != 1; this adapter supports one value head per query head"
    X.E = C.E[0]
    hrec, orec, hooks = {}, {}, []
    for l in range(X.nL):
        b = X.blocks[l]
        hooks.append(b.register_forward_pre_hook(
            lambda m, a, k, l=l: hrec.__setitem__(l, (a[0] if a else k["hidden_states"]).clone()), with_kwargs=True))
        hooks.append(b.self_attn.o_proj.register_forward_hook(lambda m, i, o, l=l: orec.__setitem__(l, o.clone())))
    REC.update(on=True, full=True, v={}, w={}, V={}, W={})
    forward_ids(C.ids[0])
    REC.update(on=False, full=False)
    for h in hooks:
        h.remove()
    worst_sum, worst_val = 0.0, 0.0
    for l in range(X.nL):
        b = X.blocks[l]
        h = hrec[l]
        if X.fail == "arch":                                                  # registered failing input: pre-norm adapter
            h = h / h.pow(2).mean(-1, keepdim=True).sqrt()
        B, T, _ = h.shape
        v = (h @ b.self_attn.v_proj.weight.T).view(B, T, X.nH, X.hd).transpose(1, 2)
        z = torch.matmul(REC["W"][l], v)                                      # [B, nH, T, hd]
        pieces = torch.einsum("bhtd,ehd->bhte", z, b.self_attn.o_proj.weight.view(X.d, X.nH, X.hd))
        tot = pieces.sum(1)
        worst_sum = max(worst_sum, float((tot - orec[l]).abs().max() / orec[l].abs().max()))
        worst_val = max(worst_val, float((v - REC["V"][l]).abs().max() / REC["V"][l].abs().max()))
    REC["V"], REC["W"] = {}, {}
    META["checks"]["G_arch"] = {"pieces_vs_block_output_max_rel": worst_sum, "value_vs_vproj_max_rel": worst_val,
                                "prompts": f"{C.key} template {C.rels[0]}, {len(C.names)} real prompts"}
    status(f"G_arch: per-head pieces vs attention block output max rel err {worst_sum:.2e}; "
           f"value tensor vs v_proj(block input) {worst_val:.2e}")
    if X.fail == "none":
        assert worst_sum < 1e-4 and worst_val < 1e-4, (worst_sum, worst_val)


def check_layer_skip(C):
    AI = torch.tensor(C.ans_ids, device=X.dev)
    X.E = C.E[0]
    full = forward_ids(C.ids[0])
    worst, calls = 0.0, {}
    for L in sorted({0, 1, X.nL // 2, X.nL - 1}):
        c0 = CALLS[0]
        lg = run_from(L, C.hin[0][:, L])
        calls[L] = CALLS[0] - c0
        assert calls[L] == X.nL - L, calls
        worst = max(worst, float((lg - full).abs().max()))
    assert np.allclose(C.clean[:, 0], full[:, AI].cpu().numpy(), atol=1e-3)
    META["checks"]["layer_skip_max_abs_logit_diff"] = worst
    status(f"check: forward from a cached block input vs full forward, max |logit diff| = {worst:.2e}")
    assert worst < 1e-3, worst


def route2(C, items, L, H):
    """Route (ii): pass 1 patches v_proj at (E, H) with the donor and records head H's o_proj input at layer L;
    pass 2 is a clean forward with that slice substituted at q > E."""
    attn, sl = X.blocks[L].self_attn, slice(H * X.hd, (H + 1) * X.hd)
    s, t, a = items.T
    assert len(set(a.tolist())) == 1
    X.E = E = C.E[a[0]]
    ids = C.ids[a[0]][torch.from_numpy(s).to(X.dev)]
    donor = C.VE[a[0]][torch.from_numpy(t).to(X.dev), L, H]
    rec = {}

    def vhook(m, i, o):
        o = o.clone()
        o[:, E, sl] = donor
        return o

    h1 = attn.v_proj.register_forward_hook(vhook)
    h2 = attn.o_proj.register_forward_pre_hook(lambda m, i: rec.__setitem__("z", i[0][:, :, sl].clone()))
    forward_ids(ids)
    h1.remove()
    h2.remove()

    def sub(m, i):
        z = i[0].clone()
        z[:, E + 1:, sl] = rec["z"][:, E + 1:]
        return (z,)

    h3 = attn.o_proj.register_forward_pre_hook(sub)
    lg = forward_ids(ids)
    h3.remove()
    return lg[:, torch.tensor(C.ans_ids, device=X.dev)].cpu().numpy()


def patch_check(C, order, m_in):
    """G_patch: route (i) vs route (ii) on 8 heads chosen by a fixed seed: 4 from the screen's top 20 among those with
    in-context effect > 0.1 logits (all of them if fewer), the rest random from all heads; fresh forward on held items."""
    rng = np.random.default_rng([SPLIT_SEED, 9])
    top = [int(h) for h in order[:20] if m_in[h] > 0.1]
    pick = [int(h) for h in rng.permutation(top)[:4]] if top else []
    while len(pick) < 8:
        h = int(rng.integers(X.nL * X.nH))
        if h not in pick:
            pick.append(h)
    res = []
    for h in pick:
        L, H = h // X.nH, h % X.nH
        worst, eff = 0.0, 0.0
        for a in range(len(C.rels)):
            it = C.held[C.held[:, 2] == a]
            r1 = run_rows(C, *rows_for(it, onehot([h]), [0], [L]))[0]
            r2 = route2(C, it, L, H)
            worst = max(worst, float(np.abs(r1 - r2).max()))
            eff = max(eff, float(np.abs(r1 - C.clean[it[:, 0], a]).max()))
        res.append({"layer": L, "head": H, "screen_in_effect": float(m_in[h]), "max_abs_diff_route_i_vs_ii": worst,
                    "max_abs_change_vs_clean": eff})
    META["checks"][f"{C.key}_G_patch"] = {"heads": res, "n_screen_effect_above_0.1": int(sum(r["screen_in_effect"] > 0.1 for r in res))}
    status(f"[{C.key}] G_patch: " + " ".join(f"({r['layer']},{r['head']}):{r['max_abs_diff_route_i_vs_ii']:.1e}" for r in res))
    X.E = C.E[0]


# ------------------------------------------------------------------ experiment parts
def screen(C):
    """Every head alone, text donor, discovery items."""
    nI, nT, nHT = len(C.disc), len(C.ans_ids), X.nL * X.nH
    lo = np.zeros((nHT, nI, nT), np.float32)
    ti, tp = np.zeros((nHT, nI, 5), np.int32), np.zeros((nHT, nI, 5), np.float32)
    t0 = time.time()
    for L in range(X.nL):
        heads = list(range(L * X.nH, (L + 1) * X.nH))
        r = run_rows(C, *rows_for(C.disc, onehot(heads), [0] * X.nH, [L] * X.nH), label=f"[{C.key}] screen L{L}")
        lo[heads], ti[heads], tp[heads] = (x.reshape(X.nH, nI, *x.shape[1:]) for x in r)
        status(f"[{C.key}] screen layer {L} done ({time.time() - t0:.0f} s)")
    ARR[f"{C.key}_screen"], ARR[f"{C.key}_screen_top5i"], ARR[f"{C.key}_screen_top5p"] = lo, ti, tp
    META["timing"][f"{C.key}_screen_s"] = time.time() - t0
    return in_off_means(lo, C.disc, C)


def bank(C, items, ti, tp, label, note):
    s, t, a = items.T
    tgt = np.array(C.ans_ids)[C.answer[t, a]]
    flip = ti[:, 0] == tgt
    ok = C.valid[s, a] & C.valid[t, a] & (C.answer[t, a] != C.answer[s, a])
    out = {}
    for name, cand in (("flipped", flip & ok), ("unflipped", ~flip & ok)):
        idx = np.where(cand)[0]
        if len(idx) == 0:
            out[name] = "none"
            continue
        i = int(idx[0])
        out[name] = {"prompt": C.templates[C.rels[a[i]]].format(w=C.names[s[i]]), "source": C.names[s[i]],
                     "donor": C.names[t[i]], "context": C.rels[a[i]],
                     "source_answer": X.tok.decode([C.ans_ids[C.answer[s[i], a[i]]]]),
                     "donor_answer": X.tok.decode([C.ans_ids[C.answer[t[i], a[i]]]]),
                     "clean_top5": C.clean_top5[(C.sel[s[i]], int(a[i]))],
                     "patched_top5": [[X.tok.decode([int(j)]), round(float(p), 4)] for j, p in zip(ti[i], tp[i])]}
    out["n_flipped"], out["n_items"], out["what"] = int((flip & ok).sum()), int(ok.sum()), note
    SAMPLES[label] = out


def build_confs(C, rank_scores, order, top, stage, top_c1, other_fit):
    """Joint-patch configurations on held-out items. rank_scores: name -> [nL, nH] score."""
    K, rs = X.K, np.random.default_rng
    ALL = torch.ones(X.nL, X.nH, dtype=torch.bool)
    confs = [("all", ALL, "text"), ("gself_all", ALL, "self")]
    g1 = np.random.default_rng([SPLIT_SEED, 7])
    confs += [(f"gself_L{L}", set_mask([L * X.nH + int(g1.integers(X.nH))]), "self") for L in range(X.nL)]
    confs += [(f"top{k}", top[k], "text") for k in K]
    rtop = {}
    for n, sc in rank_scores.items():
        rtop[n] = topk_sets(sc, K)[1]
        confs += [(f"w_{n}{k}", rtop[n][k], "text") for k in K]
    if stage == "repro":
        return confs
    confs += [(f"single{i}", set_mask([int(h)]), "text") for i, h in enumerate(order[:max(K)])]
    for k in K:
        confs += [(f"rand{k}_{i}", layer_matched(rs([SPLIT_SEED, 1, k, i]), top[k]), "text") for i in range(X.n_rand)]
    for k in X.k_fit_rand:
        confs += [(f"randw_fit{k}_{i}", layer_matched(rs([SPLIT_SEED, 2, k, i]), rtop["fit"][k]), "text")
                  for i in range(X.n_rand)]
    for k in X.k_neg:
        confs += [(f"w_sgnneg{k}", topk_sets(-rank_scores["sgn"], [k])[1][k], "text")]
    if top_c1 is not None:
        confs += [(f"c1top{X.kc1}", top_c1, "text")]
        confs += [(f"randc1_{i}", layer_matched(rs([SPLIT_SEED, 3, i]), top_c1), "text") for i in range(X.n_rand)]
    for k in X.k_cross:
        for A, sc in other_fit.items():
            confs += [(f"xfit{k}_{A}", topk_sets(sc, [k])[1][k], "text")]
    return confs


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True, choices=["repro", "main"])
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--cats", default=",".join(MAIN_CATS))
    ap.add_argument("--fail", default="none", choices=["none", "slot", "qmask_plus", "qmask_minus", "arch", "group"])
    a = ap.parse_args()
    assert a.fail == "none" or a.dry
    os.makedirs(a.out, exist_ok=True)
    torch.set_grad_enabled(False)
    X.out, X.dry, X.bs, X.fail = a.out, a.dry, a.bs, a.fail
    X.shift = 1 if a.fail == "slot" else 0
    X.dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    X.tok, X.model, X.lens = load(a.dry, X.dev, a.fail)
    install_wrapper()
    X.skip = Skip()
    X.blocks, X.WU = X.model.model.layers, X.model.lm_head.weight
    cfg = X.model.config
    X.nL, X.nH, X.d = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size
    X.hd = X.d // X.nH
    X.E = 3
    if a.dry:
        X.K, X.kmain, X.kc1, X.k_fit_rand, X.k_neg, X.k_cross, X.n_rand = [1, 2, 4, 8], 8, 4, [2, 4, 8], [4, 8], [4, 8], 6
    else:
        X.K, X.kmain, X.kc1, X.k_fit_rand, X.k_neg, X.k_cross, X.n_rand = [1, 2, 4, 8, 16, 32], 32, 8, [4, 8, 32], [8, 32], [8, 32], 100
    assert len(X.lens) == X.nL - 1
    import transformers
    META.update({"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
                 "fail": a.fail, "stage": a.stage, "dtype": "float32", "attn_implementation": "eager", "bos": BOS,
                 "nL": X.nL, "nH": X.nH, "head_dim": X.hd, "K": X.K, "kmain": X.kmain, "kc1": X.kc1,
                 "k_fit_rand": X.k_fit_rand, "k_cross": X.k_cross, "k_neg": X.k_neg, "n_rand": X.n_rand,
                 "split_seed": SPLIT_SEED, "maps_k": MAPS_K, "copy_k": COPY_K, "rankings": RANKINGS,
                 "text14_run2": TEXT14_RUN2, "torch": torch.__version__, "transformers": transformers.__version__,
                 "gpu": torch.cuda.get_device_name(0) if X.dev == "cuda" else "cpu"})
    status(f"loaded stage={a.stage} dry={a.dry} fail={a.fail} device={X.dev} nL={X.nL} nH={X.nH} ({time.time() - t_start:.0f} s)")

    # ---------------- clean passes, validity, selection for every category (no patched forward yet)
    if a.stage == "repro":
        Cs = [setup_category("E2", "E2")]
        tx = []
        C = Cs[0]
        n = len(C.names_all)
        for s in range(n):
            for t in range(n):
                for A in range(len(C.rels)):
                    va, an, cl = C.valid_all, C.answer_all, C.clean_all
                    if s != t and va[s, A] and va[t, A] and an[s, A] != an[t, A]:
                        tx.append((cl[t, A, an[t, A]] - cl[t, A, an[s, A]]) - (cl[s, A, an[t, A]] - cl[s, A, an[s, A]]))
        text14 = float(np.mean(tx))
        META["checks"]["G_repro_text14"] = {"text_in_mean": text14, "n_terms": len(tx), "run2": TEXT14_RUN2}
        status(f"G_repro text: text-replacement in-context mean on the 14 JMECH-1 countries = {text14:.4f} over {len(tx)} terms "
               f"(run2 {TEXT14_RUN2:.4f}, {100 * (text14 / TEXT14_RUN2 - 1):+.3f}%)")
        if not a.dry:
            assert abs(text14 - TEXT14_RUN2) <= 0.01 * TEXT14_RUN2, text14
    else:
        Cs, n2 = [], {}
        for key in a.cats.split(","):
            if key == "N2":
                v = {sn: setup_category("N2", sn) for sn in ["N2w", "N2d"]}
                pick = "N2d" if v["N2d"].n_valid_all > v["N2w"].n_valid_all else "N2w"
                n2 = {sn: v[sn].n_valid_all for sn in v}
                status(f"[N2] valid on all contexts: {n2}; variant chosen: {pick}")
                C = v[pick]
                META["n2_variants_n_valid"] = n2
                del v
            else:
                C = setup_category(key, key)
            Cs.append(C)
    for C in Cs:
        store_basics(C)
    run = [C for C in Cs if C.ok_run]
    for C in Cs:
        if not C.ok_run:
            status(f"[{C.key}] DOES NOT COUNT: {C.n_valid_all} valid source words (< 8); not run")
    assert run and run[0].ok_run
    arch_check(run[0])
    check_layer_skip(run[0])
    save()

    # ---------------- weights-only scores, written before any screen forward
    t0 = time.time()
    sc, D, (Rdir, Q) = weights_scores(run)
    shuffle_check(run, D, Rdir, Q)
    wpath = os.path.join(a.out, "weights_scores.npz")
    np.savez(wpath, **sc)
    wsha = sha256(wpath)
    META["weights_scores"] = {"path": "weights_scores.npz", "sha256": wsha,
                              "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(wpath))),
                              "seconds": time.time() - t0, "maps_k": MAPS_K, "copy_k": COPY_K,
                              "ov": "diag(post_attention_layernorm.weight) W_O^H W_V^H", "lens_layer": "max(L-1, 0)"}
    status(f"weights_scores.npz written mtime={META['weights_scores']['mtime_utc']} sha256={wsha} "
           f"({time.time() - t0:.0f} s); screens start now")
    save()

    # ---------------- screens, joint patches
    top_c1 = None
    fit_by_cat = {C.key: sc[f"{C.key}_fit"] for C in run}
    for C in run:
        t1 = time.time()
        m_in = screen(C)
        order, top = topk_sets(m_in, X.K)
        META["categories"][C.key]["top_order"] = order[:max(X.K)].tolist()
        META["categories"][C.key]["top_in_effect"] = [float(m_in[h]) for h in order[:max(X.K)]]
        status(f"[{C.key}] top heads (layer, head, in-context m): "
               f"{[(int(h) // X.nH, int(h) % X.nH, round(float(m_in[h]), 3)) for h in order[:10]]}")
        save()
        patch_check(C, order, m_in)
        rank = {n: sc[f"{C.key}_{n}"] for n in ["fit", "id", "rot", "maps", "copy", "sgn"]}
        rank["paper"] = sc["paper"]
        rank["shuf"] = sc[f"{C.key}_shuf"]
        rank["fitatt"] = sc[f"{C.key}_fit"] * C.att_later
        ARR[f"{C.key}_fitatt"] = rank["fitatt"]
        if C.key == "C1":
            top_c1 = top[X.kc1]
        other = {A: fit_by_cat[A] for A in fit_by_cat if A != C.key}
        confs = build_confs(C, rank, order, top, a.stage, top_c1 if C.key != "C1" else None, other)
        res = run_configs(C, C.held, confs, f"[{C.key}] joint")
        lo, ti, tp, Ms = res
        ARR[f"{C.key}_joint"], ARR[f"{C.key}_joint_top5i"], ARR[f"{C.key}_joint_top5p"] = lo, ti, tp
        ARR[f"{C.key}_joint_M"] = Ms
        META["categories"][C.key]["configs"] = [n for n, _, _ in confs]
        nm = [n for n, _, _ in confs]
        bank(C, C.held, ti[nm.index(f"top{X.kmain}")], tp[nm.index(f"top{X.kmain}")], f"{C.key}_top{X.kmain}",
             f"{C.key}, held-out, causal top-{X.kmain} heads patched together, text donor")
        if a.stage == "main":
            ARR[f"{C.key}_all_disc"] = run_configs(C, C.disc, [("all", torch.ones(X.nL, X.nH, dtype=torch.bool), "text")],
                                                   f"[{C.key}] all disc")[0][0]
        META["timing"][f"{C.key}_total_s"] = time.time() - t1
        save()
        status(f"[{C.key}] done ({time.time() - t1:.0f} s; {time.time() - t_start:.0f} s since start)")
    json.dump(SAMPLES, open(os.path.join(a.out, "samples.json"), "w"), indent=1, ensure_ascii=False)
    META["timing"]["total_s"] = time.time() - t_start
    save()
    status("DONE")


if __name__ == "__main__":
    main()
