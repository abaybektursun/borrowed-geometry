"""JMECH-2: which attention heads read the country from its token, and can the weights or the lens name them?

Spec: studies/jmech/SPEC2.md (frozen 2026-11-12 17:50 PST). One file, no repo imports, runs on a rented box.
  python run_e2.py --out OUT          real run (allenai/Olmo-3-1025-7B @ a81bae42, fp32, eager attention)
  python run_e2.py --out OUT --dry    tiny random Olmo-3-config model + random lens: the whole pipeline, no real weights
  --fail slot|qmask_plus|qmask_minus  (dry) inject the input that must fail G_self (wrong head slot) or G_edge (query
                                      mask off by one: q > E+1 or q >= E instead of q > E)
Writes OUT/STATUS (heartbeat), OUT/weights_scores.npz (part C, written before part A runs), OUT/arrays.npz,
OUT/meta.json, OUT/samples.json. Fails loud.

Edge value swap (route i). Olmo-3's eager attention function is wrapped. For a patched head H at layer L the wrapper
recomputes the head's output at the masked query positions from that layer's own attention weights and value vectors
in the same forward, with the value at the entity position E replaced by the donor's:
    out[q, H] = sum_k w[H, q, k] v'[k, H],   v'[E, H] = donor,   for q in the mask (default q > E).
With donor = s this reproduces the unpatched output (gate G_self). Heads at several layers are patched in one forward,
each with its attention weights of that forward. Route (ii) (patch v_proj at (E, H), record head H's o_proj input,
substitute it into a clean forward at q > E) is run on single heads as a cross-check.
"""
import argparse
import hashlib
import itertools
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

MODEL = "allenai/Olmo-3-1025-7B"
MODEL_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_SHA = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
BOS = 100257                     # <|endoftext|>, as in JMECH-1
E = 3                            # entity position: [BOS] "Fact" " about" " {c}" ":" ...
SPLIT_SEED = 20261112
N_RAND, N_RDIR, N_PAPER = 20, 256, 2000
DONORS = ["text", "self", "lens", "off", "offn"]
QKINDS = ["self", "later", "both"]
W_NAMES = ["fit", "id", "rot", "paper"]
MAX_ENT = 8
TEXT14_RUN2 = 16.833171844482422          # JMECH-1 run2 metrics.json exploratory_2026-11-12 text D1 mean in
EXPECTED8 = ["France", "Germany", "Italy", "China", "Japan", "Brazil", "Spain", "Greece"]

CATS = {
    "cty": {"rels": ["capital", "language", "continent", "currency"],
            "templates": {"capital": "Fact about {c}: the capital city of this country is",
                          "language": "Fact about {c}: the main language spoken in this country is",
                          "continent": "Fact about {c}: this country is located on the continent of",
                          "currency": "Fact about {c}: the currency used in this country is the"},
            "facts": {  # the 14 JMECH-1 run2 countries, run2 order; accepted answers as in run.py
                "France": (["Paris"], ["French"], ["Europe"], ["euro"]),
                "Germany": (["Berlin"], ["German"], ["Europe"], ["euro"]),
                "Italy": (["Rome"], ["Italian"], ["Europe"], ["euro"]),
                "China": (["Beijing"], ["Chinese", "Mandarin"], ["Asia"], ["yuan", "renminbi"]),
                "Japan": (["Tokyo"], ["Japanese"], ["Asia"], ["yen"]),
                "Brazil": (["Brasilia", "Brasília"], ["Portuguese"], ["South America"], ["real"]),
                "Spain": (["Madrid"], ["Spanish"], ["Europe"], ["euro"]),
                "India": (["New Delhi", "Delhi"], ["Hindi"], ["Asia"], ["rupee"]),
                "Russia": (["Moscow"], ["Russian"], ["Europe", "Asia", "Eurasia"], ["ruble", "rouble"]),
                "Egypt": (["Cairo"], ["Arabic"], ["Africa"], ["pound"]),
                "Canada": (["Ottawa"], ["English", "French"], ["North America"], ["dollar"]),
                "Turkey": (["Ankara"], ["Turkish"], ["Asia", "Europe"], ["lira"]),
                "Sweden": (["Stockholm"], ["Swedish"], ["Europe"], ["krona"]),
                "Greece": (["Athens"], ["Greek"], ["Europe"], ["euro"])}},
    "city": {"rels": ["country", "language", "continent"],
             "templates": {"country": "Fact about {c}: this city is located in the country of",
                           "language": "Fact about {c}: the main language spoken in this city is",
                           "continent": "Fact about {c}: this city is located on the continent of"},
             "facts": {  # priority order: the first MAX_ENT entities valid on every relation are used
                 "Tokyo": (["Japan"], ["Japanese"], ["Asia"]),
                 "Paris": (["France"], ["French"], ["Europe"]),
                 "Cairo": (["Egypt"], ["Arabic"], ["Africa"]),
                 "Toronto": (["Canada"], ["English"], ["North America"]),
                 "Sydney": (["Australia"], ["English"], ["Australia", "Oceania"]),
                 "Mumbai": (["India"], ["Hindi", "Marathi", "English"], ["Asia"]),
                 "Moscow": (["Russia"], ["Russian"], ["Europe", "Asia", "Eurasia"]),
                 "Lima": (["Peru"], ["Spanish"], ["South America"]),
                 "Berlin": (["Germany"], ["German"], ["Europe"]),
                 "Seoul": (["South Korea", "Korea"], ["Korean"], ["Asia"]),
                 "Istanbul": (["Turkey", "Türkiye"], ["Turkish"], ["Europe", "Asia", "Eurasia"]),
                 "Lagos": (["Nigeria"], ["English", "Yoruba"], ["Africa"]),
                 "Bangkok": (["Thailand"], ["Thai"], ["Asia"]),
                 "Rome": (["Italy"], ["Italian"], ["Europe"]),
                 "Chicago": (["United States", "USA", "US", "U.S.", "America"], ["English"], ["North America"]),
                 "Madrid": (["Spain"], ["Spanish"], ["Europe"]),
                 "Beijing": (["China"], ["Chinese", "Mandarin"], ["Asia"]),
                 "Lisbon": (["Portugal"], ["Portuguese"], ["Europe"]),
                 "Nairobi": (["Kenya"], ["Swahili", "English"], ["Africa"]),
                 "Jakarta": (["Indonesia"], ["Indonesian"], ["Asia"]),
                 "Tehran": (["Iran"], ["Persian", "Farsi"], ["Asia"]),
                 "Athens": (["Greece"], ["Greek"], ["Europe"]),
                 "Stockholm": (["Sweden"], ["Swedish"], ["Europe"]),
                 "Amsterdam": (["Netherlands", "Holland"], ["Dutch"], ["Europe"]),
                 "Warsaw": (["Poland"], ["Polish"], ["Europe"]),
                 "Manila": (["Philippines"], ["Filipino", "Tagalog", "English"], ["Asia"])}},
    "state": {"rels": ["capital", "largest", "region"],
              "templates": {"capital": "Fact about {c}: the capital city of this state is",
                            "largest": "Fact about {c}: the largest city in this state is",
                            "region": "Fact about {c}: this state is located in the region of the country known as the"},
              "facts": {
                  "California": (["Sacramento"], ["Los Angeles"], ["West", "West Coast", "Pacific", "Southwest"]),
                  "Texas": (["Austin"], ["Houston"], ["South", "Southwest", "Southern"]),
                  "Illinois": (["Springfield"], ["Chicago"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Massachusetts": (["Boston"], ["Boston"], ["New England", "Northeast", "East Coast"]),
                  "Washington": (["Olympia"], ["Seattle"], ["Pacific Northwest", "Northwest", "West", "West Coast", "Pacific"]),
                  "Louisiana": (["Baton Rouge"], ["New Orleans"], ["South", "Deep South", "Gulf", "Southern"]),
                  "Michigan": (["Lansing"], ["Detroit"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Colorado": (["Denver"], ["Denver"], ["West", "Mountain", "Rocky Mountain", "Rocky Mountains", "Southwest"]),
                  "Nevada": (["Carson City"], ["Las Vegas"], ["West", "Southwest", "Mountain"]),
                  "Oregon": (["Salem"], ["Portland"], ["Pacific Northwest", "Northwest", "West", "West Coast", "Pacific"]),
                  "Minnesota": (["Saint Paul", "St. Paul", "St Paul"], ["Minneapolis"], ["Midwest", "Upper Midwest", "Great Lakes", "Midwestern"]),
                  "Missouri": (["Jefferson City"], ["Kansas City"], ["Midwest", "Midwestern"]),
                  "Wisconsin": (["Madison"], ["Milwaukee"], ["Midwest", "Upper Midwest", "Great Lakes", "Midwestern"]),
                  "Kentucky": (["Frankfort"], ["Louisville"], ["South", "Southeast", "Southern", "Appalachia"]),
                  "Maryland": (["Annapolis"], ["Baltimore"], ["Mid-Atlantic", "Northeast", "East Coast"]),
                  "Pennsylvania": (["Harrisburg"], ["Philadelphia"], ["Northeast", "Mid-Atlantic", "East Coast"]),
                  "Tennessee": (["Nashville"], ["Nashville", "Memphis"], ["South", "Southeast", "Southern"]),
                  "Ohio": (["Columbus"], ["Columbus"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Arizona": (["Phoenix"], ["Phoenix"], ["Southwest", "West", "Mountain"]),
                  "Georgia": (["Atlanta"], ["Atlanta"], ["South", "Southeast", "Southern"]),
                  "Utah": (["Salt Lake City"], ["Salt Lake City"], ["West", "Mountain", "Rocky Mountain", "Southwest"]),
                  "Nebraska": (["Lincoln"], ["Omaha"], ["Midwest", "Great Plains", "Midwestern"]),
                  "Kansas": (["Topeka"], ["Wichita"], ["Midwest", "Great Plains", "Midwestern"]),
                  "Virginia": (["Richmond"], ["Virginia Beach"], ["South", "Southeast", "Mid-Atlantic", "East Coast"]),
                  "Florida": (["Tallahassee"], ["Jacksonville"], ["South", "Southeast", "Southern"]),
                  "Alaska": (["Juneau"], ["Anchorage"], ["Pacific", "Northwest", "Pacific Northwest", "West", "Arctic"]),
                  "Hawaii": (["Honolulu"], ["Honolulu"], ["Pacific", "West"]),
                  "Oklahoma": (["Oklahoma City"], ["Oklahoma City"], ["South", "Southwest", "Great Plains", "Midwest"]),
                  "Indiana": (["Indianapolis"], ["Indianapolis"], ["Midwest", "Great Lakes", "Midwestern"]),
                  "Iowa": (["Des Moines"], ["Des Moines"], ["Midwest", "Great Plains", "Midwestern"])}},
}

X = SimpleNamespace()            # model, blocks, lens, sizes, options (filled in main)
PATCH, REC, CALLS = {}, {"on": False}, [0]
ARR, META, SAMPLES = {}, {"checks": {}, "timing": {}}, {}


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
def load(dry, device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    if dry:
        torch.manual_seed(0)
        cfg = AutoConfig.from_pretrained(MODEL, revision=MODEL_SHA)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 6
        cfg.num_attention_heads = cfg.num_key_value_heads = 4
        cfg.layer_types = cfg.layer_types[:6]
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float()
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32,
                                                     attn_implementation="eager")
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    assert model.config.num_key_value_heads == model.config.num_attention_heads   # no key/value head grouping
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
        l = module.layer_idx
        if REC["on"]:
            REC["v"][l] = value[:, :, E].clone()                          # [B, nH, hd] value at the entity token
            REC["w"][l] = w[:, :, :, E].clone()                           # [B, nH, T] attention of each query to E
        p = PATCH.get(l)
        if p is not None:
            M, Vd, Q, shift = p                                           # M [B, nH] bool, Vd [B, nH, hd], Q [T] bool
            vr = value.clone()
            vr[:, :, E] = torch.where(M[:, :, None], Vd, value[:, :, E])
            new = torch.matmul(w, vr).transpose(1, 2)                     # [B, T, nH, hd] recomputed head outputs
            if shift:                                                     # registered failing input of G_self
                new, M = new.roll(shift, 2), M.roll(shift, 1)
            out = torch.where(Q[None, :, None, None] & M[:, None, :, None], new, out)
        return out, w

    mo.eager_attention_forward = wrapped


class Skip(torch.nn.Module):
    """Identity placeholder for blocks before the start layer (keeps per-layer rope and mask types aligned)."""

    def forward(self, hidden_states, *a, **k):
        return hidden_states


def run_from(start, h0):
    """Last-position logits of a forward that starts at the input of block `start` with hidden state h0 [B, T, d]."""
    layers = X.model.model.layers
    if start:
        X.model.model.layers = torch.nn.ModuleList([X.skip] * start + list(layers)[start:])
    lg = X.model(inputs_embeds=h0, use_cache=False, logits_to_keep=1).logits[:, -1]
    X.model.model.layers = layers
    return lg


class Edits:
    """Forward hooks that replace a block's output hidden state with fn(hidden) (from run.py)."""

    def __init__(self, blocks, fns):
        self.blocks, self.fns, self.h = blocks, fns, []

    def __enter__(self):
        for l, fn in self.fns.items():
            def hook(m, a, out, fn=fn):
                t = out if torch.is_tensor(out) else out[0]
                t2 = fn(t)
                return t2 if torch.is_tensor(out) else (t2,) + tuple(out[1:])
            self.h.append(self.blocks[l].register_forward_hook(hook))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


def forward_ids(ids, fns=None):
    with Edits(X.blocks, fns or {}):
        return X.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]


def lensvec(tids, l):
    return X.WU[tids] @ X.lens[l]


def coords(Vp, h):                                                       # Vp [b, 2, d], h [b, seq, d] -> [b, seq, 2]
    return torch.einsum("bkd,bsd->bsk", Vp, h)


def qmask(T, kind):
    p = torch.arange(T, device=X.dev)
    if kind == "self":
        return p == E
    if kind == "both":
        return p >= E
    assert kind == "later", kind
    return {"qmask_plus": p > E + 1, "qmask_minus": p >= E}.get(X.fail, p > E)


# ------------------------------------------------------------------ batched patched forwards
def run_rows(C, S, T, A, M, K, start, qkind="later", label=""):
    """Rows (s, t, context A, head mask M [nL, nH], donor kind K, start layer). Every row starts from the clean
    residual of prompt (s, A) at its start layer. Returns logits at C.ans_ids [R, nT], top-5 ids and probs [R, 5]."""
    R, nT = len(S), len(C.ans_ids)
    lo, ti, tp = np.zeros((R, nT), np.float32), np.zeros((R, 5), np.int32), np.zeros((R, 5), np.float32)
    AI = torch.tensor(C.ans_ids, device=X.dev)
    t0 = last = time.time()
    done = 0
    for a in sorted(set(A.tolist())):
        Q = qmask(C.T[a], qkind)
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
                        PATCH[l] = (Ml, C.DON[k_, s_, t_, l], Q, X.shift)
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
    """Configs x items. items [nI, 3] (s, t, A); Ms [nC, nL, nH] bool; kinds, starts [nC]."""
    nC, nI = Ms.shape[0], len(items)
    return (np.tile(items[:, 0], nC), np.tile(items[:, 1], nC), np.tile(items[:, 2], nC),
            Ms.repeat_interleave(nI, 0), np.repeat(np.asarray(kinds), nI), np.repeat(np.asarray(starts), nI))


def start_of(Ms):
    return [int(m.any(1).nonzero()[0, 0]) for m in Ms]


def onehot(heads):
    Ms = torch.zeros(len(heads), X.nL, X.nH, dtype=torch.bool)
    for i, h in enumerate(heads):
        Ms[i, h // X.nH, h % X.nH] = True
    return Ms


def set_mask(heads):
    Ms = torch.zeros(X.nL, X.nH, dtype=torch.bool)
    for h in heads:
        Ms[h // X.nH, h % X.nH] = True
    return Ms


def layer_matched(rng, Ms):
    out = torch.zeros_like(Ms)
    for l in range(X.nL):
        n = int(Ms[l].sum())
        if n:
            out[l, torch.from_numpy(rng.choice(X.nH, n, replace=False))] = True
    return out


def run_configs(C, items, confs, label):
    """confs: list of (name, mask [nL, nH], donor kind). Returns logits [nC, nI, nT], top-5 ids/probs, masks."""
    Ms = torch.stack([m for _, m, _ in confs])
    kinds = [DONORS.index(k) for _, _, k in confs]
    r = run_rows(C, *rows_for(items, Ms, kinds, start_of(Ms)), label=label)
    nC, nI = len(confs), len(items)
    return [x.reshape(nC, nI, *x.shape[1:]) for x in r] + [Ms.numpy()]


# ------------------------------------------------------------------ term bookkeeping (mirrors analyze.py)
def m_terms(delta, s, t, a, valid, answer):
    """delta [..., nI, nT] patched minus clean. m [..., nI, nRel] = delta[ans(t,B)] - delta[ans(s,B)];
    ok [nI, nRel]: (s,A), (s,B), (t,B) valid and the two answers differ."""
    at, as_ = answer[t], answer[s]
    ar = np.arange(len(s))[:, None]
    m = delta[..., ar, at] - delta[..., ar, as_]
    ok = valid[s, a][:, None] & valid[s] & valid[t] & (at != as_)
    return m, ok


def in_off_means(delta, items, C):
    s, t, a = items.T
    m, ok = m_terms(delta, s, t, a, C.valid, C.answer)
    eye = np.arange(m.shape[-1])[None, :] == a[:, None]
    inm, offm = ok & eye, ok & ~eye
    return (m * inm).sum((-1, -2)) / inm.sum(), (m * offm).sum((-1, -2)) / offm.sum()


# ------------------------------------------------------------------ categories
def ids_of(text):
    return [BOS] + X.tok(text, add_special_tokens=False).input_ids


def setup_category(key):
    spec = CATS[key]
    rels, tpl = spec["rels"], spec["templates"]
    names = [c for c in spec["facts"] if len(X.tok(" " + c, add_special_tokens=False).input_ids) == 1]
    ent = [X.tok(" " + c, add_special_tokens=False).input_ids[0] for c in names]
    nA, nCtx = len(names), len(rels)
    C = SimpleNamespace(key=key, rels=rels, templates=tpl, names_all=names, ent_all=ent, T=[], tokens=[])
    ids_all, logits, hin, attnE, VE = [], [], [], [], []
    Frec = {}
    for ai, r in enumerate(rels):
        ids = torch.tensor([ids_of(tpl[r].format(c=c)) for c in names], device=X.dev)
        assert (ids[:, E] == torch.tensor(ent, device=X.dev)).all(), (key, r)
        C.T.append(ids.shape[1])
        C.tokens.append([X.tok.decode([i]) if j != E else "{entity}" for j, i in enumerate(ids[0].tolist())])
        hrec, hooks = {}, []
        for l in range(X.nL):
            def pre(m, args, kwargs, l=l):
                hrec[l] = (args[0] if args else kwargs["hidden_states"]).detach().clone()
            hooks.append(X.blocks[l].register_forward_pre_hook(pre, with_kwargs=True))
            if key == "cty" and ai == 0:                                   # part F records, entity position only
                b = X.blocks[l]
                hooks.append(b.post_attention_layernorm.register_forward_hook(
                    lambda m, i, o, l=l: Frec.__setitem__(("attn", l), o[:, E].clone())))
                hooks.append(b.post_feedforward_layernorm.register_forward_hook(
                    lambda m, i, o, l=l: Frec.__setitem__(("mlp", l), o[:, E].clone())))
                hooks.append(b.mlp.down_proj.register_forward_pre_hook(
                    lambda m, i, l=l: Frec.__setitem__(("act", l), i[0][:, E].clone())))
        REC.update(on=True, v={}, w={})
        lg = X.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        REC["on"] = False
        for h in hooks:
            h.remove()
        ids_all.append(ids)
        logits.append(lg)
        hin.append(torch.stack([hrec[l] for l in range(X.nL)], 1))           # [nA, nL, T, d] block inputs
        attnE.append(torch.stack([REC["w"][l] for l in range(X.nL)], 1))     # [nA, nL, nH, T]
        VE.append(torch.stack([REC["v"][l] for l in range(X.nL)], 1))        # [nA, nL, nH, hd]
    # validity (rule of JMECH-1): clean top-1 is a >= 2-character prefix of an accepted answer
    valid = np.zeros((nA, nCtx), bool)
    top1 = np.zeros((nA, nCtx), np.int64)
    C.clean_top5 = {}
    for ai in range(nCtx):
        top = logits[ai].softmax(-1).topk(5, -1)
        for e in range(nA):
            t1 = top.indices[e, 0].item()
            s = X.tok.decode([t1]).strip().lower()
            good = len(s) >= 2 and any(x.lower().startswith(s) for x in spec["facts"][names[e]][ai])
            valid[e, ai], top1[e, ai] = (True if X.dry else good), t1
            C.clean_top5[(e, ai)] = [[X.tok.decode([j]), round(p, 4)] for j, p in
                                     zip(top.indices[e].tolist(), top.values[e].tolist())]
    C.ans_ids = sorted(set(top1.ravel().tolist()))
    aidx = {t: i for i, t in enumerate(C.ans_ids)}
    AI = torch.tensor(C.ans_ids, device=X.dev)
    C.valid_all, C.answer_all = valid, np.vectorize(aidx.get)(top1)
    C.clean_all = np.stack([logits[ai][:, AI].cpu().numpy() for ai in range(nCtx)], 1)   # [nA, nCtx, nT]
    allv = [e for e in range(nA) if valid[e].all()]
    C.n_valid_all = len(allv)
    sel = allv[:MAX_ENT]
    status(f"[{key}] candidates={nA} valid on all {nCtx} relations={len(allv)} selected={[names[e] for e in sel]} "
           f"answer tokens={len(C.ans_ids)}")
    # template independence of the entity-position value vectors (the donor is recorded once per entity)
    C.value_same_max_rel = float(((VE[1] - VE[0]).norm(dim=-1) / VE[0].norm(dim=-1)).max())
    # band arm for G_cat (on the selected entities) or, for countries, all 14 as an instrument check against run2
    bsel = list(range(nA)) if key == "cty" else sel
    C.band_pairs, C.band = band_run(hin, ids_all, ent, bsel, nCtx, AI)
    status(f"[{key}] band arm done on {len(C.band_pairs)} ordered pairs; identity-arm max |logit change| = "
           f"{np.abs(C.band[:, :, 1] - C.clean_all[C.band_pairs[:, 0]]).max():.2e}")
    if key == "cty" and not X.dry:
        assert [names[e] for e in sel] == EXPECTED8, [names[e] for e in sel]
    assert len(sel) >= 2, sel
    # keep the selected entities
    C.sel, C.names = sel, [names[e] for e in sel]
    st = torch.tensor(sel, device=X.dev)
    C.ent = [ent[e] for e in sel]
    C.ids = [x[st] for x in ids_all]
    C.hin = [x[st] for x in hin]
    C.attnE = [x[st] for x in attnE]
    C.VE = VE[0][st]
    C.clean, C.valid, C.answer = C.clean_all[sel], valid[sel], C.answer_all[sel]
    C.Frec = {k: v[st] for k, v in Frec.items()}
    nE = len(sel)
    pairs = list(itertools.combinations(range(nE), 2))
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(pairs))
    nd = len(pairs) // 2
    C.pairs_disc = [pairs[i] for i in sorted(perm[:nd])]
    C.pairs_held = [pairs[i] for i in sorted(perm[nd:])]
    mk = lambda pp: np.array([(s, t, a) for i, j in pp for s, t in ((i, j), (j, i)) for a in range(nCtx)])
    C.disc, C.held = mk(C.pairs_disc), mk(C.pairs_held)
    build_donors(C)
    return C


def band_run(hin, ids, ent, sel, nCtx, AI):
    """JMECH-1's fixed band arm (run2: clamp the pair's two lens coordinates to the swapped clean values at every band
    layer, every position, alpha 1) and its identity arm (alpha 0), on all ordered pairs of `sel`, every context."""
    pairs = [(s, t) for s in sel for t in sel if s != t]
    et = torch.tensor(ent, device=X.dev)
    Vb = {l: lensvec(et, l) for l in X.band}
    out = np.zeros((len(pairs), nCtx, 2, len(AI)), np.float32)
    for a in range(nCtx):
        for i in range(0, len(pairs), X.bs):
            pp = pairs[i:i + X.bs]
            src = torch.tensor([s for s, _ in pp], device=X.dev)
            tgt = torch.tensor([t for _, t in pp], device=X.dev)
            V = {l: torch.stack([Vb[l][src], Vb[l][tgt]], -1) for l in X.band}           # [b, d, 2]
            Vp = {l: torch.linalg.pinv(V[l]) for l in X.band}                             # [b, 2, d]
            c0 = {l: coords(Vp[l], hin[a][src, l + 1]) for l in X.band}                   # clean coords, block-l output
            for k, al in enumerate([1.0, 0.0]):
                def mk(l, al=al):
                    def fn(t):
                        target = c0[l] + al * (c0[l].flip(-1) - c0[l])
                        return t + torch.einsum("bdk,bsk->bsd", V[l], target - coords(Vp[l], t))
                    return fn
                lg = forward_ids(ids[a][src], {l: mk(l) for l in X.band})
                out[i:i + len(pp), a, k] = lg[:, AI].cpu().numpy()
    return np.array(pairs), out


def build_donors(C):
    """Donor values at the entity token for every (source s, target t, layer L), each head:
    text = value of t; self = value of s; lens = s with its two lens coordinates (lens layer L-1) clamped to the
    swapped values; off = t with the two coordinates clamped to s's values; offn = off rescaled to the lens donor's
    distance from s (exploratory). DON [5, nE, nE, nL, nH, hd]."""
    nE = len(C.names)
    C.DON = torch.zeros(len(DONORS), nE, nE, X.nL, X.nH, X.hd, device=X.dev)
    C.DON[0] = C.VE[None].expand(nE, -1, -1, -1, -1)
    C.DON[1] = C.VE[:, None].expand(-1, nE, -1, -1, -1)
    C.dnorm = np.zeros((4, nE, nE, X.nL), np.float32)                     # text, lens, off, offn: |h_donor - h_s|
    pr = [(s, t) for s in range(nE) for t in range(nE) if s != t]
    si = torch.tensor([s for s, _ in pr], device=X.dev)
    ti = torch.tensor([t for _, t in pr], device=X.dev)
    et = torch.tensor(C.ent, device=X.dev)
    recompute_err = 0.0
    for L in range(X.nL):
        lam = max(L - 1, 0)                                               # residual entering block L = output of L-1
        Vent = lensvec(et, lam)
        V = torch.stack([Vent[si], Vent[ti]], -1)                         # [nP, d, 2]
        h = C.hin[0][:, L, E]                                             # [nE, d] residual entering block L at E
        hs, ht = h[si], h[ti]
        cs = torch.linalg.lstsq(V, hs.unsqueeze(-1)).solution             # [nP, 2, 1]
        ct = torch.linalg.lstsq(V, ht.unsqueeze(-1)).solution
        h_lens = hs + (V @ (cs.flip(-2) - cs)).squeeze(-1)
        h_off = ht + (V @ (cs - ct)).squeeze(-1)
        dl, do = h_lens - hs, h_off - hs
        h_offn = hs + do * (dl.norm(dim=-1, keepdim=True) / do.norm(dim=-1, keepdim=True))
        vp = X.blocks[L].self_attn.v_proj
        v = vp(torch.stack([h_lens, h_off, h_offn])).view(3, len(pr), X.nH, X.hd)
        C.DON[2:5, si, ti, L] = v                                         # indexing result is [3, nP, nH, hd]
        recompute_err = max(recompute_err, float((vp(h).view(nE, X.nH, X.hd) - C.VE[:, L]).abs().max()))
        for k, dv in enumerate([ht - hs, dl, do, h_offn - hs]):
            C.dnorm[k, si.cpu().numpy(), ti.cpu().numpy(), L] = dv.norm(dim=-1).cpu().numpy()
    C.donor_recompute_max_abs = recompute_err


# ------------------------------------------------------------------ part C: weights-only scores
def weights_scores(C):
    """Per head (L, H): OV = diag(g_post_attn) W_O^H W_V^H. Pair score = |OV u| / median |OV r| over random unit r,
    u = unit(v_t - v_s), averaged over the country pairs; v = lens vectors at layer max(L-1, 0) with the fitted J,
    with J = I (unembedding rows), and with the fitted J under one fixed random rotation. Paper criterion (Sec. 4.3.2):
    OV gain and label preservation on N_PAPER J-lens vectors; score = -(worse of the two ranks)."""
    g = torch.Generator(device=X.dev).manual_seed(SPLIT_SEED)
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    Rdir = unit(torch.randn(N_RDIR, X.d, generator=g, device=X.dev))
    R2 = unit(torch.randn(N_PAPER, X.d, generator=g, device=X.dev))
    Q, _ = torch.linalg.qr(torch.randn(X.d, X.d, generator=g, device=X.dev))
    paper_ids = torch.randint(0, min(100256, X.WU.shape[0]), (N_PAPER,), generator=g, device=X.dev)
    nE = len(C.names)
    pr = list(itertools.combinations(range(nE), 2))
    si = torch.tensor([s for s, _ in pr], device=X.dev)
    ti = torch.tensor([t for _, t in pr], device=X.dev)
    et = torch.tensor(C.ent, device=X.dev)
    sc = {k: np.zeros((X.nL, X.nH), np.float32) for k in ["fit", "id", "rot", "gain", "lp", "mrr", "mrr_rand"]}
    ar = torch.arange(N_PAPER, device=X.dev)
    for L in range(X.nL):
        lam = max(L - 1, 0)
        b = X.blocks[L]
        gpost, WV, WO = b.post_attention_layernorm.weight, b.self_attn.v_proj.weight, b.self_attn.o_proj.weight
        Vfit = lensvec(et, lam)
        U = {"fit": unit(Vfit[ti] - Vfit[si]), "id": unit(X.WU[et][ti] - X.WU[et][si]),
             "rot": unit((Vfit[ti] - Vfit[si]) @ Q.T)}
        Vp = unit(lensvec(paper_ids, lam))
        for H in range(X.nH):
            sl = slice(H * X.hd, (H + 1) * X.hd)
            ov = lambda Z: ((Z @ WV[sl].T) @ WO[:, sl].T) * gpost
            med = ov(Rdir).norm(dim=-1).median()
            for k, u in U.items():
                sc[k][L, H] = float((ov(u).norm(dim=-1) / med).mean())
            Xv, Xr = ov(Vp), ov(R2)
            sc["gain"][L, H] = float(Xv.norm(dim=-1).mean() / Xr.norm(dim=-1).mean())
            mrr = []
            for Z, base in ((Xv, Vp), (Xr, R2)):
                Cm = unit(Z) @ base.T                                     # [i, j] = cos(OV v_i, v_j)
                rank = 1 + (Cm > Cm[ar, ar][:, None]).sum(1)
                mrr.append(float((1.0 / rank.float()).mean()))
            sc["mrr"][L, H], sc["mrr_rand"][L, H] = mrr
            sc["lp"][L, H] = mrr[0] - mrr[1]
    rk = lambda x: np.argsort(np.argsort(-x.ravel())).reshape(x.shape)  # 0 = best
    sc["paper"] = -np.maximum(rk(sc["gain"]), rk(sc["lp"])).astype(np.float32)
    return sc


# ------------------------------------------------------------------ part F: writers of the lens coordinate
def part_f(C):
    FL = X.f_layer
    unit = lambda x: x / x.norm(dim=-1, keepdim=True)
    et = torch.tensor(C.ent, device=X.dev)
    nE = len(C.names)
    emb = C.hin[0][:, 0, E]
    parts = np.zeros((FL + 1, nE, 1 + 2 * (FL + 1)), np.float32)
    coord = np.zeros((FL + 1, nE), np.float32)
    for lam in range(FL + 1):
        v = unit(lensvec(et, lam))
        coord[lam] = (v * C.hin[0][:, lam + 1, E]).sum(-1).cpu().numpy()   # block-lam output at E
        parts[lam, :, 0] = (v * emb).sum(-1).cpu().numpy()
        for b in range(lam + 1):
            parts[lam, :, 1 + 2 * b] = (v * C.Frec[("attn", b)]).sum(-1).cpu().numpy()
            parts[lam, :, 2 + 2 * b] = (v * C.Frec[("mlp", b)]).sum(-1).cpu().numpy()
    bstar = int(np.argmax(parts[FL, :, 2::2].mean(0)))
    blk = X.blocks[bstar]
    W, gff = blk.mlp.down_proj.weight, blk.post_feedforward_layernorm.weight
    act = C.Frec[("act", bstar)]                                           # [nE, I] input of down_proj
    y = act @ W.T
    rms = (y.pow(2).mean(-1, keepdim=True) + blk.post_feedforward_layernorm.variance_epsilon).sqrt()
    v = unit(lensvec(et, FL))
    neuron = act * ((v * gff) @ W) / rms                                   # exact split at the realized RMS
    ARR["F_parts"], ARR["F_coord"], ARR["F_neuron"] = parts, coord, neuron.cpu().numpy()
    META["partF"] = {"lens_layer": FL, "top_mlp_block": bstar, "coordinate": "unit(W_U[c] J_l) . h_l(E)",
                     "identity_max_abs_err": float(np.abs(parts.sum(-1) - coord).max()),
                     "identity_max_rel_err": float((np.abs(parts.sum(-1) - coord) / np.abs(coord)).max()),
                     "neuron_sum_max_abs_err": float(np.abs(ARR["F_neuron"].sum(-1) - parts[FL, :, 2 + 2 * bstar]).max())}
    status(f"part F: top MLP block {bstar}; identity err {META['partF']['identity_max_abs_err']:.2e}; "
           f"neuron-sum err {META['partF']['neuron_sum_max_abs_err']:.2e}")


# ------------------------------------------------------------------ checks
def check_layer_skip(C):
    AI = torch.tensor(C.ans_ids, device=X.dev)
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
    META["checks"]["wrapper_calls_per_partial_forward"] = calls
    status(f"check: forward from a cached block input vs full forward, max |logit diff| = {worst:.2e}; wrapper calls {calls}")
    assert worst < 1e-3, worst


def route2(C, items, L, H):
    """Route (ii): pass 1 patches v_proj at (E, H) with the donor and records head H's o_proj input at layer L;
    pass 2 is a clean forward with that slice substituted at q > E."""
    attn, sl = X.blocks[L].self_attn, slice(H * X.hd, (H + 1) * X.hd)
    s, t, a = items.T
    assert len(set(a.tolist())) == 1
    ids = C.ids[a[0]][torch.from_numpy(s).to(X.dev)]
    donor = C.VE[torch.from_numpy(t).to(X.dev), L, H]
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


def check_routes(C):
    items = C.disc[C.disc[:, 2] == 0]
    heads = [(1, 0), (X.nL // 2, X.nH // 2 + 1), (X.nL - 2, X.nH - 1)]
    res = []
    for L, H in heads:
        r1 = run_rows(C, *rows_for(items, onehot([L * X.nH + H]), [0], [L]))[0]
        r2 = route2(C, items, L, H)
        clean = C.clean[items[:, 0], 0]
        res.append({"layer": L, "head": H, "max_abs_diff_route_i_vs_ii": float(np.abs(r1 - r2).max()),
                    "max_abs_change_vs_clean": float(np.abs(r1 - clean).max())})
    META["checks"]["route_i_vs_ii"] = res
    status(f"check: route (i) vs route (ii) single-head patches: {res}")
    if X.fail == "none":          # with an injected failing input the run continues so G_self / G_edge can show it
        assert all(r["max_abs_diff_route_i_vs_ii"] < 1e-3 for r in res), res


# ------------------------------------------------------------------ experiment parts
def screen(C):
    """Part A: every head alone, text donor, discovery items."""
    nI, nT, nHT = len(C.disc), len(C.ans_ids), X.nL * X.nH
    lo, ti, tp = np.zeros((nHT, nI, nT), np.float32), np.zeros((nHT, nI, 5), np.int32), np.zeros((nHT, nI, 5), np.float32)
    t0 = time.time()
    for L in range(X.nL):
        heads = list(range(L * X.nH, (L + 1) * X.nH))
        r = run_rows(C, *rows_for(C.disc, onehot(heads), [0] * X.nH, [L] * X.nH), label=f"[{C.key}] screen L{L}")
        lo[heads], ti[heads], tp[heads] = (x.reshape(X.nH, nI, *x.shape[1:]) for x in r)
        status(f"[{C.key}] screen layer {L} done ({time.time() - t0:.0f} s)")
        if L % 8 == 7:
            ARR[f"{C.key}_screen_partial"] = lo
            save()
    ARR.pop(f"{C.key}_screen_partial", None)
    ARR[f"{C.key}_screen"], ARR[f"{C.key}_screen_top5i"], ARR[f"{C.key}_screen_top5p"] = lo, ti, tp
    s, a = C.disc[:, 0], C.disc[:, 2]
    m_in, m_off = in_off_means(lo - C.clean[s, a][None], C.disc, C)
    META["timing"][f"{C.key}_screen_s"] = time.time() - t0
    return m_in, m_off


def edge_gate(C):
    """G_edge inputs: all heads at one layer, query mask self (q = E), later (q > E), both (q >= E); every layer."""
    nI, nT = len(C.disc), len(C.ans_ids)
    out = np.zeros((3, X.nL, nI, nT), np.float32)
    Ms = torch.zeros(X.nL, X.nL, X.nH, dtype=torch.bool)
    for L in range(X.nL):
        Ms[L, L] = True
    for qi, q in enumerate(QKINDS):
        r = run_rows(C, *rows_for(C.disc, Ms, [0] * X.nL, list(range(X.nL))), qkind=q, label=f"[{C.key}] edge {q}")
        out[qi] = r[0].reshape(X.nL, nI, nT)
    ARR[f"{C.key}_edge"] = out
    status(f"[{C.key}] G_edge patches done")


def store_configs(C, confs, res, items_name="held"):
    lo, ti, tp, Ms = res
    ARR[f"{C.key}_joint"], ARR[f"{C.key}_joint_top5i"], ARR[f"{C.key}_joint_top5p"] = lo, ti, tp
    ARR[f"{C.key}_joint_M"] = Ms
    META[f"{C.key}_configs"] = {"names": [n for n, _, _ in confs], "donor": [k for _, _, k in confs], "items": items_name}


def topk_sets(score):
    order = np.argsort(-score.ravel(), kind="stable")
    return order, {k: set_mask(order[:k].tolist()) for k in X.K}


# ------------------------------------------------------------------ samples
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
        out[name] = {"prompt": C.templates[C.rels[a[i]]].format(c=C.names[s[i]]), "source": C.names[s[i]],
                     "donor": C.names[t[i]], "relation": C.rels[a[i]],
                     "source_answer": X.tok.decode([C.ans_ids[C.answer[s[i], a[i]]]]),
                     "target_answer": X.tok.decode([C.ans_ids[C.answer[t[i], a[i]]]]),
                     "clean_top5": C.clean_top5[(C.sel[s[i]], int(a[i]))],
                     "patched_top5": [[X.tok.decode([int(j)]), round(float(p), 4)] for j, p in zip(ti[i], tp[i])]}
    out["n_flipped"], out["n_items"], out["what"] = int((flip & ok).sum()), int(ok.sum()), note
    SAMPLES[label] = out


def describe(C):
    return {"rels": C.rels, "templates": C.templates, "candidates": C.names_all, "selected": C.names, "sel_idx": C.sel,
            "n_valid_all": C.n_valid_all, "answer_ids": C.ans_ids,
            "answer_tokens": [X.tok.decode([t]) for t in C.ans_ids], "prompt_tokens": C.tokens, "T": C.T,
            "pairs_disc": C.pairs_disc, "pairs_held": C.pairs_held, "value_same_max_rel": C.value_same_max_rel,
            "donor_recompute_max_abs": C.donor_recompute_max_abs,
            "clean_top5": {f"{C.names_all[e]}|{C.rels[a]}": v for (e, a), v in C.clean_top5.items()}}


def store_category_basics(C):
    k = C.key
    for name in ["clean_all", "valid_all", "answer_all", "band_pairs", "band", "disc", "held", "dnorm"]:
        ARR[f"{k}_{name}"] = getattr(C, name)
    ARR[f"{k}_attnE"] = np.stack([np.pad(x.cpu().numpy(), [(0, 0)] * 3 + [(0, max(C.T) - x.shape[-1])],
                                         constant_values=np.nan) for x in C.attnE], 1)   # [nE, nCtx, nL, nH, Tmax]
    META["categories"][k] = describe(C)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--cats", default="city,state", help="transfer categories (part E)")
    ap.add_argument("--fail", default="none", choices=["none", "slot", "qmask_plus", "qmask_minus"])
    a = ap.parse_args()
    assert a.fail == "none" or a.dry
    os.makedirs(a.out, exist_ok=True)
    torch.set_grad_enabled(False)
    X.out, X.dry, X.bs, X.fail = a.out, a.dry, a.bs, a.fail
    X.shift = 1 if a.fail == "slot" else 0
    X.dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    X.tok, X.model, X.lens = load(a.dry, X.dev)
    install_wrapper()
    X.skip = Skip()
    X.blocks, X.WU = X.model.model.layers, X.model.lm_head.weight
    cfg = X.model.config
    X.nL, X.nH, X.d = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size
    X.hd = X.d // X.nH
    X.band = [2, 3, 4] if a.dry else list(range(12, 30))
    X.K = [1, 2, 4, 8] if a.dry else [1, 2, 4, 8, 16, 32, 64, 128]
    X.kmain, X.kdiff = (4, 8) if a.dry else (32, 128)
    X.f_layer = X.nL - 2 if a.dry else 21
    assert all(l in X.lens for l in X.band) and len(X.lens) == X.nL - 1
    import transformers
    META.update({"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
                 "fail": a.fail, "dtype": "float32", "attn_implementation": "eager", "bos": BOS, "entity_pos": E,
                 "nL": X.nL, "nH": X.nH, "head_dim": X.hd, "band": X.band, "K": X.K, "kmain": X.kmain,
                 "kdiff": X.kdiff, "n_rand": N_RAND, "split_seed": SPLIT_SEED, "donors": DONORS, "qkinds": QKINDS,
                 "w_names": W_NAMES, "text14_run2": TEXT14_RUN2, "torch": torch.__version__,
                 "transformers": transformers.__version__,
                 "gpu": torch.cuda.get_device_name(0) if X.dev == "cuda" else "cpu", "categories": {}})
    status(f"loaded dry={a.dry} fail={a.fail} device={X.dev} nL={X.nL} nH={X.nH} lens_layers={len(X.lens)} "
           f"({time.time() - t_start:.0f} s)")

    # ---------------- countries: clean pass on the 14 JMECH-1 countries, G_repro first
    C = setup_category("cty")
    s14 = [(s, t) for s in range(len(C.names_all)) for t in range(len(C.names_all)) if s != t]
    tx = []
    for s, t in s14:
        for A in range(len(C.rels)):
            va, an, cl = C.valid_all, C.answer_all, C.clean_all
            if va[s, A] and va[t, A] and an[s, A] != an[t, A]:
                tx.append((cl[t, A, an[t, A]] - cl[t, A, an[s, A]]) - (cl[s, A, an[t, A]] - cl[s, A, an[s, A]]))
    text14 = float(np.mean(tx))
    META["checks"]["G_repro_script"] = {"text_in_mean": text14, "n_in": len(tx), "run2": TEXT14_RUN2}
    status(f"G_repro: text-replacement in-context mean on the 14 JMECH-1 countries = {text14:.4f} over {len(tx)} terms "
           f"(run2 {TEXT14_RUN2:.4f}, {100 * (text14 / TEXT14_RUN2 - 1):+.3f}%)")
    if not a.dry:
        assert abs(text14 - TEXT14_RUN2) <= 0.01 * TEXT14_RUN2, text14
    store_category_basics(C)
    check_layer_skip(C)
    part_f(C)
    save()

    # ---------------- part C before part A
    t0 = time.time()
    sc = weights_scores(C)
    wpath = os.path.join(a.out, "weights_scores.npz")
    np.savez(wpath, **sc)
    wsha = sha256(wpath)
    META["weights_scores"] = {"path": "weights_scores.npz", "sha256": wsha, "mtime_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(wpath))), "seconds": time.time() - t0,
        "ov": "diag(post_attention_layernorm.weight) W_O^H W_V^H", "lens_layer": "max(L-1, 0)",
        "n_random_dirs": N_RDIR, "n_paper": N_PAPER}
    status(f"part C weights_scores.npz written mtime={META['weights_scores']['mtime_utc']} sha256={wsha} "
           f"({time.time() - t0:.0f} s); part A screen starts now")
    for k, v in sc.items():
        ARR[f"w_{k}"] = v
    save()

    # ---------------- part A, gates, part B, part D on countries
    check_routes(C)
    m_in, m_off = screen(C)
    save()
    order, top = topk_sets(m_in)
    META["cty_top_order"] = order[:max(X.K)].tolist()
    status(f"[cty] top heads (layer, head, in-context m): "
           f"{[(int(h) // X.nH, int(h) % X.nH, round(float(m_in[h]), 3)) for h in order[:10]]}")
    rng_heads = np.random.default_rng([SPLIT_SEED, 7])
    g1 = [L * X.nH + int(rng_heads.integers(X.nH)) for L in range(X.nL)]
    r = run_rows(C, *rows_for(C.disc, onehot(g1), [1] * X.nL, list(range(X.nL))), label="[cty] G_self one-hot")
    ARR["cty_gself1"], META["cty_gself1_heads"] = r[0].reshape(X.nL, len(C.disc), -1), g1
    edge_gate(C)
    ALL = torch.ones(X.nL, X.nH, dtype=torch.bool)
    wtop = {n: topk_sets(sc[n])[1] for n in W_NAMES}
    confs = [("all", ALL, "text"), ("all_self", ALL, "self")]
    confs += [(f"top{k}", top[k], "text") for k in X.K]
    confs += [(f"rand{k}_{i}", layer_matched(np.random.default_rng([SPLIT_SEED, 1, k, i]), top[k]), "text")
              for k in X.K for i in range(N_RAND)]
    confs += [(f"w_{n}{k}", wtop[n][k], "text") for n in W_NAMES for k in X.K]
    confs += [(f"randw{X.kmain}_{i}", layer_matched(np.random.default_rng([SPLIT_SEED, 2, i]), wtop["fit"][X.kmain]),
               "text") for i in range(N_RAND)]
    confs += [(f"top{X.kmain}_{kd}", top[X.kmain], kd) for kd in ["lens", "off", "offn", "self"]]
    t0 = time.time()
    res = run_configs(C, C.held, confs, "[cty] joint")
    store_configs(C, confs, res)
    ARR["cty_all_disc"] = run_configs(C, C.disc, [("all", ALL, "text")], "[cty] all disc")[0][0]
    META["timing"]["cty_joint_s"] = time.time() - t0
    names = META["cty_configs"]["names"]
    bank(C, C.held, res[1][names.index(f"top{X.kmain}")], res[2][names.index(f"top{X.kmain}")], "B_top_joint_text",
         f"countries, held-out, top-{X.kmain} heads patched together, text donor")
    bank(C, C.held, res[1][names.index(f"top{X.kmain}_lens")], res[2][names.index(f"top{X.kmain}_lens")],
         "D_top_joint_lens", f"countries, held-out, top-{X.kmain} heads, lens donor")
    h0 = int(order[0])
    bank(C, C.disc, ARR["cty_screen_top5i"][h0], ARR["cty_screen_top5p"][h0], "A_screen_top_head",
         f"countries, discovery, top screen head (layer {h0 // X.nH}, head {h0 % X.nH}) alone, text donor")
    # part D per head (secondary): each top-kmain head alone, four donors, held-out
    heads = order[:X.kmain].tolist()
    kinds = ["text", "lens", "off", "offn"]
    Ms = onehot(heads).repeat(len(kinds), 1, 1)
    kk = np.repeat([DONORS.index(k) for k in kinds], len(heads))
    r = run_rows(C, *rows_for(C.held, Ms, kk, [h // X.nH for h in heads] * len(kinds)), label="[cty] D per head")
    ARR["cty_Dhead"] = r[0].reshape(len(kinds), len(heads), len(C.held), -1)
    META["cty_Dhead"] = {"donors": kinds, "heads": heads}
    save()
    status(f"[cty] parts A, B, D done ({time.time() - t_start:.0f} s since start)")

    # ---------------- part E: transfer categories
    for key in [k for k in a.cats.split(",") if k]:
        Ck = setup_category(key)
        store_category_basics(Ck)
        save()
        mk_in, _ = screen(Ck)
        ordk, topk = topk_sets(mk_in)
        META[f"{key}_top_order"] = ordk[:max(X.K)].tolist()
        edge_gate(Ck)
        confs = [("all", ALL, "text"), ("all_self", ALL, "self")]
        confs += [(f"top{k}", topk[k], "text") for k in X.K]
        confs += [(f"cty{k}", top[k], "text") for k in X.K]
        confs += [(f"rand{k}_{i}", layer_matched(np.random.default_rng([SPLIT_SEED, 3, k, i]), topk[k]), "text")
                  for k in X.K for i in range(N_RAND)]
        confs += [(f"randcty{X.kmain}_{i}", layer_matched(np.random.default_rng([SPLIT_SEED, 4, i]), top[X.kmain]),
                   "text") for i in range(N_RAND)]
        confs += [(f"top{X.kmain}_self", topk[X.kmain], "self")]
        res = run_configs(Ck, Ck.held, confs, f"[{key}] joint")
        store_configs(Ck, confs, res)
        nm = META[f"{key}_configs"]["names"]
        bank(Ck, Ck.held, res[1][nm.index(f"top{X.kmain}")], res[2][nm.index(f"top{X.kmain}")],
             f"E_{key}_own_top", f"{key}, held-out, own top-{X.kmain} heads, text donor")
        bank(Ck, Ck.held, res[1][nm.index(f"cty{X.kmain}")], res[2][nm.index(f"cty{X.kmain}")],
             f"E_{key}_country_set", f"{key}, held-out, country top-{X.kmain} heads, text donor")
        save()
        status(f"[{key}] part E done ({time.time() - t_start:.0f} s since start)")

    json.dump(SAMPLES, open(os.path.join(a.out, "samples.json"), "w"), indent=1, ensure_ascii=False)
    META["timing"]["total_s"] = time.time() - t_start
    save()
    status("DONE")


if __name__ == "__main__":
    main()
