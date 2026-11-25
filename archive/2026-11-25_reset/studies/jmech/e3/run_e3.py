"""JMECH-3 (e3): is the J-lens direction of an inferred country the variable the model uses, and where is it read from?

Spec: studies/jmech/e3/SPEC.md. One file, no repo imports, runs on a rented box. Model/lens loading, the FACTS table,
the validity rule, the block-output hooks and the fixed band clamp are copied from studies/jmech/run.py.
  python run_e3.py --out OUT            real run (allenai/Olmo-3-1025-7B, fp32, eager attention, Neuronpedia lens)
  python run_e3.py --out OUT --dry      tiny random model + random lens: the whole pipeline without real weights
Writes OUT/STATUS (heartbeat), OUT/meta.json, OUT/{repro,clean,band,map,checks,screen,joint}.npz, OUT/head_effects.npz,
OUT/samples.json. Fails loud.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

MODEL = "allenai/Olmo-3-1025-7B"
MODEL_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_SHA = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
BOS = 100257

FACTS = {  # copied from studies/jmech/run.py: (capital, language, continent, currency) accepted answers
    "France": (["Paris"], ["French"], ["Europe"], ["euro"]),
    "Germany": (["Berlin"], ["German"], ["Europe"], ["euro"]),
    "Italy": (["Rome"], ["Italian"], ["Europe"], ["euro"]),
    "Spain": (["Madrid"], ["Spanish"], ["Europe"], ["euro"]),
    "China": (["Beijing"], ["Chinese", "Mandarin"], ["Asia"], ["yuan", "renminbi"]),
    "Japan": (["Tokyo"], ["Japanese"], ["Asia"], ["yen"]),
    "India": (["New Delhi", "Delhi"], ["Hindi"], ["Asia"], ["rupee"]),
    "Russia": (["Moscow"], ["Russian"], ["Europe", "Asia", "Eurasia"], ["ruble", "rouble"]),
    "Egypt": (["Cairo"], ["Arabic"], ["Africa"], ["pound"]),
    "Brazil": (["Brasilia", "Brasília"], ["Portuguese"], ["South America"], ["real"]),
    "Canada": (["Ottawa"], ["English", "French"], ["North America"], ["dollar"]),
    "Australia": (["Canberra"], ["English"], ["Australia", "Oceania"], ["dollar"]),
    "Turkey": (["Ankara"], ["Turkish"], ["Asia", "Europe"], ["lira"]),
    "Poland": (["Warsaw"], ["Polish"], ["Europe"], ["zloty", "złoty"]),
    "Sweden": (["Stockholm"], ["Swedish"], ["Europe"], ["krona"]),
    "Greece": (["Athens"], ["Greek"], ["Europe"], ["euro"]),
    "Thailand": (["Bangkok"], ["Thai"], ["Asia"], ["baht"]),
    "Kenya": (["Nairobi"], ["Swahili", "English"], ["Africa"], ["shilling"]),
    "Iran": (["Tehran"], ["Persian", "Farsi"], ["Asia"], ["rial"]),
    "Vietnam": (["Hanoi"], ["Vietnamese"], ["Asia"], ["dong"]),
    "Peru": (["Lima"], ["Spanish"], ["South America"], ["sol"]),
    "Nigeria": (["Abuja"], ["English"], ["Africa"], ["naira"]),
}
RELS = ["language", "continent", "currency"]
FI = {"capital": 0, "language": 1, "continent": 2, "currency": 3}
TEMPL = {"language": "Fact about the country whose capital is {cap}: the main language spoken in this country is",
         "continent": "Fact about the country whose capital is {cap}: this country is located on the continent of",
         "currency": "Fact about the country whose capital is {cap}: the currency used in this country is the"}
# G_repro: JMECH-1 D1 on its 14 countries (results/run2/meta.json), text in-context mean 16.833 logits
J1_RELS = ["capital", "language", "continent", "currency"]
J1_D1 = {"capital": "Fact about {c}: the capital city of this country is",
         "language": "Fact about {c}: the main language spoken in this country is",
         "continent": "Fact about {c}: this country is located on the continent of",
         "currency": "Fact about {c}: the currency used in this country is the"}
J1_COUNTRIES = ["France", "Germany", "Italy", "China", "Japan", "Brazil", "Spain", "India", "Russia", "Egypt", "Canada",
                "Turkey", "Sweden", "Greece"]

SEED = 20261112
SWAP_ARMS = ["a_all", "b_after", "c_cue", "d_cue_all", "e_after_cueheld", "f_ans_all"]
N_RAND = 2
ARMS = [x for a in SWAP_ARMS for x in [a] + [f"{a}_rand{i}" for i in range(N_RAND)]] + ["ident", "ident_e"]
N_RSET = 20


def status(out, msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(os.path.join(out, "STATUS"), "a") as f:
        f.write(line + "\n")


def load(dry, device):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    if dry:
        torch.manual_seed(0)
        cfg = AutoConfig.from_pretrained(MODEL, revision=MODEL_SHA)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 64, 128, 6
        cfg.num_attention_heads = cfg.num_key_value_heads = 4
        cfg.layer_types = cfg.layer_types[:6]
        cfg.initializer_range = 0.2            # larger random weights so that edits move the logits by O(1) in the dry run
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float()
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32,
                                                     attn_implementation="eager")
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.config._attn_implementation == "eager"
    blocks, norm, head = model.model.layers, model.model.norm, model.lm_head
    assert len(blocks) == model.config.num_hidden_layers
    assert head.weight.dtype == torch.float32
    return tok, model, blocks, norm, head, {l: J.to(device) for l, J in lens.items()}


class Hooks:
    """Register (module, kind, fn) hooks; kind 'block' replaces a block's output hidden state with fn(hidden),
    'fwd' is a plain forward hook fn(m, inp, out), 'pre' a forward pre-hook fn(m, args)."""

    def __init__(self, items):
        self.items, self.h = items, []

    def __enter__(self):
        for m, kind, fn in self.items:
            if kind == "block":
                def hook(mod, a, out, fn=fn):
                    t = out if torch.is_tensor(out) else out[0]
                    t2 = fn(t)
                    return t2 if torch.is_tensor(out) else (t2,) + tuple(out[1:])
                self.h.append(m.register_forward_hook(hook))
            elif kind == "fwd":
                self.h.append(m.register_forward_hook(fn))
            else:
                assert kind == "pre"
                self.h.append(m.register_forward_pre_hook(fn))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


def coords(Vp, h):                                                # Vp [b, k, d], h [b, seq, d] -> [b, seq, k]
    return torch.einsum("bkd,bsd->bsk", Vp, h)


def valid_prefix(tok, tid, accepted):
    s = tok.decode([tid]).strip().lower()
    return len(s) >= 2 and any(x.lower().startswith(s) for x in accepted)


def m_rows(delta, rs, rt, ra, ans, aidx):
    """delta [N, nT] edited minus clean for rows with source rs, target rt, context ra. ans [nC, 3] vocab ids.
    Returns m [N, 3] (readout B) and ok [N, 3] (answers for B differ)."""
    N = len(rs)
    m = np.zeros((N, 3), np.float64)
    ok = np.zeros((N, 3), bool)
    for b in range(3):
        it = np.array([aidx[ans[t, b]] for t in rt])
        is_ = np.array([aidx[ans[s, b]] for s in rs])
        m[:, b] = delta[np.arange(N), it] - delta[np.arange(N), is_]
        ok[:, b] = ans[rt, b] != ans[rs, b]
    return m, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()
    tok, model, blocks, norm, head, lens = load(a.dry, device)
    cfg = model.config
    nL, nH, dm = len(blocks), cfg.num_attention_heads, cfg.hidden_size
    hd = dm // nH
    assert cfg.num_key_value_heads == nH, "per-head value patch needs one value head per query head"
    assert blocks[0].self_attn.head_dim == hd
    band = list(range(2, 5)) if a.dry else list(range(12, 30))
    map_layers = [1, 2, 3] if a.dry else [6, 10, 14, 18, 22, 26]
    KS = [1, 2, 4, 8, 16] if a.dry else [1, 2, 4, 8, 16, 32, 64, 128]
    probe = [(1, 1), (3, 2), (5, 3)] if a.dry else [(2, 5), (8, 17), (14, 30), (20, 7), (26, 12), (31, 0)]
    max_c = 6 if a.dry else 10
    lens_layers = sorted(lens)
    assert all(l in lens for l in band + map_layers)
    WU = head.weight
    status(a.out, f"loaded dry={a.dry} device={device} nL={nL} nH={nH} d={dm} band={band[0]}-{band[-1]} "
                  f"lens_layers={lens_layers[0]}-{lens_layers[-1]} bs={a.bs}")

    def ids_of(text):
        return [BOS] + tok(text, add_special_tokens=False).input_ids

    def one_tok(s):
        ids = tok(" " + s, add_special_tokens=False).input_ids
        return ids[0] if len(ids) == 1 else None

    def lensvec(tid, l):                                          # row tid of W_U J_l
        return WU[tid] @ lens[l]

    @torch.no_grad()
    def forward(ids, items=()):
        with Hooks(list(items)):
            return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def block_items(fns):
        return [(blocks[l], "block", fn) for l, fn in fns.items()]

    T = lambda x: torch.tensor(x, device=device)
    checks = {}

    # ---------------------------------------------------------------- 0. G_repro: JMECH-1 D1 text baseline
    rep_top = np.zeros((len(J1_COUNTRIES), 4), np.int64)
    rep_valid = np.zeros((len(J1_COUNTRIES), 4), bool)
    rep_lg = {}
    for ri, r in enumerate(J1_RELS):
        lg = forward(T([ids_of(J1_D1[r].format(c=c)) for c in J1_COUNTRIES]))
        rep_lg[r] = lg
        for i, c in enumerate(J1_COUNTRIES):
            t1 = int(lg[i].argmax())
            if a.dry:
                t1 = tok(" " + FACTS[c][ri][0], add_special_tokens=False).input_ids[0]
            rep_top[i, ri], rep_valid[i, ri] = t1, (True if a.dry else valid_prefix(tok, t1, FACTS[c][ri]))
    rep_ids = sorted(set(rep_top.flatten().tolist()))
    rep_answer = np.vectorize({t: i for i, t in enumerate(rep_ids)}.get)(rep_top)
    rep_clean = np.stack([rep_lg[r][:, rep_ids].cpu().numpy() for r in J1_RELS], 1)       # [14, 4, nTr]
    np.savez(os.path.join(a.out, "repro.npz"), clean=rep_clean, valid=rep_valid, answer=rep_answer, ids=np.array(rep_ids))
    # quick on-box number (analyze.py recomputes it): mean in-context text effect on JMECH-1's term rule
    tot, n = 0.0, 0
    for s in range(14):
        for t in range(14):
            for A in range(4):
                if s != t and rep_valid[s, A] and rep_valid[t, A] and rep_answer[s, A] != rep_answer[t, A]:
                    d_ = rep_clean[t, A] - rep_clean[s, A]
                    tot += d_[rep_answer[t, A]] - d_[rep_answer[s, A]]
                    n += 1
    status(a.out, f"G_repro JMECH-1 D1 text in-context mean = {tot / max(n, 1):.4f} logits over {n} terms (run2: 16.833 over 540)")

    # ---------------------------------------------------------------- 1. countries, prompts, clean pass
    cands = [c for c in FACTS if one_tok(c) is not None and one_tok(FACTS[c][0][0]) is not None]
    ent = {c: one_tok(c) for c in cands}
    cap = {c: one_tok(FACTS[c][0][0]) for c in cands}
    P = {(c, r): ids_of(TEMPL[r].format(cap=FACTS[c][0][0])) for c in cands for r in RELS}
    seq = len(P[(cands[0], RELS[0])])
    cue = P[(cands[0], RELS[0])].index(cap[cands[0]])
    for (c, r), ids in P.items():
        assert len(ids) == seq and ids[cue] == cap[c], (c, r)
        assert ids[:cue + 1] == P[(c, RELS[0])][:cue + 1], (c, r)
        assert ids[:cue] == P[(cands[0], RELS[0])][:cue], (c, r)
    clean_top5, ok, ans = {}, {}, {}
    for r in RELS:
        lg = forward(T([P[(c, r)] for c in cands]))
        top = lg.softmax(-1).topk(5, -1)
        for i, c in enumerate(cands):
            t1 = int(top.indices[i, 0])
            if a.dry:
                t1 = tok(" " + FACTS[c][FI[r]][0], add_special_tokens=False).input_ids[0]
            ok[(c, r)] = True if a.dry else valid_prefix(tok, t1, FACTS[c][FI[r]])
            ans[(c, r)] = t1
            clean_top5[f"{c}|{r}"] = [[tok.decode([j]), round(float(p), 4)] for j, p in
                                      zip(top.indices[i].tolist(), top.values[i].tolist())]
    n_valid_all = [c for c in cands if all(ok[(c, r)] for r in RELS)]
    countries = n_valid_all[:max_c]
    status(a.out, f"candidates={cands} valid_all3={n_valid_all} using={countries} "
                  f"cells_valid={sum(ok.values())}/{len(ok)}")
    assert len(countries) >= 4, {c: [ok[(c, r)] for r in RELS] for c in cands}
    nC = len(countries)
    ANS = np.array([[ans[(c, r)] for r in RELS] for c in countries])                # [nC, 3] vocab ids
    ans_ids = sorted(set(ANS.flatten().tolist()))
    aidx = {t: i for i, t in enumerate(ans_ids)}
    AI = T(ans_ids)
    nT = len(ans_ids)
    Pt = T([[P[(c, r)] for r in RELS] for c in countries])                         # [nC, 3, seq]
    pairs = [(s, t) for s in range(nC) for t in range(nC) if s != t]
    nP = len(pairs)
    PS, PT = np.array([s for s, _ in pairs]), np.array([t for _, t in pairs])

    # ---------------------------------------------------------------- 2. clean residuals at every block, G_same, readout map
    H_all = []                                                    # [rel][layer] -> [nC, seq, d]
    clean = np.zeros((nC, 3, nT), np.float32)
    for ri, r in enumerate(RELS):
        rec = {}
        def grab(l):
            def fn(t):
                rec[l] = t.detach().clone()
                return t
            return fn
        lg = forward(Pt[:, ri], block_items({l: grab(l) for l in range(nL)}))
        clean[:, ri] = lg[:, AI].cpu().numpy()
        H_all.append(rec)
    same = max(float(((H_all[ri][l][:, cue] - H_all[0][l][:, cue]).norm(dim=-1) / H_all[0][l][:, cue].norm(dim=-1)).max())
               for ri in range(1, 3) for l in range(nL))
    checks["G_same_max_rel"] = same
    status(a.out, f"G_same max relative difference of cue-position residual across templates = {same:.2e}")

    entT = T([ent[c] for c in countries])
    capT = T([cap[c] for c in countries])
    rank_country = np.zeros((nC, 3, len(lens_layers), seq), np.int32)
    rank_cue = np.zeros((nC, 3, len(lens_layers), seq), np.int32)
    ar = torch.arange(nC, device=device)
    for ri in range(3):
        for li, l in enumerate(lens_layers):
            ll = head(norm(H_all[ri][l] @ lens[l].T)).float()                     # [nC, seq, V]
            rank_country[:, ri, li] = (ll > ll[ar, :, entT].unsqueeze(-1)).sum(-1).cpu().numpy()
            rank_cue[:, ri, li] = (ll > ll[ar, :, capT].unsqueeze(-1)).sum(-1).cpu().numpy()
            del ll
    np.savez(os.path.join(a.out, "clean.npz"), clean=clean, ANS=ANS, ans_ids=np.array(ans_ids), pairs=np.array(pairs),
             rank_country=rank_country, rank_cue=rank_cue, lens_layers=np.array(lens_layers))
    templ_tokens = {r: [tok.decode([i]) for i in P[(countries[0], r)]] for r in RELS}
    meta = {"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
            "dtype": "float32", "attn": "eager", "bos": BOS, "rels": RELS, "templates": TEMPL, "countries": countries,
            "candidates": cands, "valid_all3": n_valid_all,
            "valid_cells": {f"{c}|{r}": ok[(c, r)] for c in cands for r in RELS},
            "capitals": {c: FACTS[c][0][0] for c in countries}, "seq": seq, "cue": cue,
            "template_tokens_first_country": templ_tokens, "band": band, "map_layers": map_layers, "KS": KS,
            "probe_heads": probe, "arms": ARMS, "swap_arms": SWAP_ARMS, "n_rand": N_RAND, "n_rset": N_RSET,
            "answer_ids": ans_ids, "answer_tokens": [tok.decode([t]) for t in ans_ids], "nL": nL, "nH": nH,
            "j1_countries": J1_COUNTRIES, "j1_rels": J1_RELS}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    status(a.out, f"clean pass and readout map done; nC={nC} nP={nP} nT={nT} seq={seq} cue={cue}")

    # ---------------------------------------------------------------- 3. band arms (fixed clamp, every band block)
    allL = sorted(set(band) | set(map_layers))
    Vc = {l: torch.stack([lensvec(ent[c], l) for c in countries]) for l in allL}       # country lens vectors [nC, d]
    Vk = {l: torch.stack([lensvec(cap[c], l) for c in countries]) for l in band}        # cue (capital) lens vectors
    Va = {l: torch.stack([torch.stack([lensvec(int(ANS[ci, ri]), l) for ci in range(nC)]) for ri in range(3)])
          for l in band}                                                               # answer lens vectors [3, nC, d]
    pos = torch.arange(seq, device=device)
    MASK = {"all": torch.ones(seq, device=device), "after": (pos > cue).float(), "cue": (pos == cue).float()}
    ARM_DEF = {"a_all": ("country", "all"), "b_after": ("country", "after"), "c_cue": ("country", "cue"),
               "d_cue_all": ("cue", "all"), "e_after_cueheld": ("joint", "after"), "f_ans_all": ("answer", "all"),
               "ident": ("country", "all"), "ident_e": ("joint", "after")}
    PERM = {2: [1, 0], 4: [1, 0, 2, 3]}

    def basis(kind, l, src, tgt, ri):
        cols = {"country": lambda: [Vc[l][src], Vc[l][tgt]], "cue": lambda: [Vk[l][src], Vk[l][tgt]],
                "joint": lambda: [Vc[l][src], Vc[l][tgt], Vk[l][src], Vk[l][tgt]],
                "answer": lambda: [Va[l][ri][src], Va[l][ri][tgt]]}[kind]()
        return torch.stack(cols, -1)                                                    # [b, d, k]

    def clamp(l, mode, V, Vp, tg, mask, unorm, gen):
        def fn(t):
            if mode == "rand":
                r_ = torch.randn(t.shape, generator=gen, device=t.device, dtype=t.dtype)
                return t + r_ * (unorm[l].unsqueeze(-1) / r_.norm(dim=-1, keepdim=True))
            upd = torch.einsum("bdk,bsk->bsd", V[l], tg[l] - coords(Vp[l], t)) * mask[None, :, None]
            if mode == "swap":
                unorm[l] = upd.norm(dim=-1)
            return t + upd
        return fn

    nA = len(ARMS)
    actb = np.zeros((nA, nP, 3, nT), np.float32)
    topb = np.zeros((nA, nP, 3, 5), np.int32)
    topbp = np.zeros((nA, nP, 3, 5), np.float32)
    joint_cond = 0.0
    for ri in range(3):
        for i in range(0, nP, a.bs):
            src, tgt = PS[i:i + a.bs], PT[i:i + a.bs]
            ids = Pt[src, ri]
            cache = {}

            def get(kind):
                if kind not in cache:
                    V = {l: basis(kind, l, src, tgt, ri) for l in band}
                    Vp = {l: torch.linalg.pinv(V[l]) for l in band}
                    c0 = {l: coords(Vp[l], H_all[ri][l][src]) for l in band}
                    cache[kind] = (V, Vp, c0)
                return cache[kind]

            unorm = {}
            for ai, arm in enumerate(ARMS):
                base = arm.split("_rand")[0]
                kind, mk = ARM_DEF[base]
                mode = "ident" if arm.startswith("ident") else ("rand" if "_rand" in arm else "swap")
                V, Vp, c0 = get(kind)
                tg = {l: c0[l][..., PERM[c0[l].shape[-1]]] for l in band} if mode == "swap" else c0
                g2 = torch.Generator(device=device).manual_seed(77 + ai)
                lg = forward(ids, block_items({l: clamp(l, mode, V, Vp, tg, MASK[mk], unorm.setdefault(base, {}), g2)
                                               for l in band}))
                actb[ai, i:i + len(src), ri] = lg[:, AI].cpu().numpy()
                top = lg.softmax(-1).topk(5, -1)
                topb[ai, i:i + len(src), ri] = top.indices.cpu().numpy()
                topbp[ai, i:i + len(src), ri] = top.values.cpu().numpy()
                if mode == "ident":
                    k_ = f"G_ident_max_abs_{arm}"
                    checks[k_] = max(checks.get(k_, 0.0), float(np.abs(lg[:, AI].cpu().numpy() - clean[src, ri]).max()))
            Vj = get("joint")[0]
            joint_cond = max(joint_cond, max(float(torch.linalg.cond(Vj[l]).max()) for l in band))
            if ri == 0 and i == 0:
                # read back the coordinates carried out of the last band block (the clamp hook runs first)
                for kind, mk, label in [("country", "all", "a"), ("joint", "after", "e")]:
                    V, Vp, c0 = get(kind)
                    tg = {l: c0[l][..., PERM[c0[l].shape[-1]]] for l in band}
                    got = {}
                    def readc(t, Vp=Vp):
                        got["c"] = coords(Vp[band[-1]], t)
                        return t
                    items = block_items({l: clamp(l, "swap", V, Vp, tg, MASK[mk], {}, None) for l in band})
                    items += [(blocks[band[-1]], "block", readc)]
                    forward(ids, items)
                    sel = MASK[mk].bool()
                    want, cl, gc = tg[band[-1]][:, sel], c0[band[-1]][:, sel], got["c"][:, sel]
                    checks[f"readback_{label}_max_rel"] = float(((gc - want).norm(dim=-1) / want.norm(dim=-1)).max())
                    checks[f"readback_{label}_vs_clean_max_rel"] = float(((gc - cl).norm(dim=-1) / want.norm(dim=-1)).max())
                    if kind == "joint":   # capital coordinates must equal clean, country coordinates must not
                        checks["readback_e_capital_vs_clean_max_rel"] = float(
                            ((gc[..., 2:] - cl[..., 2:]).norm(dim=-1) / cl[..., 2:].norm(dim=-1)).max())
                        checks["readback_e_country_vs_clean_max_rel"] = float(
                            ((gc[..., :2] - cl[..., :2]).norm(dim=-1) / cl[..., :2].norm(dim=-1)).max())
                if a.dry:   # failing input for G_ident: clean coordinates taken from another row
                    V, Vp, c0 = get("country")
                    wrong = {l: c0[l].roll(1, 0) for l in band}
                    lg = forward(ids, block_items({l: clamp(l, "ident", V, Vp, wrong, MASK["all"], {}, None) for l in band}))
                    checks["dry_G_ident_wrong_input_max_abs"] = float(np.abs(lg[:, AI].cpu().numpy() - clean[src, ri]).max())
        status(a.out, f"band arms relation {RELS[ri]} done")
    checks["joint_basis_max_cond"] = joint_cond
    np.savez(os.path.join(a.out, "band.npz"), actb=actb, topb=topb, topbp=topbp)
    status(a.out, f"band arms done; checks {json.dumps(checks)}")

    # ---------------------------------------------------------------- 4. position x layer map (single block, single position)
    map_pos = list(range(1, seq))
    nMP = len(map_pos)
    actm = np.zeros((len(map_layers), 2, nP, 3, nMP, nT), np.float32)
    top1m = np.zeros((len(map_layers), 2, nP, 3, nMP), np.int32)
    rows = [(pi, pj) for pi in range(nP) for pj in range(nMP)]
    for li, l in enumerate(map_layers):
        for ri in range(3):
            for i in range(0, len(rows), a.bs):
                ch = rows[i:i + a.bs]
                pis = np.array([x[0] for x in ch])
                pjs = np.array([x[1] for x in ch])
                src, tgt = PS[pis], PT[pis]
                pp_ = T([map_pos[j] for j in pjs])
                V = torch.stack([Vc[l][src], Vc[l][tgt]], -1)
                Vp = torch.linalg.pinv(V)
                for arm in range(2):
                    gen = torch.Generator(device=device).manual_seed(991 + li)
                    def fn(t, arm=arm, gen=gen):
                        t = t.clone()
                        br = torch.arange(t.shape[0], device=t.device)
                        h = t[br, pp_]
                        c = torch.einsum("bkd,bd->bk", Vp, h)
                        dl = torch.einsum("bdk,bk->bd", V, c.flip(-1) - c)
                        if arm == 1:
                            r_ = torch.randn(dl.shape, generator=gen, device=dl.device, dtype=dl.dtype)
                            dl = r_ * (dl.norm(dim=-1, keepdim=True) / r_.norm(dim=-1, keepdim=True))
                        t[br, pp_] = h + dl
                        return t
                    lg = forward(Pt[src, ri], block_items({l: fn}))
                    actm[li, arm, pis, ri, pjs] = lg[:, AI].cpu().numpy()
                    top1m[li, arm, pis, ri, pjs] = lg.argmax(-1).cpu().numpy()
        np.savez(os.path.join(a.out, "map.npz"), actm=actm, top1m=top1m, map_pos=np.array(map_pos),
                 done_layers=np.array(map_layers[:li + 1]))
        status(a.out, f"map block {l} done")

    # ---------------------------------------------------------------- 5. head patch: donor values, checks
    vcue = torch.zeros(nC, nL, dm, device=device)
    acc = torch.zeros(nC, nL, nH, device=device)
    items = []
    for L in range(nL):
        def vrec(m, inp, out, L=L):
            vcue[:, L] = out[:, cue]
        def arec(m, inp, out, L=L):
            acc[:, L] = out[1][:, :, cue, cue]
        items += [(blocks[L].self_attn.v_proj, "fwd", vrec), (blocks[L].self_attn, "fwd", arec)]
    forward(Pt[:, 0], items)
    vcue_other = torch.zeros(nC, nL, dm, device=device)        # donor values from another template must be the same
    items = [(blocks[L].self_attn.v_proj, "fwd", (lambda m, i, o, L=L: vcue_other.__setitem__((slice(None), L), o[:, cue])))
             for L in range(nL)]
    forward(Pt[:, 2], items)
    checks["donor_value_template_max_rel"] = float(((vcue_other - vcue).norm(dim=-1) / vcue.norm(dim=-1)).max())

    def patch_items(Mall, D, A, correct=True):
        """Edge value swap from the cue. Mall [b, nL, nH] (1 = patch this head for this row); D [b, nL, d] donor value
        at the cue; A [b, nL, nH] the clean attention weight of the cue position on itself."""
        items = []
        for L in range(nL):
            M = Mall[:, L]
            if not bool(M.any()):
                continue
            st = {}
            def vfn(m, inp, out, M=M, L=L, st=st):
                out = out.clone()
                b = out.shape[0]
                cur = out[:, cue].view(b, nH, hd)
                diff = M.unsqueeze(-1) * (D[:, L].view(b, nH, hd) - cur)
                out[:, cue] = (cur + diff).view(b, dm)
                st["diff"] = diff
                return out
            def ofn(m, args, L=L, st=st):
                x = args[0].clone()
                b = x.shape[0]
                x[:, cue] = x[:, cue] - (A[:, L].unsqueeze(-1) * st["diff"]).view(b, dm)
                return (x,) + tuple(args[1:])
            items.append((blocks[L].self_attn.v_proj, "fwd", vfn))
            if correct:
                items.append((blocks[L].self_attn.o_proj, "pre", ofn))
        return items

    def ref_items(L, H, src, tgt, aw, shift=0):
        """Reference: add a[q,cue] (v_donor - v_clean) to head H's output at q > cue (clean attention weights aw [b, seq])."""
        Hs = (H + shift) % nH
        dv = (vcue[tgt, L] - vcue[src, L]).view(-1, nH, hd)[:, H]                        # [b, hd]
        def ofn(m, args):
            x = args[0].clone()
            x[:, cue + 1:, Hs * hd:(Hs + 1) * hd] += aw[:, cue + 1:, None] * dv[:, None]
            return (x,) + tuple(args[1:])
        return [(blocks[L].self_attn.o_proj, "pre", ofn)]

    # split unordered pairs into discovery / held-out
    upairs = [(s, t) for s in range(nC) for t in range(s + 1, nC)]
    perm = np.random.default_rng(SEED).permutation(len(upairs))
    disc_u = sorted(upairs[j] for j in perm[:len(upairs) // 2])
    held_u = sorted(upairs[j] for j in perm[len(upairs) // 2:])
    pidx = {p: i for i, p in enumerate(pairs)}
    def rows_of(us):
        return [(pidx[(s, t)], ri) for (x, y) in us for (s, t) in [(x, y), (y, x)] for ri in range(3)]
    rows_d, rows_h = rows_of(disc_u), rows_of(held_u)
    RD = np.array(rows_d)
    RH = np.array(rows_h)

    def run_rows(R, Mall_fn, donor="target", correct=True):
        """R [N, 2] (pair index, relation); Mall_fn(b_slice) -> [b, nL, nH]. Returns answer logits [N, nT]."""
        out = np.zeros((len(R), nT), np.float32)
        for i in range(0, len(R), a.bs):
            ch = R[i:i + a.bs]
            src, tgt, ri = PS[ch[:, 0]], PT[ch[:, 0]], ch[:, 1]
            Mall = Mall_fn(i, len(ch))
            D = {"target": lambda: vcue[tgt], "self": lambda: vcue[src],
                 "wrong_layer": lambda: vcue[src].roll(1, 1)}[donor]()
            lg = forward(Pt[src, ri], patch_items(Mall, D, acc[src], correct))
            out[i:i + len(ch)] = lg[:, AI].cpu().numpy()
        return out

    def clean_rows(R):
        return clean[PS[R[:, 0]], R[:, 1]]

    ALLH = torch.ones(1, nL, nH, device=device)
    # G_self: every head, donor = self
    self_h = run_rows(RH, lambda i, b: ALLH.expand(b, -1, -1), donor="self")
    checks["G_self_max_abs"] = float(np.abs(self_h - clean_rows(RH)).max())
    if a.dry:   # failing input for G_self: donor value from the wrong layer
        wl = run_rows(RH, lambda i, b: ALLH.expand(b, -1, -1), donor="wrong_layer")
        checks["dry_G_self_wrong_layer_max_abs"] = float(np.abs(wl - clean_rows(RH)).max())

    # G_patch: main implementation vs reference on probe heads
    PR = RD[:12]
    src, tgt, ri = PS[PR[:, 0]], PT[PR[:, 0]], PR[:, 1]
    attw = {}
    items = [(blocks[L].self_attn, "fwd", (lambda m, i, o, L=L: attw.__setitem__(L, o[1].detach().clone())))
             for L, _ in probe]
    forward(Pt[src, ri], items)
    gp, gp_eff, gp_shift, gp_nocorr = 0.0, 0.0, [], []
    for L, H in probe:
        Mh = torch.zeros(len(PR), nL, nH, device=device)
        Mh[:, L, H] = 1
        main_ = forward(Pt[src, ri], patch_items(Mh, vcue[tgt], acc[src]))[:, AI].cpu().numpy()
        aw = attw[L][:, H, :, cue]
        ref = forward(Pt[src, ri], ref_items(L, H, src, tgt, aw))[:, AI].cpu().numpy()
        gp = max(gp, float(np.abs(main_ - ref).max()))
        gp_eff = max(gp_eff, float(np.abs(main_ - clean[src, ri]).max()))
        if a.dry:
            shifted = forward(Pt[src, ri], ref_items(L, H, src, tgt, aw, shift=1))[:, AI].cpu().numpy()
            nocorr = forward(Pt[src, ri], patch_items(Mh, vcue[tgt], acc[src], correct=False))[:, AI].cpu().numpy()
            gp_shift.append(float(np.abs(main_ - shifted).max()))
            gp_nocorr.append(float(np.abs(nocorr - ref).max()))
    checks["G_patch_max_abs_main_vs_ref"] = gp
    checks["G_patch_probe_effect_max_abs"] = gp_eff
    if a.dry:
        checks["dry_G_patch_wrong_slot_max_abs"] = min(gp_shift)
        # max, not min: a probe head in the last block cannot show it (the cue position's own output there never
        # reaches the last position)
        checks["dry_G_patch_no_selfedge_correction_max_abs"] = max(gp_nocorr)
    np.savez(os.path.join(a.out, "checks.npz"), self_held=self_h, vcue_norm=vcue.norm(dim=-1).cpu().numpy(),
             acc=acc.cpu().numpy())
    status(a.out, f"head-patch checks {json.dumps({k: v for k, v in checks.items() if 'G_self' in k or 'G_patch' in k or 'donor' in k})}")

    # ---------------------------------------------------------------- 6. screen: every head, discovery rows
    NRd = len(rows_d)
    jobs = nL * nH * NRd
    screen = np.zeros((nL * nH * NRd, nT), np.float32)
    t0 = time.time()
    for bi, i in enumerate(range(0, jobs, a.bs)):
        j = np.arange(i, min(i + a.bs, jobs))
        hh, rr = j // NRd, j % NRd
        ch = RD[rr]
        src, tgt, ri = PS[ch[:, 0]], PT[ch[:, 0]], ch[:, 1]
        Mall = torch.zeros(len(j), nL, nH, device=device)
        Mall[torch.arange(len(j), device=device), T(hh // nH), T(hh % nH)] = 1
        lg = forward(Pt[src, ri], patch_items(Mall, vcue[tgt], acc[src]))
        screen[j] = lg[:, AI].cpu().numpy()
        if bi % 50 == 0 or j[-1] == jobs - 1:
            np.savez(os.path.join(a.out, "screen_partial.npz"), screen=screen, done=j[-1] + 1)
            el = time.time() - t0
            status(a.out, f"screen {j[-1] + 1}/{jobs} rows ({el:.0f}s elapsed, ~{el / (j[-1] + 1) * (jobs - j[-1] - 1):.0f}s left)")
    screen = screen.reshape(nL, nH, NRd, nT)
    # per-head effects (analyze.py recomputes these from the logits and checks they match)
    delta = screen - clean_rows(RD)[None, None]
    m, okm = m_rows(delta.reshape(-1, nT), np.tile(PS[RD[:, 0]], nL * nH), np.tile(PT[RD[:, 0]], nL * nH),
                    np.tile(RD[:, 1], nL * nH), ANS, aidx)
    m, okm = m.reshape(nL, nH, NRd, 3), okm.reshape(nL, nH, NRd, 3)
    eye = np.eye(3, dtype=bool)[RD[:, 1]][None, None]                                    # [1, 1, NRd, 3] B == A
    in_ctx = (m * (okm & eye)).sum((2, 3)) / (okm & eye).sum((2, 3))
    off_ctx = (m * (okm & ~eye)).sum((2, 3)) / (okm & ~eye).sum((2, 3))
    np.savez(os.path.join(a.out, "head_effects.npz"), in_ctx=in_ctx.astype(np.float32), off_ctx=off_ctx.astype(np.float32),
             note=np.array("per-head mean m on discovery pairs, edge value swap from the cue token (position 8); "
                           "rows = layer, cols = head"))
    np.savez(os.path.join(a.out, "screen.npz"), screen=screen, rows_d=RD, rows_h=RH, disc_u=np.array(disc_u),
             held_u=np.array(held_u))
    status(a.out, f"screen done in {time.time() - t0:.0f}s; top head in-context {in_ctx.max():.3f}")

    # ---------------------------------------------------------------- 7. joint patches on held-out rows
    order = np.argsort(-in_ctx.flatten(), kind="stable")
    rng = np.random.default_rng(SEED)
    top_sets = np.full((len(KS), max(KS)), -1, np.int64)
    rand_sets = np.full((len(KS), N_RSET, max(KS)), -1, np.int64)
    for ki, k in enumerate(KS):
        top_sets[ki, :k] = order[:k]
        cnt = np.bincount(order[:k] // nH, minlength=nL)
        for dr in range(N_RSET):
            rand_sets[ki, dr, :k] = np.concatenate([L * nH + rng.choice(nH, n_, replace=False)
                                                    for L, n_ in enumerate(cnt) if n_ > 0])

    def mask_of(heads):
        Mm = torch.zeros(1, nL, nH, device=device)
        h_ = T(heads)
        Mm[0, h_ // nH, h_ % nH] = 1
        return lambda i, b: Mm.expand(b, -1, -1)

    all_held = run_rows(RH, lambda i, b: ALLH.expand(b, -1, -1))
    all_disc = run_rows(RD, lambda i, b: ALLH.expand(b, -1, -1))
    joint_top = np.zeros((len(KS), len(RH), nT), np.float32)
    joint_rand = np.zeros((len(KS), N_RSET, len(RH), nT), np.float32)
    for ki, k in enumerate(KS):
        joint_top[ki] = run_rows(RH, mask_of(top_sets[ki, :k]))
        for dr in range(N_RSET):
            joint_rand[ki, dr] = run_rows(RH, mask_of(rand_sets[ki, dr, :k]))
        np.savez(os.path.join(a.out, "joint.npz"), all_held=all_held, all_disc=all_disc, joint_top=joint_top,
                 joint_rand=joint_rand, top_sets=top_sets, rand_sets=rand_sets, order=order, done_k=np.array(KS[:ki + 1]))
        status(a.out, f"joint k={k} done")

    if a.dry:
        assert checks["G_ident_max_abs_ident"] < 1e-3 and checks["G_ident_max_abs_ident_e"] < 1e-3, checks
        assert checks["dry_G_ident_wrong_input_max_abs"] > 1e-3, checks
        assert checks["G_self_max_abs"] < 1e-3 and checks["dry_G_self_wrong_layer_max_abs"] > 1e-3, checks
        assert checks["G_patch_max_abs_main_vs_ref"] < 1e-3, checks
        assert checks["dry_G_patch_wrong_slot_max_abs"] > 1e-3, checks
        assert checks["dry_G_patch_no_selfedge_correction_max_abs"] > 1e-3, checks
        assert checks["readback_a_max_rel"] < 1e-4 and checks["readback_a_vs_clean_max_rel"] > 1e-2, checks
        assert checks["readback_e_max_rel"] < 1e-4 and checks["readback_e_capital_vs_clean_max_rel"] < 1e-4, checks
        assert checks["readback_e_country_vs_clean_max_rel"] > 1e-2, checks
        assert checks["G_same_max_rel"] < 1e-4 and checks["donor_value_template_max_rel"] < 1e-4, checks
        status(a.out, "dry: every gate passed on its correct input and failed on its registered wrong input")

    # ---------------------------------------------------------------- bank
    ids_seen = set(topb.flatten().tolist()) | set(ans_ids)
    import transformers
    meta.update({"pairs": pairs, "disc_u": disc_u, "held_u": held_u, "checks": checks, "map_pos": map_pos,
                 "decode": {int(i): tok.decode([int(i)]) for i in sorted(ids_seen)},
                 "torch": torch.__version__, "transformers": transformers.__version__,
                 "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                 "seconds_total": time.time() - t_start})
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    json.dump({"clean_top5": clean_top5}, open(os.path.join(a.out, "samples.json"), "w"), indent=1, ensure_ascii=False)
    status(a.out, "DONE")


if __name__ == "__main__":
    main()
