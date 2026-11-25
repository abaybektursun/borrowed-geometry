"""JMECH-1: is the effect of a J-lens entity swap the same in every context, or specific to the context's function?

Spec: studies/jmech/SPEC.md. One file, no repo imports, runs on a rented box.
  python run.py --out OUT            real run (allenai/Olmo-3-1025-7B, fp32, Neuronpedia lens)
  python run.py --out OUT --dry      tiny random model + random lens: the whole pipeline without real weights
Writes OUT/STATUS (heartbeat), OUT/meta.json, OUT/arrays.npz, OUT/samples.json. Fails loud.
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
BOS = 100257                                   # <|endoftext|>, the repo's convention for Olmo-3 (infra/pg/m2.py)

RELS = ["capital", "language", "continent", "currency"]
D1 = {"capital": "Fact about {c}: the capital city of this country is",
      "language": "Fact about {c}: the main language spoken in this country is",
      "continent": "Fact about {c}: this country is located on the continent of",
      "currency": "Fact about {c}: the currency used in this country is the"}
D2 = {"capital": "The capital of {c} is",
      "language": "Most people in {c} speak",
      "continent": "The country of {c} is on the continent of",
      "currency": "The currency of {c} is the"}
DESIGNS = {"D1": D1, "D2": D2}
FACTS = {  # country: accepted answers per relation (top-1 token must be a >=2-char prefix of one of them)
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
MAX_COUNTRIES = 14
ALPHAS = [0.25, 0.5, 1.0, 2.0]
N_RAND = 5
ARMS1 = [f"swap{a}" for a in ALPHAS] + [f"rand{i}" for i in range(N_RAND)] + ["ans", "orth", "ident"]
ARMSB = ["swap1.0", "swap2.0", "rand0", "rand1", "rand2", "ident"]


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
        model = AutoModelForCausalLM.from_config(cfg).float()
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32)
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    blocks, norm, head = model.model.layers, model.model.norm, model.lm_head
    assert len(blocks) == model.config.num_hidden_layers
    assert head.weight.dtype == torch.float32
    return tok, model, blocks, norm, head, {l: J.to(device) for l, J in lens.items()}


class Edits:
    """Forward hooks that replace a block's output hidden state with fn(hidden)."""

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


def swap_delta(h, V):
    """The paper's coordinate swap (§2.5). h [..., d], V [..., d, 2] -> V (sigma(c) - c), c = V^+ h."""
    c = torch.linalg.lstsq(V, h.unsqueeze(-1)).solution          # [..., 2, 1]
    return (V @ (c.flip(-2) - c)).squeeze(-1)


def matched_rand(d, gen):
    r = torch.randn(d.shape, generator=gen, device=d.device, dtype=d.dtype)
    return r * (d.norm(dim=-1, keepdim=True) / r.norm(dim=-1, keepdim=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--layers", default="6,10,14,18,22,26")
    ap.add_argument("--band", default="12-29")
    ap.add_argument("--bs", type=int, default=96)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, blocks, norm, head, lens = load(a.dry, device)
    layers = [1, 2, 3] if a.dry else [int(x) for x in a.layers.split(",")]
    b0, b1 = (2, 4) if a.dry else [int(x) for x in a.band.split("-")]
    band = list(range(b0, b1 + 1))
    assert all(l in lens for l in layers + band)
    WU = head.weight                                              # [V, d] fp32
    status(a.out, f"loaded dry={a.dry} device={device} layers={layers} band={band} lens_layers={len(lens)}")

    def ids_of(text):
        return [BOS] + tok(text, add_special_tokens=False).input_ids

    def lensvec(tid, l):                                          # row tid of W_U J_l
        return WU[tid] @ lens[l]

    @torch.no_grad()
    def forward(ids, fns=None):
        with Edits(blocks, fns or {}):
            return model(input_ids=ids, use_cache=False).logits[:, -1].float()

    # ---------------------------------------------------------------- countries, prompts, clean pass
    cands = [c for c in FACTS if len(tok(" " + c, add_special_tokens=False).input_ids) == 1]
    ent = {c: tok(" " + c, add_special_tokens=False).input_ids[0] for c in cands}
    P = {(d, c, r): ids_of(DESIGNS[d][r].format(c=c)) for d in DESIGNS for c in cands for r in RELS}
    epos = {(d, r): P[(d, cands[0], r)].index(ent[cands[0]]) for d in DESIGNS for r in RELS}
    for (d, c, r), ids in P.items():
        assert len(ids) == len(P[(d, cands[0], r)]) and ids[epos[(d, r)]] == ent[c], (d, c, r)
    assert len({epos[("D1", r)] for r in RELS}) == 1
    e1 = epos[("D1", RELS[0])]

    clean_top, ok, ans = {}, {}, {}
    for d in DESIGNS:
        for r in RELS:
            lg = forward(torch.tensor([P[(d, c, r)] for c in cands], device=device))
            pr = lg.softmax(-1)
            top = pr.topk(5, -1)
            for i, c in enumerate(cands):
                t1 = top.indices[i, 0].item()
                s = tok.decode([t1]).strip().lower()
                good = len(s) >= 2 and any(x.lower().startswith(s) for x in FACTS[c][RELS.index(r)])
                ok[(d, c, r)], ans[(d, c, r)] = (True if a.dry else good), t1
                clean_top[f"{d}|{c}|{r}"] = [[tok.decode([j]), round(p, 4)] for j, p in
                                            zip(top.indices[i].tolist(), top.values[i].tolist())]
    score = {c: sum(ok[(d, c, r)] for d in DESIGNS for r in RELS) for c in cands}
    countries = sorted(cands, key=lambda c: -score[c])[:MAX_COUNTRIES]
    countries = [c for c in countries if score[c] >= 4]
    assert len(countries) >= 4, score
    nC = len(countries)
    ans_ids = sorted({ans[(d, c, r)] for d in DESIGNS for c in countries for r in RELS})
    aidx = {t: i for i, t in enumerate(ans_ids)}
    AI = torch.tensor(ans_ids, device=device)
    nT = len(ans_ids)
    status(a.out, f"countries={countries} n_answer_tokens={nT} valid={sum(ok[(d, c, r)] for d in DESIGNS for c in countries for r in RELS)}/{2 * nC * 4}")

    clean = np.zeros((2, nC, 4, nT), np.float32)
    for di, d in enumerate(DESIGNS):
        for ri, r in enumerate(RELS):
            clean[di, :, ri] = forward(torch.tensor([P[(d, c, r)] for c in countries], device=device))[:, AI].cpu().numpy()

    # ---------------------------------------------------------------- D1: entity-position residuals, gate G_same
    rec = {}
    def grab(l):
        def fn(t):
            rec[l] = t[:, e1].detach().clone()
            return t
        return fn
    H = {}                                                        # layer -> [nC, d] at the entity position
    same_max = 0.0
    for ri, r in enumerate(RELS):
        forward(torch.tensor([P[("D1", c, r)] for c in countries], device=device), {l: grab(l) for l in layers})
        for l in layers:
            if ri == 0:
                H[l] = rec[l]
            else:
                same_max = max(same_max, ((rec[l] - H[l]).norm(dim=-1) / H[l].norm(dim=-1)).max().item())
    status(a.out, f"G_same max relative difference of entity-position residual across templates = {same_max:.2e}")

    # entity-token lens rank at the entity position, and lens/model top-1 agreement at the last layer of the lens
    ent_rank = np.zeros((len(layers), nC), np.int32)
    load_cos = np.zeros((len(layers), nC), np.float32)
    for li, l in enumerate(layers):
        ll = head(norm(H[l] @ lens[l].T)).float()
        for ci, c in enumerate(countries):
            ent_rank[li, ci] = int((ll[ci] > ll[ci, ent[c]]).sum().item())
            load_cos[li, ci] = torch.cosine_similarity(H[l][ci], lensvec(ent[c], l), dim=0).item()

    # ---------------------------------------------------------------- D1: deltas, lens prediction
    pairs = [(s, t) for s in range(nC) for t in range(nC) if s != t]
    nP = len(pairs)
    S = torch.tensor([s for s, _ in pairs], device=device)
    gen = torch.Generator(device=device).manual_seed(1234)
    delta, add, lens_pred = {}, {}, np.zeros((len(layers), nP, nT), np.float32)
    dnorm = np.zeros((len(layers), nP), np.float32)
    for li, l in enumerate(layers):
        Vent = torch.stack([lensvec(ent[c], l) for c in countries])          # [nC, d]
        V = torch.stack([torch.stack([Vent[s], Vent[t]], -1) for s, t in pairs])   # [nP, d, 2]
        h = H[l][S]
        dl = swap_delta(h, V)
        delta[l] = dl
        dnorm[li] = dl.norm(dim=-1).cpu().numpy()
        lens_pred[li] = (head(norm((h + dl) @ lens[l].T)) - head(norm(h @ lens[l].T))).float()[:, AI].cpu().numpy()
        A_ans = torch.stack([lensvec(t_, l) for t_ in ans_ids], -1)           # [d, nT] answer-token lens vectors
        Q, _ = torch.linalg.qr(A_ans)
        d_ans = (dl @ Q) @ Q.T
        arms = [al * dl for al in ALPHAS] + [matched_rand(dl, gen) for _ in range(N_RAND)] + [d_ans, dl - d_ans, 0 * dl]
        add[l] = torch.stack(arms, 1)                                         # [nP, nArms, d]

    # ---------------------------------------------------------------- D1: actual effects of single-position edits
    nA = len(ARMS1)
    act1 = np.zeros((len(layers), nP, 4, nA, nT), np.float32)
    top1 = np.zeros((len(layers), nP, 4, nA), np.int32)
    for li, l in enumerate(layers):
        for ri, r in enumerate(RELS):
            base = torch.tensor([P[("D1", countries[s], r)] for s, _ in pairs], device=device)
            ids = base.repeat_interleave(nA, 0)
            vec = add[l].reshape(nP * nA, -1)
            outs, tops = [], []
            for i in range(0, ids.shape[0], a.bs):
                v = vec[i:i + a.bs]
                def fn(t, v=v):
                    t = t.clone()
                    t[:, e1] += v
                    return t
                lg = forward(ids[i:i + a.bs], {l: fn})
                outs.append(lg[:, AI].cpu())
                tops.append(lg.argmax(-1).cpu())
            act1[li, :, ri] = torch.cat(outs).reshape(nP, nA, nT).numpy()
            top1[li, :, ri] = torch.cat(tops).reshape(nP, nA).numpy()
        np.savez(os.path.join(a.out, "partial_d1.npz"), act1=act1, top1=top1, done_layers=np.array(layers[:li + 1]))
        status(a.out, f"D1 edits layer {l} done")

    # ---------------------------------------------------------------- D1: gradients of every answer logit, every context
    grad_dot = np.zeros((len(layers), nP, 4, nT), np.float32)     # [layer, pair, gradient context C, answer token]
    lmin = min(layers)
    for ri, r in enumerate(RELS):
        for s in range(nC):
            ids = torch.tensor([P[("D1", countries[s], r)]] * nT, device=device)
            kept = {}
            def leaf(t):
                t = t.detach().requires_grad_(True)
                kept[lmin] = t
                return t
            def keep(l):
                def fn(t):
                    t.retain_grad()
                    kept[l] = t
                    return t
                return fn
            fns = {l: (leaf if l == lmin else keep(l)) for l in layers}
            with torch.enable_grad(), Edits(blocks, fns):
                lg = model(input_ids=ids, use_cache=False).logits[:, -1].float()
                lg[torch.arange(nT), AI].sum().backward()
            mine = [pi for pi, (s_, _) in enumerate(pairs) if s_ == s]
            for li, l in enumerate(layers):
                G = kept[l].grad[:, e1]                                       # [nT, d]: row k = d logit[ans k] / d h
                grad_dot[li, mine, ri] = (delta[l][mine] @ G.T).cpu().numpy()
        status(a.out, f"D1 gradients context {r} done")

    if a.dry:  # failing-input test of the gradient bookkeeping: a small finite difference must match g.delta
        eps, l = 1e-2, layers[0]
        base = torch.tensor([P[("D1", countries[s], RELS[0])] for s, _ in pairs], device=device)
        def fd_fn(t):
            t = t.clone()
            t[:, e1] += eps * delta[l]
            return t
        fd = ((forward(base, {l: fd_fn})[:, AI] - forward(base)[:, AI]) / eps).cpu().numpy()
        def rel_err(pred):
            return float(np.linalg.norm(fd - pred) / np.linalg.norm(fd))
        own, ctx, lay = rel_err(grad_dot[0, :, 0]), rel_err(grad_dot[0, :, 1]), rel_err(grad_dot[1, :, 0])
        status(a.out, f"dry finite-difference check eps={eps}: rel err own={own:.2e} other-context={ctx:.2e} other-layer={lay:.2e}")
        assert own < 0.05 and ctx > 0.3 and lay > 0.3, (own, ctx, lay)

    # ---------------------------------------------------------------- band swap at every position (the paper's protocol), D1 and D2
    # Clamp (deviation 2026-11-12, implementation bug fix; run1 recomputed the swap from the already-edited residual at
    # every band layer): at band layer l, every position, set the pair's two lens coordinates to
    # target = c_clean + alpha (sigma(c_clean) - c_clean), c_clean = V_l^+ h_clean, and leave the rest of h unchanged.
    # ident: target = c_clean. rand: a random direction with the per-position norm of the swap1.0 update at that layer.
    nB = len(ARMSB)
    actb = np.zeros((2, nP, 4, nB, nT), np.float32)
    topb = np.zeros((2, nP, 4, nB, 5), np.int32)
    topbp = np.zeros((2, nP, 4, nB, 5), np.float32)
    Vb = {l: torch.stack([lensvec(ent[c], l) for c in countries]) for l in band}
    checks = {}

    def coords(Vp, h):                                            # Vp [b, 2, d], h [b, seq, d] -> [b, seq, 2]
        return torch.einsum("bkd,bsd->bsk", Vp, h)

    def clamp(l, arm, V, Vp, c0, unorm, g2):
        def fn(t):
            if arm.startswith("rand"):
                r_ = torch.randn(t.shape, generator=g2, device=t.device, dtype=t.dtype)
                return t + r_ * (unorm[l].unsqueeze(-1) / r_.norm(dim=-1, keepdim=True))
            al = 0.0 if arm == "ident" else float(arm[4:])
            tgt = c0[l] + al * (c0[l].flip(-1) - c0[l])
            upd = torch.einsum("bdk,bsk->bsd", V[l], tgt - coords(Vp[l], t))
            if arm == "swap1.0":
                unorm[l] = upd.norm(dim=-1)
            return t + upd
        return fn

    for di, d in enumerate(DESIGNS):
        for ri, r in enumerate(RELS):
            hc = {}
            def rec_all(l):
                def fn(t):
                    hc[l] = t.detach().clone()
                    return t
                return fn
            forward(torch.tensor([P[(d, c, r)] for c in countries], device=device), {l: rec_all(l) for l in band})
            base = torch.tensor([P[(d, countries[s], r)] for s, _ in pairs], device=device)
            for i in range(0, nP, a.bs):
                pp = pairs[i:i + a.bs]
                src, tgt_c = [s for s, _ in pp], [t for _, t in pp]
                V = {l: torch.stack([Vb[l][src], Vb[l][tgt_c]], -1) for l in band}             # [b, d, 2]
                Vp = {l: torch.linalg.pinv(V[l]) for l in band}                                 # [b, 2, d]
                c0 = {l: coords(Vp[l], hc[l][src]) for l in band}                               # clean coordinates
                unorm = {}
                for bi, arm in enumerate(ARMSB):                                                # swap1.0 runs first
                    g2 = torch.Generator(device=device).manual_seed(77 + bi)
                    lg = forward(base[i:i + a.bs], {l: clamp(l, arm, V, Vp, c0, unorm, g2) for l in band})
                    actb[di, i:i + len(pp), ri, bi] = lg[:, AI].cpu().numpy()
                    top = lg.softmax(-1).topk(5, -1)
                    topb[di, i:i + len(pp), ri, bi] = top.indices.cpu().numpy()
                    topbp[di, i:i + len(pp), ri, bi] = top.values.cpu().numpy()
                    if arm == "ident":
                        checks.setdefault("band_ident_max_abs", 0.0)
                        checks["band_ident_max_abs"] = max(checks["band_ident_max_abs"], float(
                            (lg[:, AI].cpu() - torch.from_numpy(clean[di][src, ri])).abs().max()))
                if di == 0 and ri == 0 and i == 0:   # read back the coordinates the model carries out of the last band layer
                    got = {}
                    def readc(t):
                        got["c"] = coords(Vp[band[-1]], t)
                        return t
                    fns = {l: clamp(l, "swap1.0", V, Vp, c0, {}, None) for l in band}
                    with torch.no_grad(), Edits(blocks, fns), Edits(blocks, {band[-1]: readc}):
                        model(input_ids=base[i:i + a.bs], use_cache=False)
                    want = c0[band[-1]].flip(-1)
                    checks["band_readback_max_rel"] = float(((got["c"] - want).norm(dim=-1) / want.norm(dim=-1)).max())
                    checks["band_readback_vs_clean_max_rel"] = float(
                        ((got["c"] - c0[band[-1]]).norm(dim=-1) / want.norm(dim=-1)).max())
        status(a.out, f"band edits {d} done; checks {checks}")
    if a.dry:
        assert checks["band_readback_max_rel"] < 1e-4 and checks["band_readback_vs_clean_max_rel"] > 1e-2, checks
        assert checks["band_ident_max_abs"] < 1e-3, checks

    # ---------------------------------------------------------------- bank
    valid = np.array([[[ok[(d, c, r)] for r in RELS] for c in countries] for d in DESIGNS])
    answer = np.array([[[aidx[ans[(d, c, r)]] for r in RELS] for c in countries] for d in DESIGNS])
    np.savez(os.path.join(a.out, "arrays.npz"), clean=clean, act1=act1, top1=top1, grad_dot=grad_dot, lens_pred=lens_pred,
             actb=actb, topb=topb, topbp=topbp, valid=valid, answer=answer, pairs=np.array(pairs), dnorm=dnorm,
             ent_rank=ent_rank, load_cos=load_cos)
    samples = {"clean_top5": {k: v for k, v in clean_top.items() if k.split("|")[1] in countries}, "band_swap1.0_top5": {}}
    for di, d in enumerate(DESIGNS):
        for pi in range(0, nP, max(1, nP // 12)):
            s, t = pairs[pi]
            for ri, r in enumerate(RELS):
                samples["band_swap1.0_top5"][f"{d}|{countries[s]}->{countries[t]}|{r}"] = {
                    "prompt": DESIGNS[d][r].format(c=countries[s]),
                    "top5": [[tok.decode([j]), round(float(p), 4)] for j, p in zip(topb[di, pi, ri, 0], topbp[di, pi, ri, 0])]}
    json.dump(samples, open(os.path.join(a.out, "samples.json"), "w"), indent=1, ensure_ascii=False)
    import transformers
    meta = {"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
            "dtype": "float32", "bos": BOS, "layers": layers, "band": band, "countries": countries, "rels": RELS,
            "designs": DESIGNS, "arms1": ARMS1, "armsb": ARMSB, "alphas": ALPHAS, "entity_pos_d1": e1,
            "answer_tokens": [tok.decode([t]) for t in ans_ids], "answer_ids": ans_ids, "g_same_max_rel": same_max,
            "band_arm": "clamp-to-clean (fix 2026-11-12)", "band_checks": checks,
            "tokenizer_adds_special_by_default": tok("a").input_ids != tok("a", add_special_tokens=False).input_ids,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    status(a.out, "DONE")


if __name__ == "__main__":
    main()
