"""JMECH-E4 redirect (2026-11-12): what components a J-lens vector is made of.

Spec: studies/jmech/e4/SPEC.md, section "2026-11-12 redirect" (Parts 4-8). One file, no repo imports.
  python run_jvp.py --out OUT [--dry] [--layers 10,18,14,6,22] [--ntok 40] [--nprompt 24] [--bs 80]
Order on the box: clean D1 pass, Part 4 (gain), Part 6 (weights-only scores, written to part6_scores.npz first),
Part 5 (forward-mode JVP decomposition), Part 7 (ablation), Part 8 (swap decomposition). Writes OUT/STATUS,
OUT/part6_scores.npz, OUT/part5_L{l}.npz after each layer, OUT/arrays.npz, OUT/meta.json. Fails loud.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

MODEL = "allenai/Olmo-3-1025-7B"
MODEL_SHA = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_SHA = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
WIKI_REPO, WIKI_FILE = "Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet"
BOS = 100257
RELS = ["capital", "language", "continent", "currency"]
D1 = {"capital": "Fact about {c}: the capital city of this country is",
      "language": "Fact about {c}: the main language spoken in this country is",
      "continent": "Fact about {c}: this country is located on the continent of",
      "currency": "Fact about {c}: the currency used in this country is the"}
FACTS = {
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
    "Greece": (["Athens"], ["Greek"], ["Europe"], ["euro"]),
}
COUNTRIES = list(FACTS)
NOUNS = ["paper", "camera", "letter", "summer", "hospital", "kitchen", "animal", "river", "horse", "mountain", "ocean",
         "village", "bridge"]
FUNC = [" the", " of", " and", " to", " in", " a", " is", " that", " for", ",", ".", " with", " as"]
TOKENS = [" " + c for c in COUNTRIES] + [" " + n for n in NOUNS] + FUNC
CLASSES = ["country"] * 14 + ["noun"] * 13 + ["function"] * 13
DIRS = ["lens", "rotated", "random", "logit"]
SEED = 20261112
SKIP, T = 16, 128
N_POP, N_OPT, N_DRAW7 = 2000, 20, 20
DISTS = [1, 2, 3, 4, 6, 8]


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
        cfg.initializer_range = 0.3
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float()
        with torch.no_grad():
            for n_, p in model.named_parameters():
                if "norm" in n_:
                    p.copy_(1 + 0.3 * torch.randn_like(p))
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
    assert model.config._attn_implementation == "eager", model.config._attn_implementation
    assert model.lm_head.weight.dtype == torch.float32
    return tok, model, {l: J.to(device) for l, J in lens.items()}


class Hooks:
    def __init__(self, specs):
        self.specs, self.h = specs, []

    def __enter__(self):
        for mod, kind, fn in self.specs:
            self.h.append(mod.register_forward_pre_hook(fn) if kind == "pre" else mod.register_forward_hook(fn))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--layers", default="10,18,14,6,22")
    ap.add_argument("--ntok", type=int, default=40)
    ap.add_argument("--nprompt", type=int, default=24)
    ap.add_argument("--bs", type=int, default=80)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, lens = load(a.dry, device)
    blocks, fnorm, head = model.model.layers, model.model.norm, model.lm_head
    cfg = model.config
    nL, nN, d, H = cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_size, cfg.num_attention_heads
    hd = cfg.hidden_size // H if getattr(cfg, "head_dim", None) is None else cfg.head_dim
    assert blocks[0].self_attn.o_proj.weight.shape == (d, H * hd)
    WU = head.weight
    t0 = time.time()
    layers = [1, 3, 2] if a.dry else [int(x) for x in a.layers.split(",")]
    L7, L22 = (layers[0], 3) if a.dry else (10, 22)
    KS7 = [4, 16, 64] if a.dry else [100, 1000, 3500]
    Tn = 40 if a.dry else T
    S = list(range(8 if a.dry else SKIP, Tn))
    TPOS = [12, 20, 30, 39] if a.dry else [32, 64, 96, 120]
    toks = TOKENS[:a.ntok]
    nW = len(toks)
    wid = [tok(w, add_special_tokens=False).input_ids for w in toks]
    assert all(len(x) == 1 for x in wid), [(w, x) for w, x in zip(toks, wid) if len(x) != 1]
    wid = torch.tensor([x[0] for x in wid], device=device)
    U = WU[wid]                                                          # [nW, d] readouts
    g = torch.Generator(device=device).manual_seed(SEED)
    Q, Rq = torch.linalg.qr(torch.randn(d, d, generator=g, device=device))
    Q = Q * torch.sign(torch.diagonal(Rq)).unsqueeze(0)
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)
    status(a.out, f"loaded dry={a.dry} device={device} nL={nL} nN={nN} d={d} H={H} hd={hd} layers={layers} tokens={nW}")

    # ------------------------------------------------------------ D1 clean pass: validity, answers, residual norms
    nC = len(COUNTRIES)
    ent = {c: tok(" " + c, add_special_tokens=False).input_ids[0] for c in COUNTRIES}
    P1 = [[BOS] + tok(D1[r].format(c=c), add_special_tokens=False).input_ids for c in COUNTRIES for r in RELS]
    e1 = P1[0].index(ent[COUNTRIES[0]])
    for i, ids in enumerate(P1):
        assert len(ids) == len(P1[i % 4]) and ids[e1] == ent[COUNTRIES[i // 4]], i
    rsum, rcnt = np.zeros(nL), 0
    clean_logits = [None] * len(P1)
    h10 = [None] * len(P1)
    h22 = [None] * len(P1)
    with torch.no_grad():
        for r in range(4):
            idx = [c * 4 + r for c in range(nC)]
            st = {}
            specs = []
            for L in range(nL):
                def rn(m, a_, out, L=L):
                    st[("rn", L)] = out[:, 1:].norm(dim=-1).sum().item()
                    if L == L7:
                        st["h10"] = out[:, e1].clone()
                    if L == L22:
                        st["h22"] = out[:, e1].clone()
                specs.append((blocks[L], "fwd", rn))
            with Hooks(specs):
                lg = model(input_ids=torch.tensor([P1[i] for i in idx], device=device), use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
            for j, i in enumerate(idx):
                clean_logits[i], h10[i], h22[i] = lg[j], st["h10"][j], st["h22"][j]
            rsum += np.array([st[("rn", L)] for L in range(nL)])
            rcnt += len(idx) * (len(P1[r]) - 1)
    clean_logits, h10, h22 = torch.stack(clean_logits), torch.stack(h10), torch.stack(h22)
    resid_mean_norm = rsum / rcnt
    top1 = clean_logits.argmax(-1).tolist()
    valid_rule = np.zeros((nC, 4), bool)
    ans_tok = np.zeros((nC, 4), np.int64)
    for c in range(nC):
        for r in range(4):
            s_ = tok.decode([top1[c * 4 + r]]).strip().lower()
            valid_rule[c, r] = len(s_) >= 2 and any(x.lower().startswith(s_) for x in FACTS[COUNTRIES[c]][r])
            ans_tok[c, r] = top1[c * 4 + r]
    allv = [c for c in range(nC) if valid_rule[c].all()] if not a.dry else list(range(8))
    status(a.out, f"D1 clean: valid {int(valid_rule.sum())}/{nC * 4}; all-4 valid countries {[COUNTRIES[c] for c in allv]}")

    # ------------------------------------------------------------ Part 4: MLP gain (as SPEC Part 4)
    src = list(range(nL - 2))
    toks4 = torch.from_numpy(np.random.default_rng(SEED).choice(len(tok), N_POP, replace=False)).to(device)
    assert len(tok) <= WU.shape[0]
    rand1 = unit(torch.randn(N_POP, d, generator=g, device=device))
    rand2 = unit(torch.randn(N_POP, d, generator=g, device=device))
    POPS = ["J", "centered", "logit", "rotated", "down", "random", "random2"]
    gnorm = np.full((len(POPS), len(src), N_POP), np.nan, np.float32)
    opt_norm = np.zeros((len(src), N_OPT), np.float32)
    jmean_norm = np.zeros(len(src), np.float32)
    rng_col = np.random.default_rng(SEED + 2)

    @torch.no_grad()
    def mlp_norm(mlp, X):
        return torch.cat([mlp(X[i:i + 500]).norm(dim=-1) for i in range(0, len(X), 500)])

    for li, l in enumerate(src):
        mlp, al = blocks[l + 1].mlp, float(resid_mean_norm[l])
        J = unit(WU[toks4] @ lens[l])
        jmean_norm[li] = float(J.mean(0).norm())
        cols = torch.from_numpy(rng_col.choice(nN, min(N_POP, nN), replace=False)).to(device)
        pops = {"J": J, "centered": unit(J - J.mean(0)), "logit": unit(WU[toks4]), "rotated": J @ Q.T,
                "down": unit(blocks[l].mlp.down_proj.weight[:, cols].T), "random": rand1, "random2": rand2}
        for pi, name in enumerate(POPS):
            nrm = mlp_norm(mlp, al * pops[name]).cpu().numpy()
            gnorm[pi, li, :len(nrm)] = nrm
        v = torch.randn(N_OPT, d, generator=g, device=device).requires_grad_(True)
        opt = torch.optim.Adam([v], lr=0.02)
        with torch.enable_grad():
            for _ in range(300):
                loss = -mlp(al * unit(v)).norm(dim=-1).log().sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
        opt_norm[li] = mlp_norm(mlp, al * unit(v.detach())).cpu().numpy()
    med = np.nanmedian(gnorm, -1)
    lstar = src[int(np.argmax(med[0] / med[POPS.index("random")]))]
    mlp, al = blocks[lstar + 1].mlp, float(resid_mean_norm[lstar])
    J = unit(WU[toks4] @ lens[lstar])
    share, csum_err, mlp_err = {}, 0.0, 0.0
    with torch.no_grad():
        for name, V in [("J", J), ("rotated", J @ Q.T)]:
            X = al * V
            act = mlp.act_fn(mlp.gate_proj(X)) * mlp.up_proj(X)
            y = mlp.down_proj(act)
            mlp_err = max(mlp_err, float(((y - mlp(X)).norm(dim=-1) / y.norm(dim=-1)).max()))
            c = act * (y @ mlp.down_proj.weight) / y.pow(2).sum(-1, keepdim=True)
            csum_err = max(csum_err, float((c.sum(-1) - 1).abs().max()))
            share[name] = c.topk(nN // 100, -1).values.sum(-1).cpu().numpy()
    np.savez(os.path.join(a.out, "part4.npz"), gnorm=gnorm, opt_norm=opt_norm, jmean_norm=jmean_norm,
             share_J=share["J"], share_rot=share["rotated"], src=np.array(src), resid_mean_norm=resid_mean_norm,
             lstar=lstar, csum_err=csum_err, mlp_err=mlp_err, pops=np.array(POPS))
    status(a.out, f"part4 done: l*={lstar} sum(c)-1 {csum_err:.2e} mlp recompute {mlp_err:.2e}")

    # ------------------------------------------------------------ directions
    X = {}
    for l in layers:
        lensv = U @ lens[l]                                              # [nW, d] = v_w
        xl = unit(lensv)
        X[l] = torch.stack([xl, xl @ Q.T, unit(torch.randn(nW, d, generator=g, device=device)), unit(U)], 1)
    vnorm = {l: (U @ lens[l]).norm(dim=-1) for l in layers}
    lens_dot = {l: torch.einsum("wd,wkd->wk", U @ lens[l], X[l]) for l in layers}   # v_w . x for every direction

    # ------------------------------------------------------------ Part 6: weights-only scores, written first
    S6 = np.full((len(layers), nW, 2, 2, len(DISTS), nN), np.nan, np.float32)   # [layer, w, gate|up, lens|rot, dist, n]
    with torch.no_grad():
        for li, l in enumerate(layers):
            for di, dist in enumerate(DISTS):
                b = l + dist
                if b >= nL:
                    continue
                m = blocks[b].mlp
                ud = (U @ m.down_proj.weight).abs()                      # [nW, nN]
                for xi in range(2):
                    xx = X[l][:, xi]
                    S6[li, :, 0, xi, di] = (ud * (xx @ m.gate_proj.weight.T).abs()).cpu().numpy()
                    S6[li, :, 1, xi, di] = (ud * (xx @ m.up_proj.weight.T).abs()).cpu().numpy()
    np.savez(os.path.join(a.out, "part6_scores.npz"), S6=S6, layers=np.array(layers), dists=np.array(DISTS))
    part6_written = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    status(a.out, "part6 scores written (before Part 5)")

    # ------------------------------------------------------------ prompts for Part 5
    if a.dry:
        rngp = np.random.default_rng(0)
        prompts = [[BOS] + rngp.integers(1000, 50000, Tn - 1).tolist() for _ in range(a.nprompt)]
        wiki_sha = "dry"
    else:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        fp = hf_hub_download(WIKI_REPO, WIKI_FILE, repo_type="dataset")
        wiki_sha = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        text = "".join(t for t in pq.read_table(fp).column("text").to_pylist() if t.strip())
        ids_all = tok(text[:400000], add_special_tokens=False).input_ids
        prompts = [[BOS] + ids_all[i * (Tn - 1):(i + 1) * (Tn - 1)] for i in range(a.nprompt)]
        assert all(len(p) == Tn for p in prompts)
    PR = torch.tensor(prompts, device=device)

    # ------------------------------------------------------------ Part 5: forward-mode decomposition
    def jvp(ids1, l, Xc, Uc, decompose=True, tpos=None):
        """Tangent Xc [b, d] at layer l (block l output), positions S (or the single position tpos); readout Uc [b, d].
        Returns dict: full = u . sum_t' dz(t'), and if decompose: neu [b, nL, nN], head [b, nL, H] (sums over t')."""
        b = Xc.shape[0]
        ids = ids1.unsqueeze(0).expand(b, -1)
        tan = torch.zeros(b, Tn, d, device=device)
        if tpos is None:
            tan[:, S] = Xc[:, None]
        else:
            tan[:, tpos] = Xc
        st, res = {}, {}
        neu = torch.zeros(b, nL, nN, device=device) if decompose else None
        hdt = torch.zeros(b, nL, H, device=device) if decompose else None
        naive = torch.zeros(b, device=device)

        def inject(m, a_, out):
            return fwAD.make_dual(out, tan)

        def grab(key):
            def f(m, a_):
                tg = fwAD.unpack_dual(a_[0]).tangent
                assert tg is not None, key
                st[key] = tg
            return f

        def pull(norm, y):
            """u pulled back through RMSNorm at every position: [b, T, d]."""
            r = torch.sqrt(y.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
            wu = (norm.weight * Uc)[:, None, :]
            return wu / r - y * (wu * y).sum(-1, keepdim=True) / (d * r ** 3)

        def neuron_terms(bb):
            def f(m, a_):
                y = fwAD.unpack_dual(a_[0]).primal
                da = st.pop(("a", bb))
                C = pull(m, y) @ blocks[bb].mlp.down_proj.weight          # [b, T, nN]
                neu[:, bb] = (C * da).sum(1)
                if a.dry:
                    naive.add_(((Uc @ blocks[bb].mlp.down_proj.weight) * da.sum(1)).sum(-1))
            return f

        def head_terms(bb):
            def f(m, a_):
                o = fwAD.unpack_dual(a_[0]).primal
                dc = st.pop(("c", bb))
                Pm = pull(m, o) @ blocks[bb].self_attn.o_proj.weight       # [b, T, H*hd]
                hdt[:, bb] = (Pm * dc).reshape(b, Tn, H, hd).sum((1, 3))
                if a.dry:
                    naive.add_(hdt[:, bb].sum(-1))
            return f

        def final(m, a_, out):
            tg = fwAD.unpack_dual(out).tangent
            assert tg is not None
            res["full"] = (tg.sum(1) * Uc).sum(-1)
            if tpos is not None:
                res["same"] = (tg[:, tpos] * Uc).sum(-1)

        specs = [(blocks[l], "fwd", inject), (blocks[nL - 1], "fwd", final)]
        if decompose:
            for bb in range(l + 1, nL):
                specs += [(blocks[bb].mlp.down_proj, "pre", grab(("a", bb))),
                          (blocks[bb].post_feedforward_layernorm, "pre", neuron_terms(bb)),
                          (blocks[bb].self_attn.o_proj, "pre", grab(("c", bb))),
                          (blocks[bb].post_attention_layernorm, "pre", head_terms(bb))]
        with torch.no_grad(), fwAD.dual_level(), Hooks(specs):
            model.model(input_ids=ids, use_cache=False)
        if decompose:
            res["neu"], res["head"] = neu, hdt
            res["naive"] = naive
        return res

    nS = len(S)
    rows = [(w, k) for w in range(nW) for k in range(4)]
    tot = {}
    gsum_max, gsum_naive_min, t5 = 0.0, np.inf, time.time()
    for li, l in enumerate(layers):
        NEU = torch.zeros(nW, 4, nL, nN, device=device)
        HD = torch.zeros(nW, 4, nL, H, device=device)
        TOT = np.zeros((a.nprompt, nW, 4, 4), np.float64)               # direct, heads, neurons, full (per source pos)
        tl = time.time()
        for p in range(a.nprompt):
            for j in range(0, len(rows), a.bs):
                rr = rows[j:j + a.bs]
                wi = torch.tensor([w for w, _ in rr], device=device)
                ki = torch.tensor([k for _, k in rr], device=device)
                Xc, Uc = X[l][wi, ki], U[wi]
                res = jvp(PR[p], l, Xc, Uc)
                direct = nS * (Xc * Uc).sum(-1)
                hsum, nsum = res["head"].sum((1, 2)), res["neu"].sum((1, 2))
                mass = direct.abs() + res["head"].abs().sum((1, 2)) + res["neu"].abs().sum((1, 2))
                gsum_max = max(gsum_max, float(((res["full"] - direct - hsum - nsum).abs() / mass).max()))
                if a.dry:
                    gsum_naive_min = min(gsum_naive_min, float(((res["full"] - direct - res["naive"]).abs() / mass).min()))
                NEU[wi, ki] += res["neu"] / nS
                HD[wi, ki] += res["head"] / nS
                TOT[p, wi.cpu().numpy(), ki.cpu().numpy()] = torch.stack(
                    [direct, hsum, nsum, res["full"]], -1).cpu().numpy() / nS
            if li == 0 and p == 0:
                el = time.time() - tl
                cost = sum((nL - 1 - x) / (nL - 1 - l) for x in layers) * el * a.nprompt / 60
                status(a.out, f"part5 first prompt at layer {l}: {el:.1f} s; projected Part 5 total {cost:.1f} min")
        NEU /= a.nprompt
        HD /= a.nprompt
        tot[l] = TOT
        np.savez(os.path.join(a.out, f"part5_L{l}.npz"), neu=NEU[:, :, l + 1:].cpu().numpy(),
                 head=HD[:, :, l + 1:].cpu().numpy(), tot=TOT)
        status(a.out, f"part5 layer {l} done in {time.time() - tl:.0f} s; G_sum max rel so far {gsum_max:.2e}"
                      + (f"; naive min rel {gsum_naive_min:.2e}" if a.dry else ""))
        if l == L7:
            NEU7 = NEU.clone()
    fd_rel = None
    if a.dry:   # the JVP itself against a central finite difference (failing input: tangent at one position fewer)
        l, Xc, Uc = layers[0], X[layers[0]][:, 0], U
        full = jvp(PR[0], l, Xc, Uc, decompose=False)["full"]

        def fz(eps, pos):
            def add(m, a_, out):
                out = out.clone()
                out[:, pos] += eps * Xc[:, None]
                return out
            with torch.no_grad(), Hooks([(blocks[l], "fwd", add)]):
                zz = model.model(input_ids=PR[0].unsqueeze(0).expand(nW, -1), use_cache=False).last_hidden_state
            return zz

        st_fd = {}
        hk = (blocks[nL - 1], "fwd", lambda m, a_, out: st_fd.__setitem__("z", out))
        def fdiff(pos):
            with Hooks([hk]):
                fz(1e-3, pos)
            zp = st_fd["z"]
            with Hooks([hk]):
                fz(-1e-3, pos)
            return ((zp - st_fd["z"]).sum(1) * Uc).sum(-1) / 2e-3
        fd_rel = float(((fdiff(S) - full).abs() / full.abs()).max())
        fd_broken = float(((fdiff(S[1:]) - full).abs() / full.abs()).max())
        status(a.out, f"dry finite-difference check of the JVP: max rel {fd_rel:.2e}; one position fewer {fd_broken:.2e}")
        assert fd_rel < 1e-2 and fd_broken > 1e-2, (fd_rel, fd_broken)
    # diagnostic: same-position share, single source positions, lens direction, layer L7, prompts 0-1
    diag = np.zeros((2, len(TPOS), nW, 2), np.float64)
    for p in range(2):
        for ti, tp in enumerate(TPOS):
            res = jvp(PR[p], L7, X[L7][:, 0], U, decompose=False, tpos=tp)
            diag[p, ti, :, 0], diag[p, ti, :, 1] = res["same"].cpu().numpy(), res["full"].cpu().numpy()
    status(a.out, f"part5 done in {time.time() - t5:.0f} s; G_sum max rel {gsum_max:.2e}")

    # ------------------------------------------------------------ Part 7: ablation of the top neurons (layer L7)
    later = list(range(L7 + 1, nL))
    nB7 = len(later)
    ci = {c: TOKENS.index(" " + c) for c in COUNTRIES}
    ans_ids = sorted(set(ans_tok[allv].ravel().tolist()))
    AI = torch.tensor(ans_ids, device=device)
    aidx = {t: i for i, t in enumerate(ans_ids)}
    rng7 = np.random.default_rng(SEED + 7)
    sets = {}                                                            # (s, k, draw) -> bool [nB7, nN]
    for s in allv:
        sc = NEU7[ci[COUNTRIES[s]], 0, L7 + 1:].abs().flatten()          # [nB7 * nN]
        order = torch.argsort(sc, descending=True).cpu().numpy()
        for k in KS7:
            m = np.zeros(nB7 * nN, bool)
            m[order[:k]] = True
            m = m.reshape(nB7, nN)
            sets[(s, k, -1)] = m
            cnt = m.sum(1)
            for dr in range(N_DRAW7):
                mr = np.zeros((nB7, nN), bool)
                for bi in range(nB7):
                    mr[bi, rng7.choice(nN, cnt[bi], replace=False)] = True
                sets[(s, k, dr)] = mr
    # swap deltas at layer L7, entity position (JMECH-1 run.py swap, alpha = 1)
    lv = {c: WU[ent[COUNTRIES[c]]] @ lens[L7] for c in allv}

    def swap_delta(s, t):
        V = torch.stack([lv[s], lv[t]], -1)                              # [d, 2]
        cc = torch.linalg.lstsq(V, h10[s * 4].unsqueeze(-1)).solution
        return (V @ (cc.flip(-2) - cc)).squeeze(-1)

    delta = {(s, t): swap_delta(s, t) for s in allv for t in allv if s != t}
    # rows: (s, k_index or -1 for no ablation, draw, t or -1 for no swap, relation)
    rows7 = []
    for s in allv:
        for kk in [-1] + list(range(len(KS7))):
            for dr in ([-1] if kk == -1 else [-1] + list(range(N_DRAW7))):
                for A in range(4):
                    rows7 += [(s, kk, dr, -1, A)] + [(s, kk, dr, t, A) for t in allv if t != s]
    rows7 = np.array(rows7)
    n7 = len(rows7)
    z7 = np.zeros((n7, len(ans_ids)), np.float32)
    margin7 = np.zeros(n7, np.float32)
    lensrank7 = np.zeros(n7, np.int64)
    lenslogit7 = np.zeros(n7, np.float32)
    ti7 = np.zeros((n7, 5), np.int64)
    tp7 = np.zeros((n7, 5), np.float32)
    tl = time.time()
    with torch.no_grad():
        for A in range(4):
            gi = np.where(rows7[:, 4] == A)[0]
            for j in range(0, len(gi), 256):
                ch = gi[j:j + 256]
                R = rows7[ch]
                b = len(ch)
                ids = torch.tensor([P1[s * 4 + A] for s in R[:, 0]], device=device)
                dl = torch.stack([delta[(s, t)] if t >= 0 else torch.zeros(d, device=device) for s, t in R[:, [0, 3]]])
                mk = torch.from_numpy(np.stack([sets[(s, KS7[kk], dr)] if kk >= 0 else np.zeros((nB7, nN), bool)
                                                for s, kk, dr in R[:, :3]])).to(device)   # [b, nB7, nN]
                st = {}

                def add_swap(m, a_, out, dl=dl):
                    out = out.clone()
                    out[:, e1] += dl
                    return out

                def ablate(bi, mk=mk):
                    def f(m, a_):
                        return (a_[0] * (~mk[:, bi])[:, None, :],)
                    return f

                def read22(m, a_, out):
                    st["h22"] = out[:, e1].clone()

                specs = [(blocks[L7], "fwd", add_swap), (blocks[L22], "fwd", read22)]
                specs += [(blocks[bb].mlp.down_proj, "pre", ablate(bi)) for bi, bb in enumerate(later)]
                with Hooks(specs):
                    lg = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                z7[ch] = lg[:, AI].cpu().numpy()
                at = torch.tensor([ans_tok[s, A] for s in R[:, 0]], device=device)
                la = lg.gather(1, at[:, None]).squeeze(1)
                lo = lg.clone()
                lo.scatter_(1, at[:, None], -torch.inf)
                margin7[ch] = (la - lo.max(-1).values).cpu().numpy()
                ll = head(fnorm(st["h22"] @ lens[L22].T)).float()
                et = torch.tensor([ent[COUNTRIES[s]] for s in R[:, 0]], device=device)
                le = ll.gather(1, et[:, None])
                lenslogit7[ch] = le.squeeze(1).cpu().numpy()
                lensrank7[ch] = (ll > le).sum(-1).cpu().numpy()
                top = lg.softmax(-1).topk(5, -1)
                ti7[ch], tp7[ch] = top.indices.cpu().numpy(), top.values.cpu().numpy()
    status(a.out, f"part7 done: {n7} rows in {time.time() - tl:.0f} s")

    # ------------------------------------------------------------ Part 8: direct-effect decomposition of the swap
    pairs8 = [(s, t, A) for s in allv for t in allv if s != t for A in range(4)]
    n8 = len(pairs8)
    neu8 = np.zeros((n8, nB7, nN), np.float16)
    head8 = np.zeros((n8, nB7, H), np.float32)
    ident8 = np.zeros((n8, nB7), np.float64)                           # sum_n terms - v_b . dy_b, per block
    vdy8 = np.zeros((n8, nB7), np.float64)
    blockexact8 = np.zeros((n8, nB7, 2), np.float64)                   # exact normed differences read out: mlp, attn
    actual8 = np.zeros((n8, 3), np.float64)                            # actual d(logit diff), frozen readout of dz, sum of terms
    with torch.no_grad():
        def capture(ids, dl):
            st = {}
            specs = [(blocks[L7], "fwd", lambda m, a_, out: out + torch.nn.functional.pad(
                dl[:, None, :], (0, 0, e1, out.shape[1] - e1 - 1)))]
            for bb in later:
                def ga(m, a_, bb=bb):
                    st[("a", bb)] = a_[0][:, -1].clone()
                def gc(m, a_, bb=bb):
                    st[("c", bb)] = a_[0][:, -1].clone()
                def gy(m, a_, bb=bb):
                    st[("y", bb)] = a_[0][:, -1].clone()
                def go(m, a_, bb=bb):
                    st[("o", bb)] = a_[0][:, -1].clone()
                specs += [(blocks[bb].mlp.down_proj, "pre", ga), (blocks[bb].self_attn.o_proj, "pre", gc),
                          (blocks[bb].post_feedforward_layernorm, "pre", gy),
                          (blocks[bb].post_attention_layernorm, "pre", go)]
            specs.append((fnorm, "pre", lambda m, a_: st.__setitem__("z", a_[0][:, -1].clone())))
            with Hooks(specs):
                lg = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            return st, lg

        for A in range(4):
            idxA = [i for i, (s, t, A_) in enumerate(pairs8) if A_ == A]
            sl = [pairs8[i] for i in idxA]
            ids_c = torch.tensor([P1[s * 4 + A] for s in allv], device=device)
            stc, lgc = capture(ids_c, torch.zeros(len(allv), d, device=device))
            pos = {s: j for j, s in enumerate(allv)}
            ids = torch.tensor([P1[s * 4 + A] for s, t, _ in sl], device=device)
            dl = torch.stack([delta[(s, t)] for s, t, _ in sl])
            sts, lgs = capture(ids, dl)
            cidx = torch.tensor([pos[s] for s, _, _ in sl], device=device)
            hi = torch.tensor([ans_tok[t, A] for _, t, _ in sl], device=device)
            lo = torch.tensor([ans_tok[s, A] for s, _, _ in sl], device=device)
            zc = stc["z"][cidx]
            cfin = (WU[hi] - WU[lo]) * fnorm.weight / torch.sqrt(zc.pow(2).mean(-1, keepdim=True) + fnorm.variance_epsilon)
            total = torch.zeros(len(sl), device=device)
            for bi, bb in enumerate(later):
                pff, pat = blocks[bb].post_feedforward_layernorm, blocks[bb].post_attention_layernorm
                yc, ys = stc[("y", bb)][cidx], sts[("y", bb)]
                oc, os_ = stc[("o", bb)][cidx], sts[("o", bb)]
                vb = cfin * pff.weight / torch.sqrt(yc.pow(2).mean(-1, keepdim=True) + pff.variance_epsilon)
                va = cfin * pat.weight / torch.sqrt(oc.pow(2).mean(-1, keepdim=True) + pat.variance_epsilon)
                da = sts[("a", bb)] - stc[("a", bb)][cidx]
                if a.dry and bi == 0:
                    da_broken = da[:, torch.randperm(nN, generator=torch.Generator().manual_seed(0)).to(device)]
                    broken8 = float(((da_broken * (vb @ blocks[bb].mlp.down_proj.weight)).sum(-1)
                                     - (vb * (ys - yc)).sum(-1)).abs().max() / (vb * (ys - yc)).sum(-1).abs().max())
                nt = da * (vb @ blocks[bb].mlp.down_proj.weight)
                dc = sts[("c", bb)] - stc[("c", bb)][cidx]
                ht = (dc * (va @ blocks[bb].self_attn.o_proj.weight)).reshape(len(sl), H, hd).sum(-1)
                neu8[idxA, bi] = nt.cpu().numpy().astype(np.float16)
                head8[idxA, bi] = ht.cpu().numpy()
                vdy = (vb * (ys - yc)).sum(-1)
                ident8[idxA, bi] = (nt.sum(-1) - vdy).cpu().numpy()
                vdy8[idxA, bi] = vdy.cpu().numpy()
                blockexact8[idxA, bi, 0] = (cfin * (pff(ys) - pff(yc))).sum(-1).cpu().numpy()
                blockexact8[idxA, bi, 1] = (cfin * (pat(os_) - pat(oc))).sum(-1).cpu().numpy()
                total += nt.sum(-1) + ht.sum(-1)
            act = (lgs.gather(1, hi[:, None]) - lgs.gather(1, lo[:, None])
                   - lgc[cidx].gather(1, hi[:, None]) + lgc[cidx].gather(1, lo[:, None])).squeeze(1)
            actual8[idxA, 0] = act.cpu().numpy()
            actual8[idxA, 1] = (cfin * (sts["z"] - zc)).sum(-1).cpu().numpy()
            actual8[idxA, 2] = total.cpu().numpy()
    status(a.out, f"part8 done: {n8} swaps; identity max abs {np.abs(ident8).max():.2e}")

    # ------------------------------------------------------------ bank
    ids_seen = sorted(set(ti7.ravel().tolist()) | set(ans_ids) | set(clean_logits.topk(5, -1).indices.ravel().tolist()))
    np.savez(os.path.join(a.out, "arrays.npz"), layers=np.array(layers), vnorm=np.stack([vnorm[l].cpu().numpy() for l in layers]),
             lens_dot=np.stack([lens_dot[l].cpu().numpy() for l in layers]), diag=diag, tpos=np.array(TPOS),
             valid_rule=valid_rule, ans_tok=ans_tok, allv=np.array(allv), clean_z7=clean_logits[:, AI].cpu().numpy(),
             clean_ti=clean_logits.softmax(-1).topk(5, -1).indices.cpu().numpy(),
             clean_tp=clean_logits.softmax(-1).topk(5, -1).values.cpu().numpy(),
             rows7=rows7, z7=z7, margin7=margin7, lensrank7=lensrank7, lenslogit7=lenslogit7, ti7=ti7, tp7=tp7,
             ans_ids7=np.array(ans_ids), pairs8=np.array(pairs8), neu8=neu8, head8=head8, ident8=ident8, vdy8=vdy8,
             blockexact8=blockexact8, actual8=actual8, prompts=PR.cpu().numpy(), wid=wid.cpu().numpy())
    import transformers
    meta = {"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
            "dtype": "float32", "attn_implementation": "eager", "bos": BOS, "tokens": toks, "classes": CLASSES[:nW],
            "dirs": DIRS, "layers": layers, "S": [S[0], S[-1]], "nS": nS, "T": Tn, "nprompt": a.nprompt,
            "L7": L7, "L22": L22, "KS7": KS7, "n_draw7": N_DRAW7, "dists": DISTS, "nL": nL, "nN": nN, "H": H,
            "countries": COUNTRIES, "rels": RELS, "prompts_d1": [D1[r].format(c=c) for c in COUNTRIES for r in RELS],
            "entity_pos": e1, "wiki": f"{WIKI_REPO}/{WIKI_FILE}", "wiki_sha256": wiki_sha,
            "gsum_max_rel": gsum_max, "gsum_naive_min_rel": gsum_naive_min if a.dry else None,
            "part8_broken_identity_rel": broken8 if a.dry else None, "part6_written_utc": part6_written,
            "dry_fd_rel": fd_rel, "dry_fd_broken_rel": fd_broken if a.dry else None,
            "vocab": {int(i): tok.decode([i]) for i in ids_seen}, "elapsed_s": time.time() - t0,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    status(a.out, "DONE")


if __name__ == "__main__":
    main()
