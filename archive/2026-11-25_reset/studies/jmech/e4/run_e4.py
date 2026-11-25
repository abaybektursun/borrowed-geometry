"""JMECH-E4: last-position patching by block, neuron and MLP factor (gate / up); MLP gain on J-lens vectors.

Spec: studies/jmech/e4/SPEC.md. One file, no repo imports, runs on a rented box. Copies model/lens loading, prompts and
the validity rule from studies/jmech/run.py.
  python run_e4.py --out OUT           real run (allenai/Olmo-3-1025-7B, fp32, Neuronpedia lens)
  python run_e4.py --out OUT --dry     tiny random model + random lens; also runs the gates' failing inputs
Writes OUT/STATUS (heartbeat), OUT/meta.json, OUT/arrays.npz (OUT/partial.npz after each part). Fails loud.

Row table (every patched forward is one row): columns part, block, kind, k, draw, rec, don.
  rec / don are prompt indices c*4 + r. kind indexes KINDS. For act/gate/up/both the patched neuron set is
  draw = -1: top-k of the block's ranking; draw >= 0: first k of random permutation `draw`; draw = -2: all neurons.
  part 0 = G_whole, 1 = block profile, 2 = neurons, 3 = factors, 91-94 = dry-run failing inputs (91 G_self: next
  country as donor; 92 G_whole as registered: block 0's MLP unpatched, which cannot fail because block 0's MLP then
  already receives the donor's input; 94 G_whole: block 0's attention unpatched; 93 G_factor: gate-only, all neurons).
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

RELS = ["capital", "language", "continent", "currency"]
D1 = {"capital": "Fact about {c}: the capital city of this country is",
      "language": "Fact about {c}: the main language spoken in this country is",
      "continent": "Fact about {c}: this country is located on the continent of",
      "currency": "Fact about {c}: the currency used in this country is the"}
FACTS = {  # copied from run.py, the 14 countries of JMECH-1 run2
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
COUNTRIES = list(FACTS)                       # JMECH-1 run2 order
KINDS = ["attn", "mlp", "act", "gate", "up", "both", "whole", "whole_skip_mlp0", "whole_skip_attn0"]
K = {k: i for i, k in enumerate(KINDS)}
SEED = 20261112
N_DRAW2, N_DRAW3, N_POP, N_OPT = 20, 10, 2000, 20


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
        cfg.initializer_range = 0.3                 # large enough that a wrong donor moves logits above the tolerances
        model = AutoModelForCausalLM.from_config(cfg).float()
        with torch.no_grad():                 # random RMSNorm weights so the frozen-norm attribution is not trivial
            for n_, p in model.named_parameters():
                if "norm" in n_:
                    p.copy_(1 + 0.3 * torch.randn_like(p))
        lens = {l: torch.eye(64) + 0.1 * torch.randn(64, 64) for l in range(5)}
    else:
        from huggingface_hub import hf_hub_download
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_SHA, dtype=torch.float32)
        ck = torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu", weights_only=True)
        lens = {int(l): J.float() for l, J in ck["J"].items()}
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    assert len(model.model.layers) == model.config.num_hidden_layers
    assert model.lm_head.weight.dtype == torch.float32
    return tok, model, {l: J.to(device) for l, J in lens.items()}


class Hooks:
    """specs: list of (module, 'fwd' | 'pre', fn)."""

    def __init__(self, specs):
        self.specs, self.h = specs, []

    def __enter__(self):
        for mod, kind, fn in self.specs:
            self.h.append(mod.register_forward_pre_hook(fn) if kind == "pre" else mod.register_forward_hook(fn))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


def set_last(dv):
    """Forward hook: replace the module output at the last position with dv [b, d]."""
    def f(m, a, out):
        t = out if torch.is_tensor(out) else out[0]
        t = t.clone()
        t[:, -1] = dv
        return t if torch.is_tensor(out) else (t,) + tuple(out[1:])
    return f


def set_last_masked(dv, mask):
    """Forward hook: at the last position, output[mask] = dv[mask]; dv, mask [b, n]."""
    def f(m, a, out):
        t = out.clone()
        t[:, -1] = torch.where(mask, dv, t[:, -1])
        return t
    return f


def set_last_masked_pre(dv, mask):
    """Forward pre-hook on down_proj: at the last position, input[mask] = dv[mask]."""
    def f(m, a):
        x = a[0].clone()
        x[:, -1] = torch.where(mask, dv, x[:, -1])
        return (x,) + tuple(a[1:])
    return f


def record(store, key):
    def f(m, a, out):
        t = out if torch.is_tensor(out) else out[0]
        store[key] = t[:, -1].detach().clone()
    return f


def record_pre(store, key):
    def f(m, a):
        store[key] = a[0][:, -1].detach().clone()
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model, lens = load(a.dry, device)
    blocks, fnorm, head, emb = model.model.layers, model.model.norm, model.lm_head, model.model.embed_tokens
    nL, nN, d = model.config.num_hidden_layers, model.config.intermediate_size, model.config.hidden_size
    KS = [1, 4, 16, 64] if a.dry else [1, 4, 16, 64, 256, 1024]
    K3 = 16 if a.dry else 256                                       # must be one of KS (Part 2 / Part 3 consistency)
    WU = head.weight
    t0 = time.time()
    status(a.out, f"loaded dry={a.dry} device={device} nL={nL} nN={nN} d={d} lens_layers={len(lens)}")

    # ------------------------------------------------------------ prompts, clean pass with recordings
    countries = COUNTRIES
    nC = len(countries)
    ent = {c: tok(" " + c, add_special_tokens=False).input_ids for c in countries}
    assert all(len(v) == 1 for v in ent.values()), ent
    P = [[BOS] + tok(D1[r].format(c=c), add_special_tokens=False).input_ids for c in countries for r in RELS]
    for i, ids in enumerate(P):
        assert len(ids) == len(P[i % 4]), i
    nPr = len(P)                                                    # 56; index c*4 + r
    rel_of = np.arange(nPr) % 4

    @torch.no_grad()
    def forward(ids, specs=()):
        with Hooks(list(specs)):
            return model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    DON = {k: [None] * nPr for k in ["attn", "mlp", "gate", "up", "act", "emb", "hfin", "logits"]}
    rsum, rcnt = np.zeros(nL), 0
    for r in range(4):
        idx = [c * 4 + r for c in range(nC)]
        st = {}
        specs = [(emb, "fwd", record(st, "emb")), (fnorm, "pre", record_pre(st, "hfin"))]
        for L in range(nL):
            mlp = blocks[L].mlp
            specs += [(blocks[L].self_attn, "fwd", record(st, ("attn", L))), (mlp, "fwd", record(st, ("mlp", L))),
                      (mlp.gate_proj, "fwd", record(st, ("gate", L))), (mlp.up_proj, "fwd", record(st, ("up", L))),
                      (mlp.down_proj, "pre", record_pre(st, ("act", L)))]

            def rn(m, a_, out, L=L):
                t = out if torch.is_tensor(out) else out[0]
                st[("rn", L)] = t[:, 1:].norm(dim=-1).sum().item()   # non-BOS positions
            specs.append((blocks[L], "fwd", rn))
        lg = forward(torch.tensor([P[i] for i in idx], device=device), specs)
        for j, i in enumerate(idx):
            for k in ["attn", "mlp", "gate", "up", "act"]:
                DON[k][i] = torch.stack([st[(k, L)][j] for L in range(nL)])
            DON["emb"][i], DON["hfin"][i], DON["logits"][i] = st["emb"][j], st["hfin"][j], lg[j]
        rsum += np.array([st[("rn", L)] for L in range(nL)])
        rcnt += len(idx) * (len(P[r]) - 1)
    DON = {k: torch.stack(v) for k, v in DON.items()}                # [56, nL, *] or [56, *]
    resid_mean_norm = rsum / rcnt
    act_check = float((DON["act"] - torch.nn.functional.silu(DON["gate"]) * DON["up"]).abs().max())

    # validity (JMECH-1 rule) and answers
    top1 = DON["logits"].argmax(-1).tolist()
    valid_rule = np.zeros((nC, 4), bool)
    ans_tok = np.zeros((nC, 4), np.int64)
    for c in range(nC):
        for r in range(4):
            s_ = tok.decode([top1[c * 4 + r]]).strip().lower()
            valid_rule[c, r] = len(s_) >= 2 and any(x.lower().startswith(s_) for x in FACTS[countries[c]][r])
            ans_tok[c, r] = top1[c * 4 + r]
    if a.dry:   # random model: every cell valid, distinct synthetic answer tokens so that terms exist
        valid = np.ones((nC, 4), bool)
        ans_tok = np.array([[1000 + 4 * c + r for r in range(4)] for c in range(nC)])
    else:
        valid = valid_rule
    ans_ids = sorted(set(ans_tok.ravel().tolist()))
    aidx = {t: i for i, t in enumerate(ans_ids)}
    ans = np.vectorize(aidx.get)(ans_tok)                           # [nC, 4] index into ans_ids
    AI = torch.tensor(ans_ids, device=device)
    nT = len(ans_ids)
    clean_z = DON["logits"][:, AI].cpu().numpy()                     # [56, nT]
    ctop = DON["logits"].softmax(-1).topk(5, -1)
    status(a.out, f"clean pass: valid {int(valid_rule.sum())}/{nC * 4}, countries all-4 valid {int(valid_rule.all(1).sum())}, "
                  f"nT={nT}, act=silu(gate)*up max abs {act_check:.2e}")

    # split of unordered pairs
    upairs = [(i, j) for i in range(nC) for j in range(i + 1, nC)]
    perm = np.random.default_rng(SEED).permutation(len(upairs))
    disc = {upairs[i] for i in perm[:45]}
    is_disc = lambda s, t: (min(s, t), max(s, t)) in disc

    def ent_in_ok(s, t, A):
        return valid[s, A] and valid[t, A] and ans[s, A] != ans[t, A]

    def rel_ok(s, A, A2):
        return valid[s, A] and valid[s, A2] and ans[s, A] != ans[s, A2]

    # ------------------------------------------------------------ executor
    rng_draw = np.random.default_rng(SEED + 1)
    perms = {L: torch.from_numpy(np.stack([rng_draw.permutation(nN) for _ in range(N_DRAW2)])).to(device)
             for L in range(nL)}
    rank = {}
    masks = {}

    def get_mask(L, k, draw):
        key = (L, k, draw)
        if key not in masks:
            m = torch.zeros(nN, dtype=torch.bool, device=device)
            if draw == -2:
                m[:] = True
            elif draw == -1:
                m[rank[L][:k]] = True
            else:
                m[perms[L][draw, :k]] = True
            masks[key] = m
        return masks[key]

    ROWS, Z, TI, TP = [], [], [], []

    def specs_for(R):
        L, kind = int(R[0, 1]), KINDS[int(R[0, 2])]
        don = torch.from_numpy(R[:, 6]).to(device)
        if kind == "attn":
            return [(blocks[L].self_attn, "fwd", set_last(DON["attn"][don, L]))]
        if kind == "mlp":
            return [(blocks[L].mlp, "fwd", set_last(DON["mlp"][don, L]))]
        if kind.startswith("whole"):
            sp = [(emb, "fwd", set_last(DON["emb"][don]))]
            for L2 in range(nL):
                if not (kind == "whole_skip_attn0" and L2 == 0):
                    sp.append((blocks[L2].self_attn, "fwd", set_last(DON["attn"][don, L2])))
                if not (kind == "whole_skip_mlp0" and L2 == 0):
                    sp.append((blocks[L2].mlp, "fwd", set_last(DON["mlp"][don, L2])))
            return sp
        mask = torch.stack([get_mask(L, int(k), int(dr)) for k, dr in R[:, 3:5]])
        mlp = blocks[L].mlp
        if kind == "act":
            return [(mlp.down_proj, "pre", set_last_masked_pre(DON["act"][don, L], mask))]
        sp = []
        if kind in ("gate", "both"):
            sp.append((mlp.gate_proj, "fwd", set_last_masked(DON["gate"][don, L], mask)))
        if kind in ("up", "both"):
            sp.append((mlp.up_proj, "fwd", set_last_masked(DON["up"][don, L], mask)))
        return sp

    def execute(rows, label):
        rows = np.asarray(rows, np.int64)
        n = len(rows)
        z = np.zeros((n, nT), np.float32)
        ti = np.zeros((n, 5), np.int32)
        tp = np.zeros((n, 5), np.float32)
        key = rows[:, 1] * 1000 + rows[:, 2] * 10 + rel_of[rows[:, 5]]
        t1, done, nb = time.time(), 0, 0
        for kv in np.unique(key):
            gi = np.where(key == kv)[0]
            for j in range(0, len(gi), a.bs):
                ch = gi[j:j + a.bs]
                R = rows[ch]
                ids = torch.tensor([P[i] for i in R[:, 5]], device=device)
                lg = forward(ids, specs_for(R))
                z[ch] = lg[:, AI].cpu().numpy()
                top = lg.softmax(-1).topk(5, -1)
                ti[ch], tp[ch] = top.indices.cpu().numpy(), top.values.cpu().numpy()
                done += len(ch)
                nb += 1
                if nb % 100 == 0:
                    status(a.out, f"{label}: {done}/{n} rows, {done / (time.time() - t1):.0f} rows/s")
        ROWS.append(rows), Z.append(z), TI.append(ti), TP.append(tp)
        status(a.out, f"{label} done: {n} rows in {time.time() - t1:.0f} s")
        np.savez(os.path.join(a.out, "partial.npz"), rows=np.concatenate(ROWS), z=np.concatenate(Z),
                 ti=np.concatenate(TI), tp=np.concatenate(TP), clean_z=clean_z, ans=ans, valid=valid)
        return z

    def donors_of(s, A):
        """(donor prompt) list for recipient (s, A): entity donors, relation donors, self."""
        return [t * 4 + A for t in range(nC) if t != s] + [s * 4 + A2 for A2 in range(4) if A2 != A] + [s * 4 + A]

    # ------------------------------------------------------------ G_whole and Part 1
    rows = [(0, 0, K["whole"], 0, 0, s * 4 + A, dn) for s in range(nC) for A in range(4) for dn in donors_of(s, A)]
    if a.dry:
        rows += [(92, 0, K["whole_skip_mlp0"], 0, 0, s * 4 + A, dn) for s in range(nC) for A in range(4)
                 for dn in donors_of(s, A)]
        rows += [(94, 0, K["whole_skip_attn0"], 0, 0, s * 4 + A, dn) for s in range(nC) for A in range(4)
                 for dn in donors_of(s, A)]
        rows += [(91, L, K["mlp"], 0, 0, s * 4 + A, ((s + 1) % nC) * 4 + A) for L in range(nL) for s in range(nC)
                 for A in range(4)]
    execute(rows, "G_whole")
    rows = [(1, L, K[kd], 0, 0, s * 4 + A, dn) for L in range(nL) for kd in ("attn", "mlp") for s in range(nC)
            for A in range(4) for dn in donors_of(s, A)]
    z1 = execute(rows, "part1")
    rows1 = np.asarray(rows)

    # block selection: mean in-context m_ent of the MLP patch on discovery terms
    def m_ent_in(zrow, rec, s, t, A):
        hi, lo = ans[t, A], ans[s, A]
        return (zrow[hi] - zrow[lo]) - (clean_z[rec, hi] - clean_z[rec, lo])

    sel_score = np.full(nL, np.nan)
    for L in range(nL):
        vals = []
        for ri in np.where((rows1[:, 1] == L) & (rows1[:, 2] == K["mlp"]))[0]:
            rec, dn = rows1[ri, 5], rows1[ri, 6]
            s, A, t = rec // 4, rec % 4, dn // 4
            if dn % 4 == A and t != s and ent_in_ok(s, t, A) and is_disc(s, t):
                vals.append(m_ent_in(z1[ri], rec, s, t, A))
        sel_score[L] = np.mean(vals)
    sel = [int(x) for x in np.argsort(-sel_score)[:4]]
    status(a.out, f"selected MLP blocks {sel}; discovery in-context m_ent {[round(float(sel_score[L]), 3) for L in sel]}")

    # ------------------------------------------------------------ Part 2: attribution ranking, neuron patches
    disc_items = [(s, t, A) for s in range(nC) for t in range(nC) for A in range(4)
                  if s != t and is_disc(s, t) and ent_in_ok(s, t, A)]
    held_items = [(s, t, A) for s in range(nC) for t in range(nC) for A in range(4)
                  if s != t and not is_disc(s, t) and ent_in_ok(s, t, A)]
    rel_items = [(s, A, A2) for s in range(nC) for A in range(4) for A2 in range(4) if A2 != A and rel_ok(s, A, A2)]
    rec_d = torch.tensor([s * 4 + A for s, t, A in disc_items], device=device)
    don_d = torch.tensor([t * 4 + A for s, t, A in disc_items], device=device)
    du = WU[torch.tensor([ans_tok[t, A] for s, t, A in disc_items], device=device)] - \
        WU[torch.tensor([ans_tok[s, A] for s, t, A in disc_items], device=device)]
    hf = DON["hfin"][rec_d]
    u = du * fnorm.weight / torch.sqrt(hf.pow(2).mean(-1, keepdim=True) + fnorm.variance_epsilon)
    attr_score, attr_identity, attr_identity_broken = {}, {}, {}
    for L in sel:
        pff = blocks[L].post_feedforward_layernorm
        y = DON["mlp"][rec_d, L]
        v = u * pff.weight / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + pff.variance_epsilon)
        da = DON["act"][don_d, L] - DON["act"][rec_d, L]
        Dw = blocks[L].mlp.down_proj.weight                         # [d, nN]
        attr = da * (v @ Dw)                                         # [items, nN]
        direct = (v * (DON["mlp"][don_d, L] - y)).sum(-1)            # frozen-norm direct effect of the whole difference
        attr_identity[L] = float(((attr.sum(-1) - direct).abs().max() / direct.abs().max()).item())
        if a.dry:
            sh = da[:, torch.randperm(nN, generator=torch.Generator().manual_seed(0)).to(device)]
            attr_identity_broken[L] = float((((sh * (v @ Dw)).sum(-1) - direct).abs().max() / direct.abs().max()).item())
        sc = attr.mean(0)
        attr_score[L] = sc.cpu().numpy()
        rank[L] = torch.argsort(sc, descending=True)
    status(a.out, f"attribution identity rel err {attr_identity}; broken {attr_identity_broken}")

    rows = []
    for L in sel:
        for s, t, A in held_items:
            for k in KS:
                rows += [(2, L, K["act"], k, dr, s * 4 + A, t * 4 + A) for dr in [-1] + list(range(N_DRAW2))]
        rows += [(2, L, K["act"], KS[-1], -1, i, i) for i in range(nPr)]
    execute(rows, "part2")

    # ------------------------------------------------------------ Part 3: factor patches
    items3 = [(s * 4 + A, t * 4 + A) for s, t, A in held_items] + [(s * 4 + A, s * 4 + A2) for s, A, A2 in rel_items]
    rows = []
    for L in sel:
        for kd in ("gate", "up", "both"):
            for dr in [-1] + list(range(N_DRAW3)):
                rows += [(3, L, K[kd], K3, dr, rec, dn) for rec, dn in items3]
            rows += [(3, L, K[kd], K3, -1, i, i) for i in range(nPr)] + [(3, L, K[kd], nN, -2, i, i) for i in range(nPr)]
        rows += [(3, L, K["both"], nN, -2, rec, dn) for rec, dn in items3]
        if a.dry:
            rows += [(93, L, K["gate"], nN, -2, rec, dn) for rec, dn in items3]
    execute(rows, "part3")

    # ------------------------------------------------------------ Part 4: MLP gain, weights + lens only
    src = list(range(nL - 2))                                        # real: 0..29; MLP of block l+1
    g = torch.Generator(device=device).manual_seed(SEED)
    assert len(tok) <= WU.shape[0], (len(tok), WU.shape)
    toks =torch.from_numpy(np.random.default_rng(SEED).choice(len(tok), N_POP, replace=False)).to(device)
    Q, Rq = torch.linalg.qr(torch.randn(d, d, generator=g, device=device))
    Q = Q * torch.sign(torch.diagonal(Rq)).unsqueeze(0)              # Haar
    rand1 = torch.nn.functional.normalize(torch.randn(N_POP, d, generator=g, device=device), dim=-1)
    rand2 = torch.nn.functional.normalize(torch.randn(N_POP, d, generator=g, device=device), dim=-1)
    unit = lambda x: torch.nn.functional.normalize(x, dim=-1)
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
        J = unit(WU[toks] @ lens[l])
        jmean_norm[li] = float(J.mean(0).norm())
        cols = torch.from_numpy(rng_col.choice(nN, min(N_POP, nN), replace=False)).to(device)
        pops = {"J": J, "centered": unit(J - J.mean(0)), "logit": unit(WU[toks]), "rotated": J @ Q.T,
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
    med = np.nanmedian(gnorm, -1)                                    # [pop, layer] raw norms
    gain_med_J = med[0] / med[POPS.index("random")]
    lstar = src[int(np.argmax(gain_med_J))]
    mlp, al = blocks[lstar + 1].mlp, float(resid_mean_norm[lstar])
    J = unit(WU[toks] @ lens[lstar])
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
    status(a.out, f"part4 done: l*={lstar} sum(c)-1 max {csum_err:.2e} mlp recompute rel err {mlp_err:.2e}")

    # ------------------------------------------------------------ bank
    rows, z, ti, tp = (np.concatenate(x) for x in (ROWS, Z, TI, TP))
    ids_seen = sorted(set(ti.ravel().tolist()) | set(ctop.indices.ravel().tolist()) | set(ans_ids))
    np.savez(os.path.join(a.out, "arrays.npz"), rows=rows, z=z, ti=ti, tp=tp, clean_z=clean_z,
             clean_ti=ctop.indices.cpu().numpy(), clean_tp=ctop.values.cpu().numpy(), ans=ans, ans_tok=ans_tok,
             valid=valid, valid_rule=valid_rule, sel=np.array(sel), sel_score=sel_score,
             rank=np.stack([rank[L].cpu().numpy() for L in sel]), attr_score=np.stack([attr_score[L] for L in sel]),
             perms=np.stack([perms[L].cpu().numpy() for L in sel]).astype(np.int16), upairs=np.array(upairs),
             disc_idx=perm[:45], resid_mean_norm=resid_mean_norm, gnorm=gnorm, opt_norm=opt_norm,
             jmean_norm=jmean_norm, share_J=share["J"], share_rot=share["rotated"], src=np.array(src))
    import transformers
    meta = {"model": MODEL, "model_sha": MODEL_SHA, "lens": f"{LENS_REPO}@{LENS_SHA}/{LENS_FILE}", "dry": a.dry,
            "dtype": "float32", "bos": BOS, "countries": countries, "rels": RELS, "d1": D1, "kinds": KINDS,
            "KS": KS, "K3": K3, "n_draw2": N_DRAW2, "n_draw3": N_DRAW3, "nL": nL, "nN": nN, "d": d, "nT": nT,
            "answer_ids": ans_ids, "answer_tokens": [tok.decode([t]) for t in ans_ids], "pops": POPS, "lstar": lstar,
            "prompts": [D1[r].format(c=c) for c in countries for r in RELS],
            "vocab": {int(i): tok.decode([i]) for i in ids_seen}, "act_check_max_abs": act_check,
            "attr_identity_rel": {str(k): v for k, v in attr_identity.items()},
            "attr_identity_broken_rel": {str(k): v for k, v in attr_identity_broken.items()},
            "part4_csum_err": csum_err, "part4_mlp_recompute_rel": mlp_err, "elapsed_s": time.time() - t0,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    status(a.out, "DONE")


if __name__ == "__main__":
    main()
