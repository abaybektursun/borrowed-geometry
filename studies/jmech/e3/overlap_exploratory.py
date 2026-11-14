"""EXPLORATORY 2026-11-12 (added after the band arms and map were seen; not in SPEC.md): cosine overlap between the
country, capital and answer lens vectors (rows of W_U J_l), CPU only, no forward pass. Reads OUT/meta.json, OUT/clean.npz.
  python overlap_exploratory.py OUT        writes OUT/overlap_exploratory.json"""
import json
import sys

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

MODEL, SHA = "allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"
LENS_REPO, LENS_SHA = "neuronpedia/jacobian-lens", "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENS_FILE = "olmo-3-1025-7b/jlens/Salesforce-wikitext/Olmo-3-1025-7B_jacobian_lens.pt"
out = sys.argv[1]
torch.set_num_threads(8)
idx = json.load(open(hf_hub_download(MODEL, "model.safetensors.index.json", revision=SHA)))
with safe_open(hf_hub_download(MODEL, idx["weight_map"]["lm_head.weight"], revision=SHA), "pt") as f:
    WU = f.get_tensor("lm_head.weight").float()
J = {int(l): v.float() for l, v in torch.load(hf_hub_download(LENS_REPO, LENS_FILE, revision=LENS_SHA), map_location="cpu",
                                              weights_only=True)["J"].items()}
meta = json.load(open(f"{out}/meta.json"))
ANS = np.load(f"{out}/clean.npz")["ANS"]
tok = AutoTokenizer.from_pretrained(MODEL, revision=SHA)
one = lambda s: tok(" " + s, add_special_tokens=False).input_ids[0]
C = meta["countries"]
ent = [one(c) for c in C]
cap = [one(meta["capitals"][c]) for c in C]
res = {"note": "EXPLORATORY: cosines of lens vectors W_U[tok] J_l; diff = (v_t - v_s) over ordered pairs s != t", "layers": {}}
for l in [6, 10, 14, 18, 22, 26, 29]:
    unit = lambda ids: torch.nn.functional.normalize(WU[ids] @ J[l], dim=-1)
    vc, vk = unit(ent), unit(cap)
    va = [unit(ANS[:, r].tolist()) for r in range(3)]
    raw = lambda ids: WU[ids] @ J[l]
    rc, rk, ra = raw(ent), raw(cap), [raw(ANS[:, r].tolist()) for r in range(3)]
    dif = lambda x: torch.stack([x[t] - x[s] for s in range(len(C)) for t in range(len(C)) if s != t])
    cosd = lambda x, y: torch.nn.functional.cosine_similarity(dif(x), dif(y), dim=-1)
    res["layers"][str(l)] = {
        "cos_country_capital_median": float((vc * vk).sum(-1).median()),
        "cos_country_answer_median_by_rel": {meta["rels"][r]: float((vc * va[r]).sum(-1).median()) for r in range(3)},
        "cos_swapdir_country_vs_answer_median_by_rel": {meta["rels"][r]: float(cosd(rc, ra[r]).nan_to_num().median())
                                                        for r in range(3)},
        "cos_swapdir_country_vs_capital_median": float(cosd(rc, rk).median())}
    print(l, json.dumps(res["layers"][str(l)]), flush=True)
json.dump(res, open(f"{out}/overlap_exploratory.json", "w"), indent=1)
