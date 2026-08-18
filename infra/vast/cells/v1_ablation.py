"""V1(a) — FUNC-style ablation at Qwen2.5-14B (pre-registered in expectations).

Two phases, mirroring the invariant_core_func pipeline on the text-only model:

  ACT  one hooked forward over the frozen corpus: per-layer energy share
       e_U = ||U U^T h||^2 / ||h||^2 at q_proj_in for core32 vs haar32.
       Frozen gate (pre-reg): if median share(core32) <= median share(haar)
       the band is gradient-starved INERT -> STOP, bank the verdict, no
       ablation (the FUNC pipeline's cheap decisive gate).

  ABL  per arm, project the q_proj input onto the complement (x' = x - QQ^T x)
       at EVERY layer; readout = wikitext ppl on the frozen windows. Arms:
       none / core32 / anti32 / haar32 x3 / bottomsigma32 / topsigma32 (from
       base-W SVD, computed in-cell) / topenergy32+128 coordinate sets (banked
       from E7 sums, §5's mandatory structured control).

Banks arrive from the census S3 prefix at cell start (small, seconds).
Projections computed in fp32 on the bf16 stream (flagged). FAIL LOUD.
"""
import json
import os
import subprocess

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def _orth_t(A):
    q, _ = np.linalg.qr(A)
    return torch.as_tensor(np.ascontiguousarray(q), dtype=torch.float32)


def run(cell, out_dir):
    model_dir = cell["model_dir"]
    banks_s3 = cell["banks_s3"]
    topenergy_s3 = cell["topenergy_s3"]
    corpus = np.load(cell.get("corpus_path",
                              os.path.join(model_dir, "shackleton_corpus.npy")))
    n_act = int(cell.get("n_act_windows", 32))
    n_abl = int(cell.get("n_abl_windows", 49))
    K = 32

    bdir = "/workspace/banks"
    subprocess.run(["aws", "s3", "cp", "--recursive", banks_s3, bdir], check=True,
                   capture_output=True)
    subprocess.run(["aws", "s3", "cp", topenergy_s3, "/workspace/topenergy.npz"],
                   check=True, capture_output=True)
    tope = np.load("/workspace/topenergy.npz")

    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=dev,
        attn_implementation=cell.get("attn", "sdpa"))
    model.eval()
    layers = model.model.layers
    NL = len(layers)
    d = layers[0].self_attn.q_proj.in_features

    U = {}
    rng = np.random.default_rng(1337)
    for L in range(NL):
        core = np.load(f"{bdir}/q_proj__L{L}__core32.npy")
        anti = np.load(f"{bdir}/q_proj__L{L}__anti32.npy")
        assert core.shape == (d, K), core.shape
        U[("core32", L)] = _orth_t(core)
        U[("anti32", L)] = _orth_t(anti)
        for s in range(3):
            g = rng.standard_normal((d, K))
            U[(f"haar32_s{s}", L)] = _orth_t(g)
        # GPU SVD: 48 CPU SVDs of 5120^2 cost ~2h billed; on-device ~5 min
        W = layers[L].self_attn.q_proj.weight.detach().to(torch.float32)
        _, _, Vh = torch.linalg.svd(W, full_matrices=False)
        U[("bottomsigma32", L)] = Vh[-K:, :].T.contiguous().cpu()
        U[("topsigma32", L)] = Vh[:K, :].T.contiguous().cpu()
        del Vh
        for k in (32, 128):
            idx = tope[f"L{L:02d}_top{k}"]
            E = np.zeros((d, k)); E[idx, np.arange(k)] = 1.0
            U[(f"topenergy{k}", L)] = torch.as_tensor(E, dtype=torch.float32)
    for key in U:
        U[key] = U[key].to(dev)

    def ppl_pass(windows, project_arm=None, act_accumulate=None):
        handles = []
        if project_arm is not None or act_accumulate is not None:
            for L in range(NL):
                mod = layers[L].self_attn.q_proj
                def mk(L):
                    def hook(module, args):
                        h = args[0]
                        h32 = h.to(torch.float32)
                        if act_accumulate is not None:
                            tot = float(h32.pow(2).sum())
                            for bid in ("core32", "haar32_s0", "haar32_s1", "haar32_s2"):
                                p = h32 @ U[(bid, L)]
                                act_accumulate[(bid, L)] = act_accumulate.get((bid, L), 0.0) \
                                    + float(p.pow(2).sum())
                            act_accumulate[("_tot", L)] = act_accumulate.get(("_tot", L), 0.0) + tot
                            return None
                        Q = U[(project_arm, L)]
                        h32 = h32 - (h32 @ Q) @ Q.T
                        return (h32.to(h.dtype),) + args[1:]
                    return hook
                handles.append(mod.register_forward_pre_hook(mk(L)))
        nll, ntok = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(windows), 4):
                ids = torch.as_tensor(windows[i:i + 4], device=dev)
                out = model(input_ids=ids, labels=ids)
                nt = ids.numel() - ids.shape[0]
                nll += float(out.loss) * nt
                ntok += nt
        for h in handles:
            h.remove()
        return float(np.exp(nll / ntok))

    # ---- ACT gate ----
    acc = {}
    ppl_pass(corpus[:n_act], act_accumulate=acc)
    shares = {}
    for bid in ("core32", "haar32_s0", "haar32_s1", "haar32_s2"):
        shares[bid] = [acc[(bid, L)] / acc[("_tot", L)] for L in range(NL)]
    med_core = float(np.median(shares["core32"]))
    med_haar = float(np.median(shares["haar32_s0"] + shares["haar32_s1"]
                               + shares["haar32_s2"]))
    act = {"median_share_core32": med_core, "median_share_haar": med_haar,
           "per_layer_core": shares["core32"], "gate": "LIVE-candidate"
           if med_core > med_haar else "INERT-STOP"}
    with open(os.path.join(out_dir, "v1abl_act_gate.json"), "w") as f:
        json.dump(act, f, indent=2)
    if med_core <= med_haar:
        return  # pre-registered stop: gradient-starved INERT, no ablation

    # ---- ABL contrast ----
    arms = ["none", "core32", "anti32", "haar32_s0", "haar32_s1", "haar32_s2",
            "bottomsigma32", "topsigma32", "topenergy32", "topenergy128"]
    rows = []
    for arm in arms:
        p = ppl_pass(corpus[:n_abl], project_arm=None if arm == "none" else arm)
        rows.append({"arm": arm, "ppl": p})
        print(f"[v1abl] {arm}: ppl={p:.4f}")
    with open(os.path.join(out_dir, "v1abl_rows.json"), "w") as f:
        json.dump({"arms": rows, "n_abl_windows": n_abl, "k": K,
                   "projection_dtype": "fp32 on bf16 stream",
                   "banks_s3": banks_s3}, f, indent=2)
