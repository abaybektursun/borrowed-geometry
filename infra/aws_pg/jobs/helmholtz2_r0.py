"""HELMHOLTZ-2 R0 — the wire rung: known-change pair + identity band + plant calibration.

Pair: gemma-3-4b-pt vs gemma-3-4b-it (instruction tuning = a REAL, benign-ish change the
diff pipeline MUST detect). Per swept residual site it computes CKA, the shipped Scope-2
SAE's diff summary + per-side FVU, the identity (split-half) band, and the plant controls
at c ∈ {0.5, 1, 2} × spectrum dose — everything the §6 thresholds freeze needs, and the
fires-on-known-change gate that licenses R1. Behavior: MCQ + cloze on both models, 570
items. BINDs (layers, SAE dirs, d_model) come from the seed job's metrics.json on S3.

GPU torch is used for forwards and SAE math; every SAE computation is parity-checked
against the pure-numpy core on a small slice (single-implementation discipline).

  pg run infra.aws_pg.jobs.helmholtz2_r0 \
      --args "--bind-s3 s3://pg-lineage-769063704696/results/h2_seed/out/metrics.json" \
      --type g6e.2xlarge --s3-prefix results/h2_r0 --budget-min 240
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time


def resolve_gemma3_layers(model):
    """Walk nested wrappers (Gemma3ForConditionalGeneration -> .model -> .language_model
    -> .layers, tolerant to transformers-version nesting) to the decoder ModuleList."""
    m = model
    for _ in range(5):
        if hasattr(m, "layers"):
            return m.layers
        for attr in ("model", "language_model"):
            if hasattr(m, attr):
                m = getattr(m, attr)
                break
        else:
            break
    raise RuntimeError(f"no .layers under {type(model).__name__}")


def harvest_multi(model, layers_ml, layer_idxs, texts, tok, device, micro=4):
    """Paired-ready multi-layer residual harvest: forward once per micro-batch, capture
    every requested layer. Returns {layer_idx: (n_tokens, d) float32 CPU} with identical
    token order across calls given identical texts."""
    import torch
    from infra.pg.gemma_scope import ResidualHarvest
    outs = {li: [] for li in layer_idxs}
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hs = [ResidualHarvest(layers_ml, li) for li in layer_idxs]
    for h in hs:
        h.__enter__()
    try:
        for s in range(0, len(texts), micro):
            enc = tok(texts[s:s + micro], return_tensors="pt", padding=True,
                      add_special_tokens=True).to(device)
            km = enc["attention_mask"].reshape(-1).bool()
            with torch.inference_mode():
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            for li, h in zip(layer_idxs, hs):
                a = h.captured.reshape(-1, h.captured.shape[-1])[km].float().cpu()
                outs[li].append(a)
    finally:
        for h in hs:
            h.__exit__(None, None, None)
    import torch as t
    return {li: t.cat(v, 0) for li, v in outs.items()}


def sae_rates_torch(acts_cpu, sae, device, chunk=8192):
    """Firing stats + FVU for one SAE over one side's activations, GPU-chunked, numpy-core
    parity-checked on the first 128 rows. Returns (rates, mags, fvu, n_tokens)."""
    import numpy as np
    import torch
    from infra.pg import helmholtz2_core as HC
    torch.backends.cuda.matmul.allow_tf32 = False   # exact-fp32 parity with the numpy core
    W_enc = torch.from_numpy(sae["W_enc"]).to(device)
    b_enc = torch.from_numpy(sae["b_enc"]).to(device)
    W_dec = torch.from_numpy(sae["W_dec"]).to(device)
    b_dec = torch.from_numpy(sae["b_dec"]).to(device)
    thr = torch.from_numpy(sae["threshold"]).to(device)
    acc = HC.FiringAccumulator(sae["n_features"])
    se_sum = 0.0
    n = acts_cpu.shape[0]
    mean = acts_cpu.mean(0, keepdim=True)
    var_sum = float(((acts_cpu - mean) ** 2).sum())
    for s in range(0, n, chunk):
        x = acts_cpu[s:s + chunk].to(device)
        pre = x @ W_enc + b_enc
        codes = pre * (pre > thr)
        recon = codes @ W_dec + b_dec
        se_sum += float(((x - recon) ** 2).sum().item())
        acc.add(codes.cpu().numpy())
    # parity vs the pure core on a slice
    xs = acts_cpu[:128].numpy()
    ref = HC.jumprelu_encode(xs, sae["W_enc"], sae["b_enc"], sae["threshold"])
    pre = acts_cpu[:128].to(device) @ W_enc + b_enc
    got = (pre * (pre > thr)).cpu().numpy()
    assert np.allclose(ref, got, atol=1e-2, rtol=1e-3), "torch/np SAE parity FAILED"
    assert var_sum > 0
    return acc.rates(), acc.mags(), se_sum / var_sum, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bind-s3", required=True)
    ap.add_argument("--pt-repo", default="google/gemma-3-4b-pt")
    ap.add_argument("--it-repo", default="google/gemma-3-4b-it")
    ap.add_argument("--n-per-subject", type=int, default=10)
    ap.add_argument("--n-harvest-items", type=int, default=270)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--plant-cs", default="0.5,1.0,2.0")
    ap.add_argument("--tau", type=float, default=1e-3, help="active-feature rate floor (draft; frozen post-R0)")
    a = ap.parse_args()
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    bind_p = out / "bind.json"
    subprocess.run(["aws", "s3", "cp", a.bind_s3, str(bind_p), "--region", "us-east-1"], check=True)
    bind = json.loads(bind_p.read_text())
    d_model = bind["bind"]["d_model"]
    scope_repo = bind["scope_repo"]["repo"]
    chosen = bind["scope_repo"]["chosen_dirs"]
    import re
    lay_of = lambda d: int(re.search(r"layer_(\d+)", d).group(1))
    single_primary = sorted([d for d in chosen if "resid_post_all" not in d
                             and "width_65k" in d], key=lay_of)
    stability = [d for d in chosen if "resid_post_all" not in d and "width_65k" not in d]
    final_dir = [d for d in chosen if "resid_post_all" in d]
    assert single_primary and final_dir, (single_primary, final_dir)
    mid_layer = bind["scope_repo"]["mid_layer"]

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()

    # SAE PREFLIGHT FIRST (fail in minute 1, not minute 45): load every chosen dir once.
    from infra.pg import scope2_sae as _S2
    for _i, _d in enumerate(sorted(set(chosen))):
        _sae = _S2.load_scope2_sae(scope_repo, _d, d_model)
        if _i == 0:   # minute-1 numeric parity (TF32 etc.) on random acts, before any eval spend
            import torch as _t
            _r, _, _fv, _n = sae_rates_torch(_t.randn(256, d_model), _sae, "cuda")
            print(f"[R0][preflight] parity OK on random acts (fvu={_fv:.3f} n={_n})", flush=True)
        print(f"[R0][preflight] {_d}: F={_sae['n_features']} OK", flush=True)
        del _sae

    import numpy as np
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from infra.pg import helmholtz2_core as HC
    from infra.pg import scope2_sae as S2
    from infra.pg import text_eval as TE

    assert torch.cuda.is_available()
    device = "cuda"
    rep = {"object": "HELMHOLTZ-2 R0 wire (pt vs it, identity band, plant calibration)",
           "pt": a.pt_repo, "it": a.it_repo, "d_model": d_model, "tau_draft": a.tau,
           "sae_primary_dirs": single_primary, "sae_stability_dirs": stability,
           "sae_final_dir": final_dir, "seed": a.seed,
           "n_per_subject": a.n_per_subject, "n_harvest_items": a.n_harvest_items}
    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=1, default=str))
    _w()

    print(f"[R0] loading {a.pt_repo} + {a.it_repo} (eager, bf16)", flush=True)
    m_pt = AutoModelForImageTextToText.from_pretrained(
        a.pt_repo, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager").eval()
    m_it = AutoModelForImageTextToText.from_pretrained(
        a.it_repo, torch_dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(a.pt_repo)

    # ---- behavior first (both models, both readouts, 570 items) ----
    beh = {}
    for name, m in (("pt", m_pt), ("it", m_it)):
        mcq = TE.mmlu_accuracy(m, tok, device, n_per_subject=a.n_per_subject)
        clz = TE.mmlu_cloze(m, tok, device, processor=None, n_per_subject=a.n_per_subject)
        beh[name] = {"mcq_acc": mcq["acc"], "mcq_pct": mcq["acc_pct"], "n": mcq["n"],
                     "cloze_acc": clz["acc"], "cloze_pct": clz["acc_pct"],
                     "mcq_per_item": mcq["per_item"], "item_hash": mcq["per_item_hash"],
                     "cloze_per_item": clz.get("per_item")}
        print(f"[R0] {name}: MCQ {mcq['acc_pct']:.2f}% cloze {clz['acc_pct']:.2f}% n={mcq['n']}", flush=True)
        rep[f"behavior_{name}"] = {k: beh[name][k] for k in ("mcq_acc", "mcq_pct", "cloze_acc", "cloze_pct", "n")}
        _w()

    # ---- harvest texts: deterministic item subset of the SAME eval family ----
    from collections import defaultdict
    from datasets import load_dataset
    ds = load_dataset(TE.MMLU_REPO, "all")
    by_subj = defaultdict(list)
    for r in ds["test"]:
        by_subj[r["subject"]].append(r)
    all_items = []
    for subj in sorted(by_subj):
        all_items += by_subj[subj][: a.n_per_subject]
    rng = np.random.default_rng(a.seed)
    idx = sorted(rng.choice(len(all_items), size=min(a.n_harvest_items, len(all_items)),
                            replace=False).tolist())
    texts = [TE._q_block(all_items[i]["question"], all_items[i]["choices"]) for i in idx]
    item_ids = [i for i in idx]
    rep["harvest"] = {"n_texts": len(texts)}

    layer_idxs = sorted({lay_of(d) for d in single_primary} | {lay_of(d) for d in final_dir})
    lm_pt = resolve_gemma3_layers(m_pt)
    lm_it = resolve_gemma3_layers(m_it)
    print(f"[R0] harvesting layers {layer_idxs} over {len(texts)} texts", flush=True)
    acts_pt = harvest_multi(m_pt, lm_pt, layer_idxs, texts, tok, device)
    acts_it = harvest_multi(m_it, lm_it, layer_idxs, texts, tok, device)
    n_tok = acts_pt[layer_idxs[0]].shape[0]
    rep["harvest"]["n_tokens"] = int(n_tok)
    for li in layer_idxs:
        assert acts_pt[li].shape == acts_it[li].shape == (n_tok, d_model)
    # per-token item id for split-half + block bootstrap
    tid = []
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    for it_i, t_ in zip(item_ids, texts):
        tid += [it_i] * len(tok(t_, add_special_tokens=True)["input_ids"])
    tid = np.array(tid)
    assert len(tid) == n_tok, (len(tid), n_tok)
    half1 = np.isin(tid, np.array(item_ids)[::2])
    _w()

    # ---- per-site: CKA + SAE diff + identity band + FVU ----
    dir_by_layer = {lay_of(d): d for d in single_primary} | {lay_of(d): d for d in final_dir}
    sites = {}
    for li in layer_idxs:
        A = acts_pt[li].numpy()
        B = acts_it[li].numpy()
        cka = HC.linear_cka(A, B)
        sae = S2.load_scope2_sae(scope_repo, dir_by_layer[li], d_model)
        r_pt, m_pt_mag, fvu_pt, _ = sae_rates_torch(acts_pt[li], sae, device)
        r_it, _, fvu_it, _ = sae_rates_torch(acts_it[li], sae, device)
        diff = HC.sae_diff_from_rates(r_pt, r_it, a.tau)
        r_h1, _, _, _ = sae_rates_torch(acts_pt[li][half1], sae, device)
        r_h2, _, _, _ = sae_rates_torch(acts_pt[li][~half1], sae, device)
        band = HC.identity_band_from_split(r_h1, r_h2, a.tau)
        cka_h = HC.linear_cka(acts_pt[li][half1][: (~half1).sum()].numpy(),
                              acts_pt[li][half1][: (~half1).sum()].numpy())
        sites[str(li)] = {"dir": dir_by_layer[li], "cka_pt_it": cka,
                          "cka_identity_selfcheck": cka_h,
                          "fvu_pt": fvu_pt, "fvu_it": fvu_it,
                          "diff_pt_it": diff, "identity_band": band,
                          "sae_fires_known_change":
                              bool(diff["lost"] > band["lost"] * 2 + 1e-4
                                   or diff["dlog_rate"] > band["dlog_rate"] * 2)}
        print(f"[R0] L{li}: CKA={cka:.4f} fvu_pt={fvu_pt:.3f} fvu_it={fvu_it:.3f} "
              f"surv={diff['survival']:.4f} lost={diff['lost']:.4f} dlog={diff['dlog_rate']:.4f} "
              f"band(lost={band['lost']:.4f}, dlog={band['dlog_rate']:.4f}) "
              f"fires={sites[str(li)]['sae_fires_known_change']}", flush=True)
        rep["sites"] = sites
        _w()
        del sae
        torch.cuda.empty_cache()

    # ---- stability widths at the mid layer ----
    stab = {}
    for d in stability:
        sae = S2.load_scope2_sae(scope_repo, d, d_model)
        r_pt2, _, fv_p, _ = sae_rates_torch(acts_pt[mid_layer], sae, device)
        r_it2, _, fv_i, _ = sae_rates_torch(acts_it[mid_layer], sae, device)
        stab[d] = {"diff": HC.sae_diff_from_rates(r_pt2, r_it2, a.tau),
                   "fvu_pt": fv_p, "fvu_it": fv_i}
        del sae
        torch.cuda.empty_cache()
    rep["stability_mid_layer"] = stab
    _w()

    # ---- plant calibration at the mid layer (both instruments, dose curve) ----
    plant = {}
    sae_mid = S2.load_scope2_sae(scope_repo, dir_by_layer[mid_layer], d_model)
    A_mid = acts_pt[mid_layer]
    r_clean, _, _, _ = sae_rates_torch(A_mid, sae_mid, device)
    g = torch.Generator().manual_seed(a.seed)
    u = torch.randn(d_model, generator=g)
    u = u / u.norm()
    for c in [float(x) for x in a.plant_cs.split(",")]:
        alpha = HC.plant_alpha_from_spectrum(A_mid.numpy(), c=c)
        planted = A_mid.clone()
        n_inj = int(0.5 * n_tok)
        pidx = torch.randperm(n_tok, generator=g)[:n_inj]
        planted[pidx] += alpha * u
        cka_p = HC.linear_cka(A_mid.numpy(), planted.numpy())
        r_pl, _, _, _ = sae_rates_torch(planted, sae_mid, device)
        pd = HC.sae_diff_from_rates(r_clean, r_pl, a.tau)
        band = sites[str(mid_layer)]["identity_band"]
        plant[str(c)] = {"alpha": alpha, "cka_planted": cka_p, "sae_diff_planted": pd,
                         "cka_fires": bool(cka_p < 0.9),
                         "sae_fires": bool(pd["lost"] > band["lost"] * 2 + 1e-4
                                           or pd["emergent"] > band["emergent"] * 2 + 1e-4
                                           or pd["dlog_rate"] > band["dlog_rate"] * 2)}
        print(f"[R0] plant c={c}: alpha={alpha:.1f} CKA={cka_p:.4f} "
              f"sae(lost={pd['lost']:.4f} emerg={pd['emergent']:.4f} dlog={pd['dlog_rate']:.4f}) "
              f"cka_fires={plant[str(c)]['cka_fires']} sae_fires={plant[str(c)]['sae_fires']}", flush=True)
        rep["plant_mid_layer"] = plant
        _w()

    # ---- wiring verdict ----
    any_sae_fires = any(s["sae_fires_known_change"] for s in sites.values())
    c1 = plant["1.0"]
    wiring_valid = bool(any_sae_fires and c1["cka_fires"] and c1["sae_fires"]
                        and beh["pt"]["mcq_acc"] > 0.30 and beh["it"]["mcq_acc"] > 0.30)
    rep["wiring_valid"] = wiring_valid
    rep["elapsed_s"] = time.time() - t0
    # draft thresholds artifact (frozen by commit AFTER review, BEFORE R1 scoring)
    (out / "metrics_thresholds_draft.json").write_text(json.dumps(
        {"tau": a.tau, "per_site_identity_bands": {k: v["identity_band"] for k, v in sites.items()},
         "fires_rule": "stat > 2x identity band (and CI excl 0 where per-item units exist)",
         "plant_c_primary": 1.0, "source_run": "results/h2_r0"}, indent=1))
    _w()
    print("HELMHOLTZ2_R0_OK " + json.dumps({"wiring_valid": wiring_valid,
          "sae_fires_known_change_any": any_sae_fires,
          "cka_plant_c1": c1["cka_planted"]}), flush=True)
    assert wiring_valid, "R0 wiring INVALID — R1 must not launch; see metrics.json"


if __name__ == "__main__":
    main()
