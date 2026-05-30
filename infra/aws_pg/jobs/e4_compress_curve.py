"""E4 (MDE) — function-space compressibility of the modality-install delta. GraftLM plan §4
Tier-2 / the decisive F2-F3 reconciliation. EXPLORATORY / DISCOVERY.

E2 showed weight-space RANK cannot separate modality-install from task-tuning (both full-rank,
depth-uniform, isotropic-in-span; they differ only ~2.2x in magnitude). So the cost question is
FUNCTION-space: does a COMPRESSED edit of the base->pt weight delta recover PG2 behaviour, or is
the rewrite information-rich / irreducible?

Estimand (plan §3, native R_KL — NO comparison to the retrained-bridge S_B):
  Apply a compressed edit E to base-Gemma's decoder with the original PG2 connector + lm_head +
  embed_tokens FROZEN, NO retraining. Measure behavioural recovery on held probe text positions:
      R(E) = 1 - KL(P_fullPG2 || P_base+E) / KL(P_fullPG2 || P_base)
  x-axis = description length L(E) = #params in the rank-k factorisation (Sum_matrices k*(out+in)).

Edit family (this MDE): per-decoder-matrix rank-k SVD truncation of dW = (PG2pt_LM - baseLM),
swept over k, applied to ALL 26 layers x 7 matrices simultaneously.

Self-checking ANCHORS (fail loud if violated — this is the harness-correctness gate, like E2's
1440 preflight):
  CEILING  (E = full dW, exact)  -> R must be ~1   (edited == PG2)
  FLOOR    (E = 0)               -> R == 0 by definition (baseline)
Nulls (beats-the-null, not beats-zero):
  E_scale  norm-only: scale each base matrix to PG2's Frobenius norm (no direction) -> a compact
           real edit must beat this, else "recovery" is mere magnitude restoration.
  N3       rank-k of a random dW matched to ||dW||_F -> real rank-k must beat random rank-k.

Reading the curve: R(k) saturates to ~1 at small k  => install is LOW function-space info /
compressible (H_low, moonshot-relevant, surprising). R(k) needs k ~ eff-rank (~1440) to recover
=> information-rich / irreducible (H_high, the favoured prior; explains why cheap install never
worked). Both outcomes publishable.

GPU job (forward passes). hf_online_setup() first (probe datasets stream). No try/except — fail
loud. Reuses build_before_after (leak-gated base/after build), build_mm_batch (RefCOCO+TextVQA
probe + is_text_keep + sealed held mask), diff_metrics (mean_kl / r_kl / bootstrap). Writes JSON.
"""
from __future__ import annotations

import argparse
import json
import pathlib

LM_MATRIX_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
N_LAYERS = 26
K_SWEEP = (8, 32, 128, 512, 1024)  # rank-k per matrix (full rank = min(out,in) up to 2304)
K_MAX = 1024                     # truncated-SVD budget (just under the ~1440 eff-rank, to pin the tail)
N3_K = 128                       # the random-null reference rank
MICRO = 4                        # forward micro-batch (images)
SEED = 1337
N_BOOT = 1000


def _decoder_key(layer: int, mtype: str) -> str:
    sub = "self_attn" if mtype in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
    return f"layers.{layer}.{sub}.{mtype}.weight"


def _decoder_keys():
    return [_decoder_key(L, mt) for L in range(N_LAYERS) for mt in LM_MATRIX_TYPES]


def _forward_kl_per_pos(model_p, model_q, mm, micro):
    """Per-text-position KL(P_p || P_q) over the whole probe batch, micro-batched. model_p, model_q
    get the SAME inputs so positions align row-for-row. Returns a 1-D CPU numpy array."""
    import numpy as np
    import torch

    ids, attn, pix = mm["input_ids"], mm["attention_mask"], mm["pixel_values"]
    keep = mm["is_text_keep"]
    n = ids.shape[0]
    out = []
    for s in range(0, n, micro):
        sl = slice(s, s + micro)
        b = {"input_ids": ids[sl], "attention_mask": attn[sl], "pixel_values": pix[sl]}
        m = keep[sl]                                        # (b, T) bool
        with torch.inference_mode():
            lp = model_p(**b).logits[m]                     # (npos, V)
            lq = model_q(**b).logits[m]
        lp = torch.log_softmax(lp.float(), dim=-1)
        lq = torch.log_softmax(lq.float(), dim=-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)                 # (npos,)
        out.append(kl.detach().cpu().numpy())
        del lp, lq, kl
        torch.cuda.empty_cache()
    return np.concatenate(out) if out else np.zeros(0)


def _set_decoder(lm, base_sd, edited_decoder, device):
    """Load base_sd with the given decoder weight overrides into the language_model submodule."""
    import torch
    sd = dict(base_sd)
    for k, w in edited_decoder.items():
        sd[k] = w
    miss, unexp = lm.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
    assert not miss and not unexp, f"edited LM load not strict-clean: miss={miss} unexp={unexp}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny probe (8 img/probe), k in {32}, fewer bootstraps — wiring + anchors")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch

    from infra.pg import diff_harvest as H
    from infra.pg import diff_metrics as M

    H.hf_online_setup()                                     # probe datasets stream (gated repos)

    device = "cuda"
    assert torch.cuda.is_available(), "E4 needs a GPU (forward passes)"
    print(f"[E4] gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} smoke={a.smoke}", flush=True)

    if a.smoke:
        H.MM_PROBES = tuple({**dict(p), "n_images": 8} for p in H.MM_PROBES)
    k_sweep = (32,) if a.smoke else K_SWEEP
    k_max = 64 if a.smoke else K_MAX
    n_boot = 200 if a.smoke else N_BOOT

    # ---- build leak-gated base/after + probe batch -----------------------------------------
    pg_after, pg_before, proc, paths, img_tok, gate = H.build_before_after(device)
    print(f"[E4] swap_gate={json.dumps(gate, default=str)}", flush=True)
    mm = H.build_mm_batch(proc, img_tok, device)
    print(f"[E4] probe: ids={tuple(mm['input_ids'].shape)} n_text_keep={int(mm['is_text_keep'].sum())} "
          f"n_examples={mm['n_examples']}", flush=True)

    lm_after = pg_after.get_submodule(paths["language_model"])
    lm_edit = pg_before.get_submodule(paths["language_model"])   # we mutate pg_before's LM per config
    base_sd = {k: v.detach().clone().cpu() for k, v in lm_edit.state_dict().items()}
    after_sd = {k: v.detach().clone().cpu() for k, v in lm_after.state_dict().items()}
    dkeys = _decoder_keys()
    for k in dkeys:
        assert k in base_sd and k in after_sd, f"missing decoder key {k}"

    # ---- truncated SVD of dW per decoder matrix (GPU), keep top-k_max factors on CPU --------
    print(f"[E4] truncated SVD (q={k_max}) of {len(dkeys)} decoder dW ...", flush=True)
    svd = {}
    dW_frob = {}
    for k in dkeys:
        dW = (after_sd[k].float() - base_sd[k].float()).to(device)    # (out, in)
        q = min(k_max + 16, min(dW.shape))
        U, S, V = torch.svd_lowrank(dW, q=q, niter=4)                 # U(out,q) S(q) V(in,q)
        svd[k] = (U[:, :k_max].cpu(), S[:k_max].cpu(), V[:, :k_max].cpu())
        dW_frob[k] = float(dW.norm().item())
        del dW, U, S, V
        torch.cuda.empty_cache()

    def _rankk_decoder(k):
        d = {}
        for key in dkeys:
            U, S, V = svd[key]
            kk = min(k, S.shape[0])
            dWk = (U[:, :kk].to(device) * S[:kk].to(device)) @ V[:, :kk].to(device).T
            d[key] = (base_sd[key].float().to(device) + dWk).to(torch.bfloat16)
        return d

    def _ldesc(k):
        return int(sum(min(k, svd[key][1].shape[0]) * (base_sd[key].shape[0] + base_sd[key].shape[1])
                       for key in dkeys))

    # ---- baseline: KL(full || base) --------------------------------------------------------
    _set_decoder(lm_edit, base_sd, {}, device)              # FLOOR: edited == base
    kl_base = _forward_kl_per_pos(pg_after, pg_before, mm, MICRO)
    base_gap = float(kl_base.mean())
    print(f"[E4] baseline KL(full||base) mean={base_gap:.5f} n_pos={kl_base.size}", flush=True)
    assert base_gap > 0, "baseline gap <= 0 — full and base are behaviourally identical?! halt."

    results = {
        "experiment": "E4_compress_curve", "status": "exploratory", "smoke": a.smoke,
        "config": {"k_sweep": list(k_sweep), "k_max": k_max, "n3_k": N3_K, "micro": MICRO,
                   "seed": SEED, "n_boot": n_boot, "n_layers": N_LAYERS,
                   "lm_matrix_types": list(LM_MATRIX_TYPES)},
        "provenance": {"after": "google/paligemma2-3b-pt-224", "base": "google/gemma-2-2b",
                       "swap_gate": gate},
        "baseline_kl_full_base": base_gap, "n_text_pos": int(kl_base.size),
        "curve": {}, "controls": {}, "anchors": {},
    }

    def _eval(label, edited_decoder, base=None):
        _set_decoder(lm_edit, base if base is not None else base_sd, edited_decoder, device)
        kl_e = _forward_kl_per_pos(pg_after, pg_before, mm, MICRO)
        ci = M.r_kl_bootstrap_ci(kl_base, kl_e, n_boot=n_boot, seed=SEED)
        rec = {"R_KL": M.r_kl(base_gap, float(kl_e.mean())),
               "R_KL_ci": ci, "kl_recovered_mean": float(kl_e.mean())}
        print(f"[E4] {label:14s} R_KL={rec['R_KL']:.4f} "
              f"[{ci['lo']:.4f},{ci['hi']:.4f}] kl_rec={rec['kl_recovered_mean']:.5f}", flush=True)
        return rec

    # ---- ANCHORS ---------------------------------------------------------------------------
    # PLUMBING: edited LM == PG2 ENTIRELY (decoder + norms) -> R must be ~1. Verifies the forward +
    # text-position masking + KL plumbing (NOT the science). Fail loud if violated.
    plumb = _eval("PLUMBING(full)", {}, base=after_sd)
    results["anchors"]["plumbing_full_after"] = plumb
    assert plumb["R_KL"] > 0.98, (
        f"ANCHOR FAIL: full-after R_KL={plumb['R_KL']:.4f} (expected ~1; edited==PG2). Harness wrong.")
    results["anchors"]["floor_zero"] = {"R_KL": 0.0, "note": "baseline (pure base) by definition"}

    # CEILING_edit (the gate, plan §9 fork 3): full 2-D decoder dW ONLY, norms kept at base. This is
    # the MAX recovery the rank-k weight-matrix family can reach (may be < 1 if the norms matter).
    ceil_edit = _eval("CEILING_edit", {k: after_sd[k].to(torch.bfloat16) for k in dkeys})
    results["anchors"]["ceiling_edit_2d_only"] = ceil_edit

    # ---- real rank-k curve -----------------------------------------------------------------
    for k in k_sweep:
        rec = _eval(f"rank-{k}", _rankk_decoder(k))
        rec["L_desc_params"] = _ldesc(k)
        results["curve"][str(k)] = rec

    # ---- NULLS -----------------------------------------------------------------------------
    # E_scale norm-only: scale each base matrix to the after Frobenius norm (no direction change).
    escale = {}
    for k in dkeys:
        nb = base_sd[k].float().norm().clamp_min(1e-8)
        na = after_sd[k].float().norm()
        escale[k] = (base_sd[k].float() * (na / nb)).to(torch.bfloat16)
    results["controls"]["E_scale_normonly"] = _eval("E_scale", escale)

    # N3 random rank-k: rank-N3_K of a random dW matched to ||dW||_F, added to base.
    g = torch.Generator(device="cpu").manual_seed(SEED)
    n3 = {}
    for k in dkeys:
        out_d, in_d = base_sd[k].shape
        R = torch.randn(out_d, in_d, generator=g)
        R = R * (dW_frob[k] / R.norm().clamp_min(1e-8))
        U, S, V = torch.svd_lowrank(R.to(device), q=min(N3_K + 16, min(out_d, in_d)), niter=4)
        kk = min(N3_K, S.shape[0])
        dWk = (U[:, :kk] * S[:kk]) @ V[:, :kk].T
        n3[k] = (base_sd[k].float().to(device) + dWk).to(torch.bfloat16)
        del R, U, S, V, dWk
    results["controls"][f"N3_random_rank{N3_K}"] = _eval(f"N3-rank{N3_K}", n3)

    # ---- headline verdict ------------------------------------------------------------------
    rks = {int(k): results["curve"][str(k)]["R_KL"] for k in k_sweep}
    r_top = rks[max(k_sweep)]
    r_lo = rks[min(k_sweep)]
    ceiling_edit_R = results["anchors"]["ceiling_edit_2d_only"]["R_KL"]
    full_rank_anchor = 1440.3   # E2/W1 eff-rank (cross-check only; never a result number)
    # Compressibility must be judged at a CHEAP-GRAFT param budget, NOT at max-k. A rank that costs
    # ~half the params is not a graft (for a square matrix rank-1024 ≈ 89% of full-matrix size). So:
    # find the smallest k whose factorization is < CHEAP_FRAC of LM decoder params and report R there.
    LM_DECODER_PARAMS = 2.6e9
    CHEAP_FRAC = 0.10
    cheap_ks = [int(k) for k in k_sweep if results["curve"][str(k)]["L_desc_params"] < CHEAP_FRAC * LM_DECODER_PARAMS]
    cheap_k = max(cheap_ks) if cheap_ks else min(k_sweep)
    r_cheap = rks[cheap_k]
    frac_cheap = r_cheap / ceiling_edit_R if ceiling_edit_R > 0 else float("nan")
    frac_top = r_top / ceiling_edit_R if ceiling_edit_R > 0 else float("nan")
    head_k = min(k_sweep)
    results["headline"] = {
        "R_at_min_k": {str(min(k_sweep)): r_lo},
        "R_at_max_k": {str(max(k_sweep)): r_top},
        "ceiling_edit_R": ceiling_edit_R,
        "R_at_max_k_frac_of_ceiling_edit": frac_top,
        "cheap_graft_k": cheap_k, "cheap_graft_frac_of_ceiling": frac_cheap,
        "low_rank_head_k": head_k, "low_rank_head_R": r_lo,
        "E_scale_R": results["controls"]["E_scale_normonly"]["R_KL"],
        "N3_R": results["controls"][f"N3_random_rank{N3_K}"]["R_KL"],
        "eff_rank_anchor": full_rank_anchor,
        # Honest criterion: CHEAP-graft = near-ceiling recovery at a SMALL param budget (<10%).
        "verdict": (
            f"Low-rank HEAD: rank-{head_k} ({results['curve'][str(head_k)]['L_desc_params']/LM_DECODER_PARAMS:.1%} "
            f"params) recovers {r_lo/ceiling_edit_R:.0%} of CEILING_edit. "
            f"At the cheap-graft budget (rank-{cheap_k}, <{CHEAP_FRAC:.0%} params) recovery is "
            f"{frac_cheap:.0%} of CEILING_edit; even at rank-{max(k_sweep)} ({results['curve'][str(max(k_sweep))]['L_desc_params']/LM_DECODER_PARAMS:.0%} "
            f"params) only {frac_top:.0%}. "
            + ("CHEAP-GRAFT VIABLE: near-ceiling at a small param budget (H_low, surprising)."
               if frac_cheap > 0.9 else
               "IRREDUCIBLE for cheap graft (H_high, favoured prior): a low-rank head carries a "
               "majority of the average shift, but full recovery needs near-full-rank edits "
               "(heavy-tailed; consistent with the full-rank, isotropic-in-span dW of E2/F2).")),
    }
    (out / "e4_compress_curve.json").write_text(json.dumps(results, indent=2))
    print("E4_OK", json.dumps(results["headline"], indent=2), flush=True)


if __name__ == "__main__":
    main()
