# GPU policy: B200 first (newest = most price-efficient), H200 fallback.
"""Modal app — Q2: LOCALISE the LM rewrite at HEAD granularity (autonomous queue
research/2026-05-26_autonomous_queue.md).

W5 localised the image→answer rewrite at LAYER level (activation patching): image
information enters image-token positions in the lower/mid LM (≤~L12–16) and is read
into answer tokens by the upper LM (~L20–25). Q2's genuinely-new increment: WHICH
ATTENTION HEADS carry image→answer, and is that head set SHARED or task-specific
across RefCOCO vs VQAv2?

THE METHOD. Head-level image→answer activation patching on PaliGemma2-mix (W5's
operating point). On clean/corrupt pairs (corruption removes the image→answer signal),
for each (layer, head) we patch the CLEAN head output into the CORRUPT forward — at
the chosen positions — and measure recovery of the clean answer (answer-token logprob
recovery, normalized 0=corrupt, 1=clean). Heads with high recovery carry image→answer.

Reuses VERBATIM:
  * the W5 PG2 loader (modal_pg_w5._load_pg) + the W5 clean/corrupt pairing
    (infra.pg.lm_patching.make_pairs — img_resample / expr_swap / q_swap) + the W5
    answer-logprob metric shape (_ans_logprob) + the W5 PATCH_N_PAIRS frame;
  * the battery task prompts/targets (battery_tasks._refcoco_prompt/_target,
    transfer_a1._vqa_majority_answer, VQA_PREFIX).
NEW: infra.pg.head_patching (AttnHeadCache + HeadPatchHook + resolve_head_geometry) —
patch a single head's o_proj-input block instead of a whole layer's residual.

Best practice (Zhang & Nanda): VARY corruption (img_resample primary + expr/q-swap),
metric/target token (RefCOCO first vs all loc tokens; VQA first answer token), and
report the sensitivity. Floor = resample-patch (copy the CLEAN head output) — NEVER
zero. Internal-validity control: patch from an UNCORRUPTED clean→clone pair → recovery
must be ~0 (the patch mechanism itself adds nothing spurious).

Discipline (CLAUDE.md / queue guardrails):
  * NEVER run model compute locally — Modal B200/H200; DURABLE launch (a blocking
    `modal run` held open by the agent's own run_in_background bash, OR --detach) so a
    session ending does not kill the run (a prior agent's run died that way).
  * NEVER zero. NEVER try/except to hide errors. A diffuse/null head map is a REAL
    result — report it, do not spin.
  * Commit nothing to git. New file only. Output → /vol/results/q2_head_localize/.

Run (durable):
    modal run -m infra.modal_pg_q2::smoke                      # geometry + tiny patch
    modal run --detach -m infra.modal_pg_q2::patch_heads       # full head sweep
    modal run -m infra.modal_pg_q2::verdict                    # local-only read (no GPU)
"""
from __future__ import annotations

import json
import os

import modal

from infra.modal_pg import HF_ENV, VOLUMES, _set_jit_cache, hf_secret, research_image
# Reuse the W5 loader verbatim (same operating point, same SAE-free path).
from infra.modal_pg_w5 import _load_pg, _load_refcoco_rows, _load_vqa_rows

APP_NAME = "pg-q2-head-localize"
app = modal.App(APP_NAME, secrets=[hf_secret])

# --- frozen Q2 configuration (recorded in every result manifest) ---
SEED = 1337
# Head patching is O(layers × heads) forwards per pair — far heavier than the W5
# layer sweep. Budget-aware (queue cap ≤~40 GPU-h; aim for a few GPU-h here):
#   * N_PAIRS pairs per (task, corruption);
#   * positions = image (the image→answer site of interest) + all (sanity);
#   * full 26-layer × all-head grid (that IS the head map — not subsampled).
N_PAIRS = 48                          # paired clean/corrupt items per (task, corruption)
PATCH_POSITIONS = ("image", "all")    # 'image' = the causal site; 'all' = whole prompt
OUT_DIR = "/vol/results/q2_head_localize"


# ===========================================================================
# SMOKE — verify the Gemma2 head geometry + that a single head-patch runs and the
# internal-validity control (clean→clone) gives ~0 recovery. Cheap (one GPU, minutes).
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=3600)
def run_smoke(steer_repo_sym: str = "PG_mix") -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.battery_tasks import _refcoco_prompt, _refcoco_target
    from infra.pg.lm_patching import make_pairs
    from infra.pg.head_patching import (
        AttnHeadCache, HeadPatchHook, resolve_head_geometry, recovery,
    )

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    n_layers = len(lm_layers)
    geom = resolve_head_geometry(lm_layers[0])
    # geometry must be identical across layers (homogeneous decoder) — assert a few.
    for L in (0, n_layers // 2, n_layers - 1):
        g = resolve_head_geometry(lm_layers[L])
        assert g == geom, f"layer {L} head geometry {g} != layer0 {geom}"
    print(f"[Q2/smoke] {repo} layers={n_layers} geom={geom} iti={iti}")

    # one RefCOCO pair (img_resample → length-aligned by construction).
    rows = _load_refcoco_rows(8)
    pairs = make_pairs(rows, "refcoco", _refcoco_prompt, _refcoco_target,
                       "img_resample", seed=SEED)
    pr = pairs[0]

    def _enc(prompt, image, answer):
        e = proc(text=prompt, images=image.convert("RGB"), suffix=answer,
                 return_tensors="pt", padding="longest")
        e = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in e.items()}
        e["pixel_values"] = e["pixel_values"].to(torch.bfloat16)
        return e

    def _ans_logprob(logits_row, lab, ans_pos):
        lp = torch.log_softmax(logits_row, dim=-1)
        return float(np.mean([lp[p - 1, lab[p]].item() for p in ans_pos.tolist()]))

    clean_enc = _enc(pr.clean_prompt, pr.clean_image, pr.clean_answer)
    corr_enc = _enc(pr.corrupt_prompt, pr.corrupt_image, pr.clean_answer)
    assert clean_enc["input_ids"].shape == corr_enc["input_ids"].shape, "smoke pair not aligned"

    # CLEAN forward: cache per-head o_proj inputs at every layer.
    with AttnHeadCache(lm_layers) as cache, torch.inference_mode():
        clean_logits = model(input_ids=clean_enc["input_ids"],
                             attention_mask=clean_enc["attention_mask"],
                             pixel_values=clean_enc["pixel_values"]).logits.float()[0]
    head_cache = {L: t.clone() for L, t in cache.cache.items()}
    # cache shape sanity: (1, T, num_heads*head_dim).
    c0 = head_cache[0]
    assert c0.shape[-1] == geom["o_proj_in"], (c0.shape, geom)

    clean_lab = clean_enc["labels"][0]
    clean_ans = (clean_lab != -100).nonzero(as_tuple=True)[0]
    corr_lab = corr_enc["labels"][0]
    corr_ans = (corr_lab != -100).nonzero(as_tuple=True)[0]
    cl = _ans_logprob(clean_logits, clean_lab, clean_ans[:1])

    with torch.inference_mode():
        corr_logits = model(input_ids=corr_enc["input_ids"],
                            attention_mask=corr_enc["attention_mask"],
                            pixel_values=corr_enc["pixel_values"]).logits.float()[0]
    co = _ans_logprob(corr_logits, corr_lab, corr_ans[:1])

    # image-position patch mask (prompt region only, never the answer suffix).
    is_img = (corr_enc["input_ids"] == iti)
    is_prompt = corr_enc["attention_mask"].bool() & (corr_lab[None, :] == -100)
    pm_image = is_img & is_prompt

    # Patch a mid-upper-layer head at image positions (where W5 says answers read).
    L_test, H_test = min(20, n_layers - 1), 0
    hook = HeadPatchHook(lm_layers[L_test], H_test, geom["head_dim"],
                         head_cache[L_test], pm_image)
    with hook, torch.inference_mode():
        lo = model(input_ids=corr_enc["input_ids"],
                   attention_mask=corr_enc["attention_mask"],
                   pixel_values=corr_enc["pixel_values"]).logits.float()[0]
    patched_lp = _ans_logprob(lo, corr_lab, corr_ans[:1])
    rec_one = recovery(patched_lp, cl, co)

    # INTERNAL-VALIDITY CONTROL: patch CLEAN head output into the CLEAN run (clean→clone)
    # — recovery must be ~0 (nothing to recover; the patch mechanism adds no signal).
    with AttnHeadCache(lm_layers) as cache2, torch.inference_mode():
        _ = model(input_ids=clean_enc["input_ids"],
                  attention_mask=clean_enc["attention_mask"],
                  pixel_values=clean_enc["pixel_values"]).logits
    clean_cache2 = {L: t.clone() for L, t in cache2.cache.items()}
    is_img_cl = (clean_enc["input_ids"] == iti)
    is_prompt_cl = clean_enc["attention_mask"].bool() & (clean_lab[None, :] == -100)
    pm_image_cl = is_img_cl & is_prompt_cl
    hook_ctl = HeadPatchHook(lm_layers[L_test], H_test, geom["head_dim"],
                             clean_cache2[L_test], pm_image_cl)
    with hook_ctl, torch.inference_mode():
        lo_ctl = model(input_ids=clean_enc["input_ids"],
                       attention_mask=clean_enc["attention_mask"],
                       pixel_values=clean_enc["pixel_values"]).logits.float()[0]
    ctl_lp = _ans_logprob(lo_ctl, clean_lab, clean_ans[:1])
    # clean→clone recovery uses the clean baseline (clean vs clean) → use clean as both
    # endpoints is degenerate; instead report the absolute logprob delta (must be ~0).
    ctl_abs_delta = abs(ctl_lp - cl)

    return {
        "ok": True, "gpu": gpu, "torch": torch.__version__, "repo": repo,
        "n_layers": n_layers, "head_geometry": geom, "image_token_index": iti,
        "cache_shape": list(c0.shape),
        "n_image_positions": int(pm_image.sum().item()),
        "clean_logprob": cl, "corrupt_logprob": co,
        "single_head_patch": {"layer": L_test, "head": H_test, "recovery": rec_one},
        "internal_validity_clean_clone_abs_logprob_delta": ctl_abs_delta,
        "submodule_paths": paths,
    }


# ===========================================================================
# THE HEAD SWEEP — for each (task, corruption), patch each (layer, head)'s clean
# output into the corrupt run at each position; measure answer-token logprob recovery.
# ===========================================================================

@app.function(image=research_image, volumes=VOLUMES, gpu=["B200", "H200"], timeout=12 * 3600)
def run_patch_heads(steer_repo_sym: str = "PG_mix", n_pairs: int = N_PAIRS) -> dict:
    os.chdir("/repo")
    _set_jit_cache()
    import time
    import numpy as np
    import torch

    from infra.pg.entities import ENTITIES
    from infra.pg.battery_tasks import _refcoco_prompt, _refcoco_target
    from infra.pg.transfer_a1 import VQA_PREFIX, _vqa_majority_answer
    from infra.pg.lm_patching import make_pairs
    from infra.pg.head_patching import (
        AttnHeadCache, HeadPatchHook, resolve_head_geometry, recovery,
    )

    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)

    repo = ENTITIES["PG_mix" if steer_repo_sym == "PG_mix" else "PG"].repo_id
    model, proc, lm_layers, iti, paths = _load_pg(repo, device)
    n_layers = len(lm_layers)
    geom = resolve_head_geometry(lm_layers[0])
    n_heads, head_dim = geom["num_heads"], geom["head_dim"]
    print(f"[Q2/patch] {repo} layers={n_layers} heads={n_heads} head_dim={head_dim} "
          f"iti={iti} n_pairs={n_pairs} positions={PATCH_POSITIONS}")

    rc_rows = _load_refcoco_rows(n_pairs)
    vqa_rows = _load_vqa_rows(n_pairs)

    def _vqa_prompt(r): return f"{VQA_PREFIX}{r['question']}"
    task_specs = {
        "refcoco": (rc_rows, _refcoco_prompt, _refcoco_target, ("img_resample", "expr_swap")),
        "vqa": (vqa_rows, _vqa_prompt, _vqa_majority_answer, ("img_resample", "q_swap")),
    }

    def _pos_mask_for(enc_ids, attn, labels, kind):
        """Patchable positions — NEVER the answer suffix (labels != -100 leaks the
        answer). Patch only the PROMPT region: image = image-token positions; text =
        prompt text (excl. answer + pad); all = image + prompt text. VERBATIM the W5
        position-mask discipline (modal_pg_w5.run_patch)."""
        is_img = (enc_ids == iti)
        is_prompt = attn.bool() & (labels == -100)
        if kind == "all":
            return is_prompt
        if kind == "image":
            return is_img & is_prompt
        return is_prompt & (~is_img)

    def _ans_logprob(logits_row, lab, ans_pos):
        lp = torch.log_softmax(logits_row, dim=-1)
        return float(np.mean([lp[p - 1, lab[p]].item() for p in ans_pos.tolist()]))

    def _enc(prompt, image, answer):
        e = proc(text=prompt, images=image.convert("RGB"), suffix=answer,
                 return_tensors="pt", padding="longest")
        e = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in e.items()}
        e["pixel_values"] = e["pixel_values"].to(torch.bfloat16)
        return e

    out_tasks = {}
    for tname, (rows, prompt_fn, answer_fn, corruptions) in task_specs.items():
        out_tasks[tname] = {}
        # target-token sensitivity: RefCOCO scores first vs all <loc> tokens; VQA first.
        targets = ("first", "all") if tname == "refcoco" else ("first",)
        for corruption in corruptions:
            t_corr0 = time.time()
            pairs = make_pairs(rows, tname, prompt_fn, answer_fn, corruption, seed=SEED)
            # rec[target][pos] = (n_layers, n_heads, n_pairs) head recovery.
            rec = {tg: {pos: np.full((n_layers, n_heads, len(pairs)), np.nan)
                        for pos in PATCH_POSITIONS} for tg in targets}
            # INTERNAL-VALIDITY CONTROL (the spec's "uncorrupted-image control → ~0").
            # Two nulls, on a subset of pairs at 'image' position, on a couple of
            # representative layers (cheap; both must be ~0 if the head map is real):
            #   (a) corrupt→corrupt: patch the head's OWN corrupt output back in (the
            #       patch literally adds nothing) → mechanism null, must be exactly ~0.
            #   (b) random-donor: patch an UNRELATED clean image's head output (from a
            #       DIFFERENT pair) into the corrupt run. That donor head carries no
            #       signal about THIS clean answer → recovery must be ~0. This rules out
            #       "any image-position head patch recovers the answer" (generic
            #       artifact) vs "the head carries THIS pair's image→answer content".
            ctl_self = {tg: np.full((n_layers, n_heads, len(pairs)), np.nan) for tg in targets}
            ctl_rand = {tg: np.full((n_layers, n_heads, len(pairs)), np.nan) for tg in targets}
            n_ctl_pairs = min(8, len(pairs))   # control needs only a handful of pairs
            CTL_LAYERS = sorted({min(12, n_layers - 1), min(20, n_layers - 1)})
            clean_lp = {tg: [] for tg in targets}
            corrupt_lp = {tg: [] for tg in targets}
            n_aligned = 0
            prev_clean_cache = None            # a previous pair's clean cache (random donor)
            prev_clean_shape = None

            for pi, pr in enumerate(pairs):
                clean_enc = _enc(pr.clean_prompt, pr.clean_image, pr.clean_answer)
                with AttnHeadCache(lm_layers) as cache, torch.inference_mode():
                    clean_logits = model(input_ids=clean_enc["input_ids"],
                                         attention_mask=clean_enc["attention_mask"],
                                         pixel_values=clean_enc["pixel_values"]).logits.float()[0]
                head_cache = {L: t.clone() for L, t in cache.cache.items()}
                clean_lab = clean_enc["labels"][0]
                clean_ans = (clean_lab != -100).nonzero(as_tuple=True)[0]

                corr_enc = _enc(pr.corrupt_prompt, pr.corrupt_image, pr.clean_answer)
                with torch.inference_mode():
                    corr_logits = model(input_ids=corr_enc["input_ids"],
                                        attention_mask=corr_enc["attention_mask"],
                                        pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                corr_lab = corr_enc["labels"][0]
                corr_ans = (corr_lab != -100).nonzero(as_tuple=True)[0]

                cl_per = {tg: _ans_logprob(clean_logits, clean_lab,
                                           clean_ans[:1] if tg == "first" else clean_ans) for tg in targets}
                co_per = {tg: _ans_logprob(corr_logits, corr_lab,
                                           corr_ans[:1] if tg == "first" else corr_ans) for tg in targets}
                for tg in targets:
                    clean_lp[tg].append(cl_per[tg]); corrupt_lp[tg].append(co_per[tg])

                # length-aligned patch required (img_resample always is; expr/q swap may
                # not be → skip that pair's patch, but its clean/corrupt logprob still
                # counts toward the denominator stats).
                if corr_enc["input_ids"].shape != clean_enc["input_ids"].shape:
                    continue
                n_aligned += 1

                # the head×layer×position sweep for THIS pair.
                for pos in PATCH_POSITIONS:
                    pm = _pos_mask_for(corr_enc["input_ids"], corr_enc["attention_mask"],
                                       corr_lab[None, :], pos)
                    if pos == "image" and int(pm.sum().item()) == 0:
                        continue  # no image positions (shouldn't happen) → leave NaN
                    for L in range(n_layers):
                        clean_L = head_cache[L]
                        for h in range(n_heads):
                            hook = HeadPatchHook(lm_layers[L], h, head_dim, clean_L, pm)
                            with hook, torch.inference_mode():
                                lo = model(input_ids=corr_enc["input_ids"],
                                           attention_mask=corr_enc["attention_mask"],
                                           pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                            for tg in targets:
                                ap = corr_ans[:1] if tg == "first" else corr_ans
                                rec[tg][pos][L, h, pi] = recovery(
                                    _ans_logprob(lo, corr_lab, ap), cl_per[tg], co_per[tg])

                # INTERNAL-VALIDITY CONTROLS (subset of pairs, image position, a couple
                # of representative layers — cheap). Both nulls must be ~0.
                if pi < n_ctl_pairs:
                    pm_img = _pos_mask_for(corr_enc["input_ids"], corr_enc["attention_mask"],
                                           corr_lab[None, :], "image")
                    if int(pm_img.sum().item()) > 0:
                        # (a) corrupt→corrupt: the head's OWN corrupt output (cached during
                        #     the corrupt forward above) patched back in → adds nothing.
                        with AttnHeadCache(lm_layers) as ccache, torch.inference_mode():
                            _ = model(input_ids=corr_enc["input_ids"],
                                      attention_mask=corr_enc["attention_mask"],
                                      pixel_values=corr_enc["pixel_values"]).logits
                        corr_cache = {L: t.clone() for L, t in ccache.cache.items()}
                        # (b) random-donor: an UNRELATED clean image's head output (the
                        #     PREVIOUS pair's clean cache), length-aligned by chance. Skip
                        #     if shapes differ (variable prompt length) — reported via n.
                        rand_ok = (prev_clean_cache is not None
                                   and prev_clean_shape == tuple(corr_enc["input_ids"].shape))
                        for L in CTL_LAYERS:
                            for h in range(n_heads):
                                hk = HeadPatchHook(lm_layers[L], h, head_dim, corr_cache[L], pm_img)
                                with hk, torch.inference_mode():
                                    lc = model(input_ids=corr_enc["input_ids"],
                                               attention_mask=corr_enc["attention_mask"],
                                               pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                                for tg in targets:
                                    ap = corr_ans[:1] if tg == "first" else corr_ans
                                    ctl_self[tg][L, h, pi] = recovery(
                                        _ans_logprob(lc, corr_lab, ap), cl_per[tg], co_per[tg])
                                if rand_ok:
                                    hk2 = HeadPatchHook(lm_layers[L], h, head_dim,
                                                        prev_clean_cache[L], pm_img)
                                    with hk2, torch.inference_mode():
                                        lr = model(input_ids=corr_enc["input_ids"],
                                                   attention_mask=corr_enc["attention_mask"],
                                                   pixel_values=corr_enc["pixel_values"]).logits.float()[0]
                                    for tg in targets:
                                        ap = corr_ans[:1] if tg == "first" else corr_ans
                                        ctl_rand[tg][L, h, pi] = recovery(
                                            _ans_logprob(lr, corr_lab, ap), cl_per[tg], co_per[tg])

                # stash this pair's clean cache as the next pair's random donor.
                prev_clean_cache = head_cache
                prev_clean_shape = tuple(clean_enc["input_ids"].shape)

                if (pi + 1) % 8 == 0:
                    print(f"[Q2/patch] {tname}|{corruption} pair {pi+1}/{len(pairs)} "
                          f"aligned={n_aligned} ({time.time()-t_corr0:.0f}s)")

            # aggregate per target × position → the head map (mean recovery per head).
            for tg in targets:
                agg = {}
                for pos in PATCH_POSITIONS:
                    head_means = np.nanmean(rec[tg][pos], axis=2)              # (L, H)
                    flat = head_means.flatten()
                    finite = np.isfinite(flat)
                    # rank heads by mean recovery; report the top set + full grid.
                    order = np.argsort(-np.where(finite, flat, -np.inf))
                    top = []
                    for o in order[:15]:
                        if not finite[o]:
                            break
                        L, h = int(o // n_heads), int(o % n_heads)
                        top.append({"layer": L, "head": h, "recovery": float(head_means[L, h])})
                    agg[pos] = {
                        "head_recovery_mean": head_means.tolist(),   # (L, H) full grid
                        "top_heads": top,
                        "max_head_recovery": float(np.nanmax(head_means)) if finite.any() else None,
                        "mean_head_recovery": float(np.nanmean(head_means)) if finite.any() else None,
                        "frac_heads_recovery_gt_0p2": float(np.mean(head_means > 0.2)) if finite.any() else None,
                        "frac_heads_recovery_gt_0p5": float(np.mean(head_means > 0.5)) if finite.any() else None,
                    }
                def _ctl_stats(arr):
                    m = np.nanmean(arr, axis=2)            # (L, H) over ctl pairs
                    if not np.isfinite(m).any():
                        return {"max_abs_recovery": None, "mean_abs_recovery": None, "n_valid_pairs": 0}
                    n_valid = int((~np.isnan(arr)).any(axis=(0, 1)).sum())
                    return {"max_abs_recovery": float(np.nanmax(np.abs(m))),
                            "mean_abs_recovery": float(np.nanmean(np.abs(m))),
                            "n_valid_pairs": n_valid}
                key = f"{tname}|{corruption}|target={tg}"
                ctl_self_s = _ctl_stats(ctl_self[tg])
                ctl_rand_s = _ctl_stats(ctl_rand[tg])
                out_tasks[tname][key] = {
                    "n_pairs": len(pairs),
                    "n_aligned_pairs": n_aligned,
                    "clean_logprob_mean": float(np.mean(clean_lp[tg])),
                    "corrupt_logprob_mean": float(np.mean(corrupt_lp[tg])),
                    "metric": "answer-token logprob recovery (resample-patch, clean→corrupt, per HEAD)",
                    "by_position": agg,
                    "internal_validity": {
                        "ctl_layers": CTL_LAYERS,
                        "corrupt_to_corrupt": {**ctl_self_s,
                                               "note": "patch adds nothing → must be ~0 (mechanism null)"},
                        "random_donor": {**ctl_rand_s,
                                         "note": "unrelated clean image's head → must be ~0 (content null)"},
                    },
                }
                top_img = agg.get("image", {}).get("top_heads", [])[:5]
                print(f"[Q2/patch] {key}: clean_lp={np.mean(clean_lp[tg]):.3f} "
                      f"corrupt_lp={np.mean(corrupt_lp[tg]):.3f} aligned={n_aligned} "
                      f"| image top5={[(t['layer'],t['head'],round(t['recovery'],2)) for t in top_img]} "
                      f"| ctl_self|rec|={ctl_self_s['max_abs_recovery']} "
                      f"ctl_rand|rec|={ctl_rand_s['max_abs_recovery']}")

    return {
        "gpu": gpu, "torch": torch.__version__, "patch_repo": repo,
        "config": {"n_lm_layers": n_layers, "num_heads": n_heads, "head_dim": head_dim,
                   "n_pairs": n_pairs, "seed": SEED, "image_token_index": iti,
                   "positions": list(PATCH_POSITIONS)},
        "head_geometry": geom,
        "tasks": out_tasks,
        "submodule_paths": paths,
    }


# ===========================================================================
# SHARED vs TASK-SPECIFIC analysis — compare the RefCOCO and VQAv2 head maps.
# Pure (no GPU): reads the patch result, computes overlap of the top head sets +
# the rank correlation of the full head-recovery grids. Run locally after the sweep.
# ===========================================================================

def _shared_analysis(tasks: dict, n_layers: int, n_heads: int) -> dict:
    """Compare RefCOCO vs VQAv2 head maps at the 'image' position, img_resample
    corruption, target=first (the common axis both tasks share). Reports: Jaccard
    overlap of the top-k heads, Spearman ρ of the full (L*H) recovery grids, and the
    heads unique to each task. A SHARED circuit → high overlap + high ρ; task-specific
    → low overlap. Uses numpy only."""
    import numpy as np

    def _grid(task, corruption="img_resample", tg="first", pos="image"):
        key = f"{task}|{corruption}|target={tg}"
        d = tasks.get(task, {}).get(key)
        if d is None:
            return None
        return np.asarray(d["by_position"][pos]["head_recovery_mean"], float)

    rc = _grid("refcoco")
    vq = _grid("vqa")
    if rc is None or vq is None:
        return {"error": "missing refcoco or vqa image/img_resample/first grid"}

    def _topk_set(grid, k):
        flat = grid.flatten()
        finite = np.isfinite(flat)
        order = np.argsort(-np.where(finite, flat, -np.inf))
        return {int(o) for o in order[:k] if finite[o]}

    overlaps = {}
    for k in (5, 10, 20):
        sr, sv = _topk_set(rc, k), _topk_set(vq, k)
        inter = sr & sv
        union = sr | sv
        overlaps[f"top{k}"] = {
            "jaccard": (len(inter) / len(union)) if union else None,
            "n_shared": len(inter),
            "shared_heads": sorted([(int(o // n_heads), int(o % n_heads)) for o in inter]),
            "refcoco_only": sorted([(int(o // n_heads), int(o % n_heads)) for o in (sr - sv)]),
            "vqa_only": sorted([(int(o // n_heads), int(o % n_heads)) for o in (sv - sr)]),
        }

    # Spearman ρ of the full grids over heads finite in BOTH.
    rf, vf = rc.flatten(), vq.flatten()
    both = np.isfinite(rf) & np.isfinite(vf)
    def _spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        rx -= rx.mean(); ry -= ry.mean()
        den = np.sqrt((rx**2).sum() * (ry**2).sum())
        return float((rx * ry).sum() / den) if den > 0 else float("nan")
    rho = _spearman(rf[both], vf[both]) if both.sum() > 2 else float("nan")

    return {
        "axis": "position=image, corruption=img_resample, target=first",
        "topk_overlap": overlaps,
        "full_grid_spearman_rho": rho,
        "n_heads_compared": int(both.sum()),
    }


@app.function(image=research_image, volumes=VOLUMES, timeout=600, cpu=2.0)
def _persist(result: dict, fname: str) -> str:
    os.chdir("/repo")
    from pathlib import Path
    p = Path(f"{OUT_DIR}/{fname}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
    VOLUMES["/vol/results"].commit()
    return str(p)


# ===========================================================================
# Local entrypoints.
# ===========================================================================

@app.local_entrypoint()
def smoke(repo_sym: str = "PG_mix"):
    """Verify Gemma2 head geometry + a single head-patch + internal-validity control."""
    res = run_smoke.remote(steer_repo_sym=repo_sym)
    print(json.dumps(res, indent=2, default=str))


@app.local_entrypoint()
def patch_heads(repo_sym: str = "PG_mix", n_pairs: int = N_PAIRS):
    """The full head sweep: per (task, corruption, target, position) head recovery."""
    res = run_patch_heads.remote(steer_repo_sym=repo_sym, n_pairs=n_pairs)
    cfg = res["config"]
    res["shared_vs_taskspecific"] = _shared_analysis(
        res["tasks"], cfg["n_lm_layers"], cfg["num_heads"])
    path = _persist.remote(res, f"patch_heads_{repo_sym}.json")
    summary = {
        t: {k: {"image_top5": v["by_position"].get("image", {}).get("top_heads", [])[:5],
                "image_max_rec": v["by_position"].get("image", {}).get("max_head_recovery"),
                "image_frac_gt0p2": v["by_position"].get("image", {}).get("frac_heads_recovery_gt_0p2"),
                "ctl_self_max_abs": v["internal_validity"]["corrupt_to_corrupt"]["max_abs_recovery"],
                "ctl_rand_max_abs": v["internal_validity"]["random_donor"]["max_abs_recovery"]}
            for k, v in d.items()}
        for t, d in res["tasks"].items()}
    print(json.dumps({"summary": summary,
                      "shared_vs_taskspecific": res["shared_vs_taskspecific"],
                      "saved": path}, indent=2, default=str))


@app.local_entrypoint()
def verdict(repo_sym: str = "PG_mix"):
    """Local-only read: reload the saved head sweep + recompute the shared analysis."""
    import modal as _m
    vol = _m.Volume.from_name("pg-results")
    data = json.loads(vol.read_file(f"q2_head_localize/patch_heads_{repo_sym}.json").read())
    cfg = data["config"]
    sa = _shared_analysis(data["tasks"], cfg["n_lm_layers"], cfg["num_heads"])
    print(json.dumps(sa, indent=2, default=str))
