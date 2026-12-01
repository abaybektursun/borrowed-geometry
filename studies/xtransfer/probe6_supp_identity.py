"""Probe 6 supplement: the untouched target under probe 6's proxy decoder at alpha = 0 against lib_xtransfer's decoder.

probe6's identity check compares whole generated texts, and on the bf16 4B models few of them match. This file
measures where the two decoders part, for each of the three targets of probe 6:

  1. Teacher-forced along lib_xtransfer's own greedy tokens (model.generate, bf16 logits): at every step the argmax of
     probe 6's fp32 logits (tower final state times the fp32 unembedding) against the token generate chose. At each
     disagreement: the fp32 logit gap between the two tokens, and the gap in the model's own bf16 logits.
  2. All four held-out suites decoded both ways and scored: arms `lib_decoder` and `proxy_decoder_alpha0`.

Writes probe6_identity_summary.json and probe6_identity_samples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as X  # noqa: E402
import probe1_plato_compile_soul as P1  # noqa: E402
import probe6_unembed_bridge_4b as P  # noqa: E402

TARGETS = ((P.GEMMA_PT, False), (P.QWEN_BASE, False), (P.QWEN_IT, True))


@torch.no_grad()
def teacher_forced(w, prompts, max_new: int, bs: int) -> dict:
    """Greedy tokens from model.generate (as X.batch_generate_greedy calls it), then one uncached pass per row over
    prompt + those tokens: probe 6's fp32 argmax against each generated token."""
    tok, u, stops = w.tokenizer, P.unembed_of(w), P.stop_ids(w.tokenizer)
    n = agree = 0
    gap32, gap16, first, clean = [], [], [], []
    for i in range(0, len(prompts), bs):
        enc = tok(list(prompts[i:i + bs]), return_tensors="pt", padding=True, truncation=True, max_length=1024).to(w.device)
        gen = w.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id,
                               eos_token_id=stops, use_cache=True)
        for r, row in enumerate(gen):
            prompt = enc["input_ids"][r][enc["attention_mask"][r].bool()].tolist()
            new = []
            for t in row[enc["input_ids"].shape[1]:].tolist():
                new.append(t)
                if t in stops:
                    break
            ids, mask = P.right_pad([prompt + new[:-1]], P.pad_id(tok), w.device)
            pos = slice(len(prompt) - 1, len(prompt) - 1 + len(new))
            z32 = u.logits(P.tower_states(w, ids, mask)[0, pos])
            z16 = w.model(input_ids=ids, use_cache=False).logits[0, pos].float()
            mine, lib = z32.argmax(-1), torch.as_tensor(new, device=z32.device)
            bad = (mine != lib).nonzero()[:, 0]
            n, agree = n + len(new), agree + len(new) - len(bad)
            first.append(int(bad[0]) if len(bad) else len(new))
            clean.append(len(bad) == 0)
            gap32 += (z32[bad, mine[bad]] - z32[bad, lib[bad]]).tolist()
            gap16 += (z16[bad, mine[bad]] - z16[bad, lib[bad]]).tolist()
    return {"n_steps": n, "argmax_agreement": agree / n, "n_disagreements": n - agree,
            "fp32_gap_at_disagreement_max": max(gap32, default=0.0), "fp32_gap_at_disagreement_mean": float(np.mean(gap32)) if gap32 else 0.0,
            "bf16_gap_at_disagreement_max_abs": max((abs(g) for g in gap16), default=0.0),
            "bf16_exact_tie_fraction": float(np.mean([g == 0.0 for g in gap16])) if gap16 else None,
            "mean_first_disagreement_step": float(np.mean(first)), "rows_without_disagreement": float(np.mean(clean))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dryrun-synthetic", action="store_true")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X.set_deterministic_seed(42)
    if a.dryrun_synthetic:
        cfg, models = P.dry_cfg(), P.make_synthetic_models("lib")
        gsm_eval = X.OFFLINE_MATH_PROBLEMS[16:]
    else:
        cfg, models = P.Cfg(), {}
        gsm_eval = X.load_gsm8k_split(n_compile=40, n_eval=40)[1]
        assert len(gsm_eval) == 40, "GSM8K did not load from the hub"
    suites = P1.build_suites(gsm_eval, cfg.n_eval)
    out, records, t0 = {"probe": "probe6_supp_identity", "status": "running", "synthetic": a.dryrun_synthetic, "targets": {}}, {}, time.time()

    def save() -> None:
        out["elapsed_seconds"] = time.time() - t0
        (out_dir / "probe6_identity_summary.json").write_text(json.dumps(out, indent=1))

    with open(out_dir / "probe6_identity_samples.jsonl", "w") as fh:
        for mid, native in TARGETS:
            if not a.dryrun_synthetic:
                P.load_models([mid], models)
            w = models[mid]
            ctx = P.Ctx(w, w, w, P.unembed_of(w), None, None, None, native, 1.0)
            res = out["targets"][mid] = {"native_chat": native, "teacher_forced": {}, "arms": {}}
            rows = {"lib_decoder": {}, "proxy_decoder_alpha0": {}}
            for suite, items in suites.items():
                prompts = [P1.chat_prompt(w, it["user"], native) for it in items]
                res["teacher_forced"][suite] = teacher_forced(w, prompts, cfg.max_new[suite], cfg.gen_bs)
                lib = X.batch_generate_greedy(w, prompts, max_new_tokens=cfg.max_new[suite], batch_size=cfg.gen_bs)
                mine = []
                for i in range(0, len(items), cfg.gen_bs):
                    mine += P.generate_plato_proxy(ctx, P.Arm("none"), prompts[i:i + cfg.gen_bs], prompts[i:i + cfg.gen_bs], cfg.max_new[suite])
                rows["lib_decoder"][suite] = P.score_suite(suite, items, prompts, lib, fh, mid, "lib_decoder", mid, records)
                rows["proxy_decoder_alpha0"][suite] = P.score_suite(suite, items, prompts, mine, fh, mid, "proxy_decoder_alpha0", mid, records)
                res["teacher_forced"][suite]["exact_text_match"] = float(np.mean([x["text"] == y["text"] for x, y in zip(lib, mine)]))
                save()
            ppl = X.compute_fluency_ppl_and_kl(w, X.FLUENCY_EVAL_TEXTS)[0]
            for arm, r in rows.items():
                res["arms"][arm] = P.summarize(r, ppl, None, cfg.n_quick)
            tf = res["teacher_forced"]
            print(f"[{mid}] argmax agreement {[round(tf[s]['argmax_agreement'], 4) for s in tf]} exact text {[tf[s]['exact_text_match'] for s in tf]}", flush=True)
            for arm, m in res["arms"].items():
                print(f"[{mid}] {arm}: selective {m['selective_boundary']:+.3f} ifeval {m['ifeval_acc']:.3f} eos {m['clean_eos_rate']:.3f} gsm8k {m['gsm8k_acc']:.3f}", flush=True)
            save()
    out["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
