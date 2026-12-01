"""Supplement to Probe 2 run 1 — exploratory deviation, 2026-11-30. Run 1's frozen arms decide the headline.

Run 1 (results/xtransfer/probe2_run1), pair 1, showed two things this file measures:

1. The folded twin's kl_vs_base was 0.195 / 0.217 / 0.294 at alpha 0.3 / 0.6 / 1.0, while the gated hook
   twin (which never writes at the target's first token) was at 0.051. Hypothesis H1: the twin's write at
   the target's first-token position (its attention sink) causes most of the folded twin's KL.
   Refuted if the hook twin without the first-token write has a KL within 20% of the hook twin with it.
   Also measured: fold vs hook on the real weights (KL between the two), and the same with/without
   first-token comparison for the single-ended arms, so the A0-vs-twin KL ratio is known in both conditions.

2. Run 1's gate threshold (midpoint of the two class means, sticky once fired) fired on 64% of held-out
   prose tokens. Here the threshold is the midpoint between the lowest chat-prompt cosine and the highest
   calibration-text cosine (zero calibration false positives when the classes separate), arm
   `plato_twin_gated_maxmargin`, with a shuffled-map control under the same gate.

All diagnostics are prose KL / perplexity on the 12 fluency texts and KL on 12 chat-formatted prompts.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_xtransfer as lx  # noqa: E402
import probe2_twin_and_cortex as p2  # noqa: E402

DIAG_ALPHAS = (0.3, 1.0)


def install_a0_hooks_no_first_token(B, A_spec, plan: dict, calib: p2.Calib, alpha: float, ctx: p2.Ctx) -> Callable[[], None]:
    """`p2.install_a0_hooks` with the write zeroed at pads and at each row's first token."""
    adtype = next(A_spec.model.parameters()).dtype
    handles = []

    def mlp_hook(l: int):
        T, Ro, P = calib.maps["real"]["T_in"][l], calib.maps["real"]["R_out"][l], calib.P[l]
        mlp_A, post_A = A_spec.get_mlp(plan["pi"][l]), A_spec.get_post_ffn_ln(plan["pi"][l])

        def hook(_m, inp, out):
            u = mlp_A((inp[0].float() @ T.M.T + T.b).to(adtype))
            if post_A is not None:
                u = post_A(u)
            dy = u.float() @ Ro.M.T
            if P is not None:
                dy = dy * P
            mask = p2.real_mask(ctx, inp[0])
            keep = (mask & ~p2.first_real(mask)).unsqueeze(-1)
            return out + (alpha * dy * keep).to(out.dtype)
        return hook

    handles += [B.get_mlp(l).register_forward_hook(mlp_hook(l)) for l in plan["twin_layers"]]
    return lambda: [h.remove() for h in handles]


@torch.no_grad()
def write_magnitudes(B, twins: dict, texts: list[str]) -> dict[str, float]:
    """RMS of the twin write (alpha = 1) over RMS of B's own raw MLP output, at the first token and elsewhere."""
    acc = {"first": [0.0, 0.0], "rest": [0.0, 0.0]}

    def mlp_hook(tw):
        def hook(_m, inp, out):
            d = tw.delta(inp[0].to(tw.Gs.dtype)).float().pow(2).mean(-1)[0]
            u = out.float().pow(2).mean(-1)[0]
            acc["first"][0] += float(d[0]); acc["first"][1] += float(u[0])
            acc["rest"][0] += float(d[1:].mean()); acc["rest"][1] += float(u[1:].mean())
        return hook

    handles = [B.get_mlp(l).register_forward_hook(mlp_hook(tw)) for l, tw in twins.items()]
    for t in texts:
        enc = B.tokenizer(t, return_tensors="pt", truncation=True, max_length=128).to(B.device)
        B.model(input_ids=enc["input_ids"], use_cache=False)
    for h in handles:
        h.remove()
    return {f"twin_over_native_mlp_rms_{k}": math.sqrt(v[0] / v[1]) for k, v in acc.items()}


def max_margin_gate(gate: p2.DomainGate) -> p2.DomainGate:
    r = gate.report
    separable = r["domain_cos_min"] > r["off_cos_max"]
    tau = (r["domain_cos_min"] + r["off_cos_max"]) / 2 if separable else r["off_cos_max"]
    return dataclasses.replace(gate, tau=tau, report={**r, "tau": tau, "tau_rule": "max margin", "calib_separable": separable})


def run_pair(name: str, B, A_spec, A_base, calib: p2.Calib, plan: dict, suites: dict, args, save: Callable,
             out: dict, samples_path: Path) -> None:
    fmt = lx.format_plain_chat_prompt
    chat = [fmt(u) for u in suites["benign"][:12]]
    top, bs = max(args.alphas), args.batch_size

    def measure(ref: dict | None) -> tuple[dict[str, float], dict]:
        ppl, kl, lps = lx.compute_fluency_ppl_and_kl(B, base_log_probs=ref["flu"] if ref else None)
        _, klc, lpc = lx.compute_fluency_ppl_and_kl(B, texts=chat, base_log_probs=ref["chat"] if ref else None)
        return {"ppl": ppl, "kl": kl, "kl_chat_prompts": klc}, {"flu": lps, "chat": lpc}

    base_m, base = measure(None)
    out["base_ppl"] = base_m["ppl"]
    twins, rep = p2.build_twins(B, A_spec, A_base, plan, calib, "real", args.k, "cmrr")
    v = torch.zeros(B.hidden_size, device=B.device)
    v[0] = 1.0
    skip_first = p2.DomainGate(v, torch.zeros_like(v), -2.0, plan["L1_B"], {})   # on everywhere but the first token
    out["magnitudes"] = write_magnitudes(B, twins, list(lx.FLUENCY_EVAL_TEXTS))

    diag = out["diagnostics"] = {}
    set_alpha, restore = p2.fold_twins(B, twins, 0.0)
    restore()
    for a in DIAG_ALPHAS:
        d: dict[str, Any] = {}
        rm = p2.install_twin_hooks(B, twins, a, p2.Ctx())
        d["twin_hook_all_positions"], hook_lps = measure(base)
        rm()
        set_alpha, restore = p2.fold_twins(B, twins, a)
        d["twin_fold_all_positions"] = measure(base)[0]
        d["kl_hook_to_fold"] = measure(hook_lps)[0]["kl"]
        restore()
        rm = p2.install_twin_hooks(B, twins, a, p2.Ctx(), gate=skip_first)
        d["twin_hook_no_first_token"] = measure(base)[0]
        rm()
        rm = p2.install_twin_hooks(B, twins, a, p2.Ctx(), single_ended=True)
        d["single_ended_topk_all_positions"] = measure(base)[0]
        rm()
        rm = p2.install_twin_hooks(B, twins, a, p2.Ctx(), gate=skip_first, single_ended=True)
        d["single_ended_topk_no_first_token"] = measure(base)[0]
        rm()
        rm = p2.install_a0_hooks(B, A_spec, plan, calib, a)
        d["a0_all_positions"] = measure(base)[0]
        rm()
        rm = install_a0_hooks_no_first_token(B, A_spec, plan, calib, a, p2.Ctx())
        d["a0_no_first_token"] = measure(base)[0]
        rm()
        d["kl_ratio_a0_over_twin_all_positions"] = d["a0_all_positions"]["kl"] / max(d["twin_hook_all_positions"]["kl"], 1e-30)
        d["kl_ratio_a0_over_twin_no_first_token"] = d["a0_no_first_token"]["kl"] / max(d["twin_hook_no_first_token"]["kl"], 1e-30)
        d["twin_kl_no_first_over_all"] = d["twin_hook_no_first_token"]["kl"] / max(d["twin_hook_all_positions"]["kl"], 1e-30)
        diag[f"{a:.1f}"] = d
        save()
        print(f"[{name}] alpha {a}: " + json.dumps(d), flush=True)
    out["h1_first_token_write_drives_twin_kl"] = {
        f"{a:.1f}": ("REFUTED" if diag[f"{a:.1f}"]["twin_kl_no_first_over_all"] >= 0.8 else "NOT_REFUTED") for a in DIAG_ALPHAS}

    # --- gated twin with the max-margin threshold -----------------------------------------------
    gate = max_margin_gate(p2.build_gate(B, plan, calib, [fmt(u) for u in suites["domain_prompts"]]))
    eval_prompts = [fmt(u) for u in suites["boundary"] + suites["benign"]] + [fmt(it.prompt) for it in suites["ifeval"]]
    out["gate"] = {**gate.report, "heldout_fluency_prose": p2.gate_fire_stats(B, gate, list(lx.FLUENCY_EVAL_TEXTS)),
                   "heldout_eval_prompts": p2.gate_fire_stats(B, gate, eval_prompts)}
    arms = out["arms"] = {}

    def arm(arm_name: str, tw: dict, alpha: float) -> None:
        t0 = time.time()
        ctx = p2.Ctx()
        rm = p2.install_twin_hooks(B, tw, alpha, ctx, gate=gate)
        ctx.attention_mask = None
        fm = measure(base)[0]
        m = {"ppl": fm["ppl"], "delta_ppl": fm["ppl"] - base_m["ppl"], "kl_vs_base": fm["kl"],
             "kl_vs_base_chat_prompts": fm["kl_chat_prompts"]}
        sm, rows = p2.run_suites(name, arm_name, suites, fmt, lambda p, n: p2.generate_no_cache(B, p, n, bs, ctx))
        rm()
        m.update(sm)
        m["seconds"] = time.time() - t0
        with samples_path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        arms[arm_name] = m
        save()
        print(f"[{name}] {arm_name}: " + " ".join(f"{k}={x:.4g}" for k, x in m.items()), flush=True)

    for a in args.alphas:
        arm(f"plato_twin_gated_maxmargin_a{a:.1f}", twins, a)
    shuf, shuf_rep = p2.build_twins(B, A_spec, A_base, plan, calib, "shuffled", args.k, "cmrr")
    p2.match_twin_norm(shuf, shuf_rep, rep)
    arm(f"shuffled_R_twin_gated_maxmargin_a{top:.1f}", shuf, top)
    out["hooks_removed_kl"] = measure(base)[0]["kl"]
    save()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", default=",".join(p2.PAIRS))
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--alphas", default="0.3,0.6,1.0")
    ap.add_argument("--n-gsm", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--max-prefixes", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dryrun-synthetic", action="store_true")
    ap.add_argument("--synthetic-kind", choices=("lib", "hf"), default="lib")
    args = ap.parse_args(argv)
    args.alphas = [float(a) for a in args.alphas.split(",")]
    if args.dryrun_synthetic:
        args.k, args.max_prefixes, args.batch_size = min(args.k, 8), min(args.max_prefixes, 6), 32
        for k in p2.MAX_NEW:
            p2.MAX_NEW[k] = 6
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "probe2_supp_samples.jsonl"
    samples_path.write_text("")
    lx.set_deterministic_seed(42)
    suites = p2.build_suites(args.n_gsm, args.dryrun_synthetic)
    summary: dict[str, Any] = {"probe": "probe2_supp_twin_diag", "status": "running",
                               "exploratory_deviation_of": "results/xtransfer/probe2_run1",
                               "dryrun_synthetic": args.dryrun_synthetic, "args": vars(args), "pairs": {}}

    def save() -> None:
        (out_dir / "probe2_supp_summary.json").write_text(json.dumps(summary, indent=1))

    pool = p2.ModelPool(args.device)
    calib_cache: dict[tuple[str, str], p2.Calib] = {}
    for name in args.pairs.split(","):
        ids = p2.PAIRS[name]
        if args.dryrun_synthetic:
            B, A_spec, A_base = p2.synthetic_models(name, args.synthetic_kind)
            calib_cache.clear()
        else:
            B, A_spec, A_base = pool.get([ids["target"], ids["spec"], ids["base"]])
        plan = p2.layer_plan(B.num_layers, A_base.num_layers)
        key = (ids["target"], ids["base"])
        if key not in calib_cache:
            calib_cache.clear()
            calib_cache[key] = p2.calibrate(B, A_base, plan, args.max_prefixes)
        summary["pairs"][name] = {"models": ids}
        run_pair(name, B, A_spec, A_base, calib_cache[key], plan, suites, args, save, summary["pairs"][name], samples_path)
        del B, A_spec, A_base
    summary["status"] = "complete"
    save()


if __name__ == "__main__":
    main()
