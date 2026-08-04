"""ERLANGEN Arm M (+ the Arm B rider) — ONE cost cell d(src → dst) at one seed.

Estimand (spec §2-M, amendment A3): adaptation cost from the `src` task's published fine-tune
toward the `dst` task, under ONE frozen recipe, as the regret area of the adaptation curve:

    s_t  = (nll_0 − nll_t) / (nll_0 − nll_ref)      nll_ref = the DEDICATED ft-dst checkpoint's
                                                    own NLL on the same held-out items
    d    = Σ_t Δexamples · (1 − clamp(s_t, 0, 1))   the area still to travel — LOWER is cheaper
    criterion : s_t ≥ 0.5 (half-way to what the dedicated fine-tune achieves)
    censored  : the criterion is never reached inside the budget → d is a LOWER BOUND (A3c)

The cost is read with the SAME teacher-forced NLL instrument the rest of the program uses, so no
per-task metric plumbing enters the comparison; the budget ladder is read off ONE curve rather
than run twice.

Arm B rides this run (spec §2-B): per-step gradient energy inside the consensus untouched core vs
a matched-random subspace of the same dimension, the end-of-run displacement ratio, and the
curvature quadratic form in both directions at 3 checkpoints.

    python -m infra.aws_pg.jobs.erlangen_m --out DIR --src cococap --dst refcoco --seed 0
        [--budget 4000] [--rank 512] [--basis-s3 s3://…/erlangen_core_basis.npz]

No try/except (CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import time

QK_SUFFIX = ("self_attn.q_proj", "self_attn.k_proj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=4000, help="training EXAMPLES (the spec ladder)")
    ap.add_argument("--ladder", default="1000,4000")
    ap.add_argument("--n-eval", type=int, default=128)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rank", type=int, default=512)
    ap.add_argument("--alpha", type=float, default=-1.0, help="-1 → α = rank (scale 1.0)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--basis-s3", default="")
    ap.add_argument("--n-grad-probe", type=int, default=8, help="gradient-rider measurement points")
    ap.add_argument("--skip-curvature", action="store_true")
    a = ap.parse_args()
    if a.alpha < 0:
        a.alpha = float(a.rank)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from infra.pg import diff_harvest as H
    H.hf_online_setup()

    import numpy as np
    import torch
    from transformers import get_scheduler

    from infra.pg import erlangen_probe as P
    from infra.pg import erlangen_tasks as ET
    from infra.pg import relearn as R
    from infra.pg.lacuna_shell import canon, load_pg1, pg1_baseline_sd

    assert torch.cuda.is_available(), "Arm M needs a GPU"
    device = "cuda"
    t0 = time.time()
    ladder = [int(x) for x in a.ladder.split(",")]
    rep = {"object": "erlangen_m_cell_v1", "src": a.src, "dst": a.dst, "seed": a.seed,
           "recipe": {"rank": a.rank, "alpha": a.alpha, "lr": a.lr, "batch": a.batch,
                      "warmup": a.warmup, "budget_examples": a.budget, "ladder": ladder,
                      "scheduler": "cosine", "optimizer": "adamw",
                      "scope": "ONE frozen recipe; the estimand is the axiom PATTERN, not levels"},
           "ft_repos": {"src": ET.FT_REPOS[a.src], "dst": ET.FT_REPOS[a.dst]}}

    def bank():
        (out / f"erlangen_m_{a.src}__{a.dst}_s{a.seed}.json").write_text(json.dumps(rep, indent=2))

    bank()
    model, proc = load_pg1(device=device)
    pg1_sd = pg1_baseline_sd(model)
    lm = model.get_submodule("model.language_model") if hasattr(model, "model") else None

    # --- items: eval first, train from the DISJOINT continuation (erlangen_tasks) --------------
    ev = ET.items(a.dst, "eval", a.n_eval)
    tr = ET.items(a.dst, "train", a.n_train, n_eval_skip=a.n_eval)
    print(f"[M] {a.src}→{a.dst} items: eval={len(ev)} train={len(tr)} ({time.time()-t0:.0f}s)",
          flush=True)

    # --- the criterion anchor: what the DEDICATED ft-dst scores on these very items ------------
    dst_sd = P.donor_repo(ET.FT_REPOS[a.dst])
    P.install_unit(model, "ft_dst", pg1_sd, sd=dst_sd)
    nll_ref = float(np.mean(P.score_pack(model, proc, device, ev, batch_size=a.batch)))
    del dst_sd
    rep["nll_ref"] = nll_ref

    src_sd = P.donor_repo(ET.FT_REPOS[a.src])
    P.install_unit(model, "ft_src", pg1_sd, sd=src_sd)
    del src_sd
    nll_0 = float(np.mean(P.score_pack(model, proc, device, ev, batch_size=a.batch)))
    rep["nll_0"] = nll_0
    rep["headroom"] = nll_0 - nll_ref
    print(f"[M] nll_0={nll_0:.4f} nll_ref={nll_ref:.4f} headroom={nll_0-nll_ref:+.4f}", flush=True)
    bank()
    # RANGE GUARD, both directions: no headroom (the src already matches the dedicated ft) makes
    # the normalised curve undefined; a NEGATIVE headroom means the src is already BETTER, which is
    # data, not an error — both are recorded and the cell is flagged rather than silently divided.
    rep["degenerate_headroom"] = bool(abs(nll_0 - nll_ref) < 1e-3)

    # --- adapters (the frozen recipe) -----------------------------------------------------------
    lm = model.get_submodule("model.language_model")
    info = R.attach_adapters(lm, rank=a.rank, seed=1337 + a.seed, alpha=a.alpha)
    rep["adapters"] = {k: v for k, v in info.items() if k != "names"}
    rep["adapters"]["n_names"] = len(info["names"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_steps = a.budget // a.batch
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=int(a.warmup * n_steps),
                          num_training_steps=n_steps)
    print(f"[M] adapters: {info['n_modules']} modules, {info['trainable_params']:,} trainable, "
          f"{n_steps} steps", flush=True)

    # --- Arm B: the core basis + its matched-random twin ---------------------------------------
    basis, rand_basis, qk_mods = {}, {}, {}
    if a.basis_s3:
        local = out / "erlangen_core_basis.npz"
        subprocess.run(["aws", "s3", "cp", a.basis_s3, str(local), "--region", "us-east-1"],
                       check=True)
        z = np.load(local)
        rng = np.random.default_rng(20260803 + a.seed)
        for name, mod in lm.named_modules():
            if not any(name.endswith(s) for s in QK_SUFFIX):
                continue
            key = canon(f"language_model.{name}.weight").replace(".", "__")
            if key not in z:
                continue
            U = torch.from_numpy(z[key]).to(device)
            k, d = U.shape[1], U.shape[0]
            A = torch.from_numpy(rng.standard_normal((d, k))).float()
            Q, _ = torch.linalg.qr(A)
            basis[name] = U
            rand_basis[name] = Q.to(device)
            qk_mods[name] = mod
        rep["arm_b"] = {"n_qk_matrices": len(basis), "k": int(next(iter(basis.values())).shape[1])}
        print(f"[M] Arm B rider armed on {len(basis)} q/k matrices", flush=True)
    else:
        rep["arm_b"] = {"n_qk_matrices": 0, "note": "no basis supplied — B rows pending"}
    bank()

    def collate(rows):
        b = proc(text=[r["prompt"] for r in rows], images=[r["image"] for r in rows],
                 suffix=[r["target"] for r in rows], return_tensors="pt", padding="longest")
        b["pixel_values"] = b["pixel_values"].to(torch.bfloat16)
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}

    def grad_probe(tag, step):
        """⟨g, Π_core g⟩ vs ⟨g, Π_rand g⟩ on the BASE q/k weights (they are frozen for training;
        requires_grad is enabled only for the measurement and switched back off)."""
        if not basis:
            return None
        for n, m in qk_mods.items():
            m.base.weight.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        rows = tr[(step * a.batch) % len(tr): (step * a.batch) % len(tr) + a.batch]
        if len(rows) < a.batch:
            rows = tr[: a.batch]
        loss = model(**collate(rows)).loss
        loss.backward()
        e_core, e_rand, per = 0.0, 0.0, {}
        for n, m in qk_mods.items():
            g = m.base.weight.grad
            assert g is not None, f"no gradient reached the base weight of {n}"
            gf = g.float()
            c = float((gf @ basis[n]).pow(2).sum())
            r_ = float((gf @ rand_basis[n]).pow(2).sum())
            e_core += c
            e_rand += r_
            per[n] = {"core": c, "rand": r_}
            m.base.weight.grad = None
            m.base.weight.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        return {"tag": tag, "step": step, "loss": float(loss.item()),
                "energy_core": e_core, "energy_rand": e_rand,
                "ratio": e_core / max(e_rand, 1e-30), "per_matrix": per}

    def curvature_probe(step):
        """vᵀHv along the in-core vs in-random gradient components (double backward, batch 1,
        fp32 accumulation). Descriptive — the §6 verdict order is gradient then displacement."""
        if not basis or a.skip_curvature:
            return None
        for n, m in qk_mods.items():
            m.base.weight.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        rows = tr[:1]
        loss = model(**collate(rows)).loss
        ws = [m.base.weight for m in qk_mods.values()]
        gs = torch.autograd.grad(loss, ws, create_graph=True)
        names = list(qk_mods)
        outv = {}
        for tag, B in (("core", basis), ("rand", rand_basis)):
            dirs = [(g.float() @ B[n] @ B[n].T).detach() for g, n in zip(gs, names)]
            nrm = sum(float(d.pow(2).sum()) for d in dirs) ** 0.5
            if nrm <= 0:
                outv[tag] = float("nan")
                continue
            dirs = [d / nrm for d in dirs]
            gd = sum((g.float() * d).sum() for g, d in zip(gs, dirs))
            hv = torch.autograd.grad(gd, ws, retain_graph=True)
            outv[tag] = float(sum((h.float() * d).sum() for h, d in zip(hv, dirs)))
        for n, m in qk_mods.items():
            m.base.weight.grad = None
            m.base.weight.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        return {"step": step, "vHv_core": outv["core"], "vHv_rand": outv["rand"],
                "ratio": outv["core"] / outv["rand"] if outv["rand"] not in (0.0,) else float("nan")}

    # --- train, with the curve measured at the ladder points ------------------------------------
    eval_at = sorted({0, *ladder, a.budget})
    probe_at = sorted({int(round(i * n_steps / max(a.n_grad_probe, 1))) for i in range(a.n_grad_probe)})
    curv_at = sorted({0, n_steps // 2, max(n_steps - 1, 0)})
    rep["curve"] = [{"examples": 0, "nll": nll_0,
                     "s": 0.0 if abs(nll_0 - nll_ref) > 1e-9 else 1.0}]
    rep["grad_probes"], rep["curvature"] = [], []
    bank()

    step, ex = 0, 0
    model.train()
    while step < n_steps:
        rows = [tr[(step * a.batch + j) % len(tr)] for j in range(a.batch)]
        if step in probe_at:
            rep["grad_probes"].append(grad_probe("train", step))
        if step in curv_at:
            c = curvature_probe(step)
            if c:
                rep["curvature"].append(c)
        outb = model(**collate(rows))
        loss = outb.loss
        assert torch.isfinite(loss), f"non-finite loss at step {step}"
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        ex += a.batch
        if ex in eval_at or step == n_steps:
            model.eval()
            nll = float(np.mean(P.score_pack(model, proc, device, ev, batch_size=a.batch)))
            model.train()
            den = nll_0 - nll_ref
            s = (nll_0 - nll) / den if abs(den) > 1e-9 else float("nan")
            rep["curve"].append({"examples": ex, "nll": nll, "s": s, "loss": float(loss.item())})
            print(f"[M] {a.src}→{a.dst} ex={ex} nll={nll:.4f} s={s:+.3f} "
                  f"({(time.time()-t0)/60:.1f}min)", flush=True)
            bank()
    model.eval()

    # --- Arm B: end-of-run displacement ---------------------------------------------------------
    if basis:
        dc, dr = 0.0, 0.0
        for n, m in qk_mods.items():
            dW = (m.scale * (m.A.float() @ m.B.float()))
            dc += float((dW @ basis[n]).pow(2).sum())
            dr += float((dW @ rand_basis[n]).pow(2).sum())
        rep["arm_b"]["displacement_core"] = dc
        rep["arm_b"]["displacement_rand"] = dr
        rep["arm_b"]["displacement_ratio"] = dc / max(dr, 1e-30)
        rep["arm_b"]["gradient_ratio_mean"] = float(np.mean(
            [g["ratio"] for g in rep["grad_probes"] if g]))
        print(f"[M] Arm B: grad ratio={rep['arm_b']['gradient_ratio_mean']:.4f} "
              f"disp ratio={rep['arm_b']['displacement_ratio']:.4f}", flush=True)

    # --- the cost estimand + censoring ----------------------------------------------------------
    cur = rep["curve"]
    xs = [c["examples"] for c in cur]
    ss = [min(max(c["s"], 0.0), 1.0) if c["s"] == c["s"] else 0.0 for c in cur]
    cost = 0.0
    for i in range(1, len(xs)):
        cost += (xs[i] - xs[i - 1]) * (1.0 - (ss[i] + ss[i - 1]) / 2.0)
    reached = next((c["examples"] for c in cur if c["s"] == c["s"] and c["s"] >= 0.5), None)
    rep["cost_auc"] = cost
    rep["examples_to_criterion"] = reached
    rep["censored"] = bool(reached is None)
    rep["cost_by_budget"] = {}
    for b in ladder:
        sub = [c for c in cur if c["examples"] <= b]
        cb = 0.0
        for i in range(1, len(sub)):
            cb += (sub[i]["examples"] - sub[i - 1]["examples"]) * (
                1.0 - (min(max(sub[i]["s"], 0), 1) + min(max(sub[i - 1]["s"], 0), 1)) / 2.0)
        rep["cost_by_budget"][str(b)] = cb
    rep["total_secs"] = time.time() - t0
    rep["DONE"] = True
    bank()
    print(f"[M] DONE {a.src}→{a.dst} s{a.seed} cost={cost:.1f} censored={rep['censored']} "
          f"in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
