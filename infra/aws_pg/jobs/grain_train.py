"""GRAIN T2+T3 (GPU) — train the frozen grain grid on the T1 shards at ONE site, gate every
config behaviorally (FLENS rule: behavior + cosine, never variance-EV), select m*, train the
extra seeds, bank everything (T4: downstream loads, never retrains).

Frozen grid (spec §4): W=16384, R_active=96, lr 1e-4, 4000 steps, batch 2048.
  --site primary   : m ∈ {1,4,8,16} @ seed 0 → T3 gates → m* = best held-out FVU among m>1
                     passing T3 → extra seeds {1,2} for m=1 and m* → gates for extras.
  --site secondary --mstar M : {m=1@0, M@0, M@1, M@2} (the primary's m*, passed from its
                     gates.json — never re-selected here).

T3 gates per config:
  1. splice-in on a discovery slice: ΔVQA within the em-noise band (energy-matched random
     ablation at the reconstruction-error energy, 3 seeds; δ_splice = band half-width;
     frozen rule: ΔVQA_splice ≥ em_mean − max(δ_splice, 0.01)) AND |Δppl| ≤ house tol;
     cosine(x̂, x) reported.
  2. identity/inertness: pass-through hook = bitwise no-op (once per job).
  (3. planted-structure recovery runs in the CPU dry-run suite, pre-freeze.)

Intercurrent rule (§3): training divergence → one retry at seed+100, then FAILED (never imputed).

  ./infra/aws_pg/pg run infra.aws_pg.jobs.grain_train --type g6e.8xlarge,p5.4xlarge \
      --no-weights --s3-prefix results/grain_train_primary --budget-min 360 \
      --args "--site primary --harvest-s3 .../grain_harvest/out --gate0-s3 .../grain_gate0/out"
"""
import argparse
import json
import pathlib

M_GRID = (1, 4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--harvest-s3", required=True)
    ap.add_argument("--gate0-s3", required=True)
    ap.add_argument("--site", required=True, choices=("primary", "secondary"))
    ap.add_argument("--mstar", type=int, default=None, help="secondary only: the primary's m*")
    ap.add_argument("--mstar-from", default=None,
                    help="secondary only: path/URI of the primary's gates.json to read m* from")
    ap.add_argument("--n-gate-items", type=int, default=200)
    ap.add_argument("--n-ppl-seq", type=int, default=60)
    ap.add_argument("--steps", type=int, default=4000)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import numpy as np
    import torch
    from infra.aws_pg.jobs import _grain_shared as GS
    from infra.pg import grain_bsf as GB
    from infra.pg import inherit_pg1 as IP
    from infra.pg.ctrliface_core import energy_matched_random, energy_matched_rank

    GS.install_pg()
    banks = GS.load_read_banks()
    L = banks["saction"]["L"] if a.site == "primary" else banks["svl"]["L"]
    key = f"L{L}"
    meta = json.loads(GS.fetch(f"{a.harvest_s3}/harvest_meta.json",
                               "/tmp/grain/harvest_meta.json").read_text())
    X, _labels = GS.load_shards(a.harvest_s3, meta, key)
    stats = torch.load(GS.fetch(f"{a.harvest_s3}/site_stats.pt", "/tmp/grain/site_stats.pt"),
                       map_location="cpu", weights_only=False)
    hbar = stats[L]["hbar"]
    train_idx, hold_idx = GS.disc_holdout_split(X.shape[0])
    Xtr, Xho = X[train_idx], X[hold_idx]
    rep = {"object": "grain_train_v1", "site": a.site, "L": L, "n_train": int(Xtr.shape[0]),
           "n_holdout": int(Xho.shape[0]), "manifest_sha": meta["manifest_sha"],
           "steps": a.steps, "configs": {}}

    def _w():
        (out / "gates.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    # --- model (for the behavioral gates) + shared gate cells ---
    sha, _ = GS.pinned_pg1_sha()
    model, proc = IP.load_pg1(sha=sha)
    layers = IP.decoder_layers(model)
    vqa, _coco = IP.pg1_tasks()
    it = json.loads(GS.fetch(f"{a.gate0_s3}/items_vqa.json", "/tmp/grain/items_vqa.json").read_text())
    rows, hashes = IP.load_items(vqa, it["stream_window"])
    assert hashes == it["hashes"], "item-stream drift vs the gate0 bank — halt"
    split = GS.grain_split(hashes, name="grain_vqa")
    gate_rows = [rows[i] for i in split["disc_idx"]][: a.n_gate_items]
    intact = IP.eval_pg1(model, proc, vqa, gate_rows, "cuda")
    base_ppl = IP.ppl_gate(model, proc, "cuda", n_seq=a.n_ppl_seq)["ppl"]
    rep["gate_slice"] = {"n": len(gate_rows), "intact": intact["score"],
                         "intact_ci": intact["ci95"], "base_ppl": base_ppl}
    _w()

    # --- T3.2 identity/inertness (bitwise, once) ---
    from infra.aws_pg.jobs._inherit_shared import vqa_forward_batches
    inp = vqa_forward_batches(proc, vqa, gate_rows[:8], "cuda")[0]
    with torch.inference_mode():
        base_logits = model(**inp).logits[:, -1, :].float().cpu()
    h = layers[L].register_forward_pre_hook(GB.make_pg1_pre_hook_passthrough(), with_kwargs=True)
    with torch.inference_mode():
        hooked = model(**inp).logits[:, -1, :].float().cpu()
    h.remove()
    assert torch.equal(base_logits, hooked), "pass-through hook NOT bitwise no-op"
    rep["inertness"] = True
    _w()

    em_cache = {}                      # r_e (rounded) → em-noise ΔVQA values (3 seeds)

    def em_band(ae):
        """Energy-matched-noise band for one config: em-random ablation at the reconstruction-
        error energy of the splice, 3 seeds, on the SAME gate slice."""
        n_e = min(20000, Xho.shape[0])
        xe = Xho[:n_e].to("cuda").float()
        with torch.inference_mode():
            rec = ae.decode(ae.encode(xe, use_threshold=True))
            E_target = float(((xe - rec) ** 2).sum().item())
            trace = float(((xe - hbar.to("cuda").float()) ** 2).sum().item())
            cos = float(torch.nn.functional.cosine_similarity(xe, rec, dim=1).mean().item())
        r_e = energy_matched_rank(E_target, trace, IP.D)
        r_key = int(round(r_e / 8.0) * 8) or 1
        if r_key not in em_cache:
            deltas = []
            for s in range(3):
                Qem, _ = energy_matched_random(IP.D, E_target, trace, 500 + s, "cpu",
                                               torch.float64)
                r = IP.eval_pg1(model, proc, vqa, gate_rows, "cuda",
                                ctx=IP.ablate_at(layers, L, Qem, hbar))
                deltas.append(r["score"] - intact["score"])
            em_cache[r_key] = deltas
        d = em_cache[r_key]
        return {"r_e": r_e, "deltas": d, "mean": float(np.mean(d)),
                "halfwidth": float((max(d) - min(d)) / 2)}, cos, E_target / max(trace, 1e-12)

    def gate_config(m, seed):
        cid = f"m{m}_s{seed}"
        ae, cfg = None, None
        for attempt_seed in (seed, seed + 100):        # one retry on divergence, then FAILED
            try:
                ae, cfg = GB.train_block_sae(Xtr, m=m, seed=attempt_seed, device="cuda",
                                             steps=a.steps)
                break
            except AssertionError as e:
                if "non-finite loss" not in str(e):
                    raise
                rep["configs"].setdefault(cid, {})["diverged_seed"] = attempt_seed
                _w()
        if ae is None:
            rep["configs"][cid] = {"state": "FAILED", "reason": "divergence after retry"}
            _w()
            return None
        q = GB.block_quality(ae, Xho, "cuda")
        ae_gpu = ae.to("cuda").eval()
        band, cos, fvu_energy = em_band(ae_gpu)
        spliced = IP.eval_pg1(model, proc, vqa, gate_rows, "cuda",
                              ctx=GB.splice_at(layers, L, ae_gpu))
        with GB.splice_at(layers, L, ae_gpu):
            splice_ppl = IP.ppl_gate(model, proc, "cuda", n_seq=a.n_ppl_seq)["ppl"]
        ae = ae_gpu.to("cpu")
        dvqa = spliced["score"] - intact["score"]
        dppl = splice_ppl - base_ppl
        delta_splice = band["halfwidth"]
        vqa_ok = dvqa >= band["mean"] - max(delta_splice, 0.01)
        ppl_ok = abs(dppl) <= GS.PPL_TOL
        cell = {"state": "ok", "cfg": {k: cfg[k] for k in ("m", "k_blk", "seed", "threshold",
                                                           "final_loss")},
                "quality": q, "cosine_recon": cos, "splice_vqa": spliced["score"],
                "delta_vqa": dvqa, "splice_ppl": splice_ppl, "delta_ppl": dppl,
                "em_band": band, "delta_splice": delta_splice,
                "gate_pass": bool(vqa_ok and ppl_ok),
                "gate_parts": {"vqa_ok": bool(vqa_ok), "ppl_ok": bool(ppl_ok)}}
        rep["configs"][cid] = cell
        name = GS.dict_bank_name(a.site, m, seed)
        GB.save_dict_bank(ae, cfg, q, out / name, meta["manifest_sha"])
        cell["bank"] = name
        _w()
        return cell

    # --- the grid ---
    if a.site == "primary":
        for m in M_GRID:
            gate_config(m, 0)
        passing = {m: rep["configs"][f"m{m}_s0"] for m in M_GRID
                   if rep["configs"][f"m{m}_s0"].get("gate_pass")}
        m_gt1 = {m: c for m, c in passing.items() if m > 1}
        if m_gt1:
            m_star = min(m_gt1, key=lambda m: m_gt1[m]["quality"]["fvu"])
            rep["m_star"] = int(m_star)
            rep["pivot"] = "none"
            for m in sorted({1, m_star} & set(passing)):
                for seed in (1, 2):
                    gate_config(m, seed)
        elif 1 in passing:
            rep["m_star"] = None
            rep["pivot"] = "grain1_only"     # §11.3: block class unfaithful HERE — G descriptive
            for seed in (1, 2):
                gate_config(1, seed)
        else:
            rep["m_star"] = None
            rep["pivot"] = "instrument_null"  # §11.3: program-wide INSTRUMENT-NULL
    else:
        if a.mstar_from is not None:
            pg = json.loads(GS.fetch(a.mstar_from, "/tmp/grain/primary_gates.json").read_text())
            assert pg.get("m_star"), \
                f"primary pivot={pg.get('pivot')} — secondary grid has no m* (halt)"
            a.mstar = int(pg["m_star"])
        assert a.mstar is not None, "--mstar or --mstar-from required for the secondary site"
        gate_config(1, 0)
        for seed in (0, 1, 2):
            gate_config(a.mstar, seed)
        rep["m_star"] = int(a.mstar)
        passing = [c for c in rep["configs"].values() if c.get("gate_pass")]
        rep["pivot"] = "none" if passing else "secondary_unfaithful"

    rep["green"] = True
    _w()
    print("GRAIN_TRAIN_OK", json.dumps(
        {"site": a.site, "m_star": rep.get("m_star"), "pivot": rep.get("pivot"),
         "gates": {k: v.get("gate_pass") for k, v in rep["configs"].items()}}, default=str))


if __name__ == "__main__":
    main()
