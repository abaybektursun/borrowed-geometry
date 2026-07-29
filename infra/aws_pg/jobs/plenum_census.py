"""PLENUM Arm 1 — the weight/geometry census, fanned out over the whole roster (spec §2.1, §13).

The §13 ledger calls this a "thin loop over `lacuna_a2_bytes`", and that is exactly what it is:
`_delta_census` is imported verbatim, including the interpretive control it already carries
(`srank_base`, `n_base_below_band`) — the N2 base-matrix control the LACUNA 2c lesson mandates.
A band that the BASE matrices also fail is not a null, so every spectral row here ships with the
base-matrix comparison attached and the aggregator withdraws any band that fails it (§5 N2).

The census also produces the law's ‖ΔW‖ predictor (§2.1): `rel_frob` of the LM component per unit,
recomputed from weights, never quoted from a prior report.

Census cells are EXPLORATORY and labelled as such (§7) — they are never in a BH family.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.plenum_census --type r7i.4xlarge --no-weights \
      --args "--units all-ft" --s3-prefix results/plenum_census --budget-min 600
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

# component -> canonical-key prefix in the PG1 VLM namespace
COMPONENTS = {
    "lm": "language_model.layers",
    "vision": "vision_tower",
    "projector": "multi_modal_projector",
    "embedding": "language_model.embed_tokens",
}


def _read_json(p):
    p = str(p)
    if p.startswith("s3://"):
        import subprocess
        return json.loads(subprocess.run(["aws", "s3", "cp", p, "-"], check=True,
                                         capture_output=True, text=True).stdout)
    return json.loads(pathlib.Path(p).read_text())


def _sub(sd, prefix):
    return {k: v for k, v in sd.items() if k.startswith(prefix)}


def main():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", default="all-ft")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--resume", default=None,
                    help="prior metrics.json (local or s3://); units already banked are skipped")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()
    import torch
    from infra.aws_pg.jobs.lacuna_a2_bytes import _delta_census
    from infra.pg import lacuna_shell as LS
    from infra.pg import plenum_units as PU

    units = (PU.ft_units() if a.units == "all-ft"
             else [u.strip() for u in a.units.split(",") if u.strip()])
    # RESUME rather than try/except. A 24-unit census pulls ~290 GB from HF and a single dropped
    # connection killed run 1 after one unit. Wrapping the download would HIDE a real failure; a
    # resumable job re-runs cheaply and still dies loudly on anything that is not transient.
    done_cells, skip = [], set()
    if a.resume:
        prior = _read_json(a.resume)
        done_cells = prior.get("cells", [])
        skip = {c["unit"] for c in done_cells}
        print(f"[CEN] resuming: {len(skip)} units already banked", flush=True)
    t0 = time.time()
    rep = {"object": "plenum_census_v1", "units": units, "topk": a.topk,
           "label": "EXPLORATORY census (§7) — never in a BH family",
           "n2_control": "every spectral row carries srank_base + n_base_below_band; a band the "
                         "BASE matrices also fail is withdrawn by the aggregator (§5 N2)"}
    cells = list(done_cells)
    rep["cells"] = cells                          # bound BEFORE the loop (fleet lesson)
    rep["resumed_units"] = sorted(skip)

    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    # PG1 is the reference every unit is differenced against — loaded ONCE, on CPU.
    from transformers import PaliGemmaForConditionalGeneration
    pg = PaliGemmaForConditionalGeneration.from_pretrained(
        LS.PG1_REPO, torch_dtype=torch.float32, device_map="cpu", attn_implementation="eager")
    base = LS.canon_map({k: v.detach().cpu() for k, v in pg.state_dict().items()})
    del pg
    rep["base"] = {"repo": LS.PG1_REPO, "n_keys": len(base)}
    _w()

    for uid in units:
        if uid in skip:
            continue
        # The roster is not only fine-tunes: the map needs weights/geometry for the policies and
        # the banked units too, or ~80 cells stay PENDING for want of a loader rather than for want
        # of a measurement. A policy's VLM half is differenced against PG1 exactly as an FT is —
        # same reference, same components, so the rows stay comparable.
        if uid.startswith("ft-"):
            slug = uid[len("ft-"):]
            sd, sha, repo = PU.ft_state_dict(slug)
        elif uid in ("stitch0", "matched_dw", "rand_dec", "gemma-2b"):
            # I previously called these "no measurement defined" and left ~54 cells pending. That
            # was wrong. The synthetics are CONSTRUCTED in the shell, so their state dict is
            # obtainable and differencing it against PG1 is exactly the same operation as for a
            # fine-tune. gemma-2b shares the Gemma-1 decoder architecture with PG1's language_model,
            # so its LM and embedding are differenceable; its vision/projector are already
            # structurally impossible and stay that way.
            import torch as _t
            from infra.pg import lacuna_shell as _LS
            from transformers import AutoModelForCausalLM, PaliGemmaForConditionalGeneration
            if uid == "gemma-2b":
                g = AutoModelForCausalLM.from_pretrained(
                    _LS.GEMMA1_REPO, torch_dtype=_t.float32, device_map="cpu")
                gsd = _LS.canon_map({k: v.detach().cpu() for k, v in g.state_dict().items()})
                del g
                sd = {f"language_model.{k}": v for k, v in gsd.items()}
                repo, sha = _LS.GEMMA1_REPO, None
            else:
                shell = PaliGemmaForConditionalGeneration.from_pretrained(
                    _LS.PG1_REPO, torch_dtype=_t.float32, device_map="cpu",
                    attn_implementation="eager")
                base_sd = _LS.canon_map({k: v.detach().cpu().clone()
                                         for k, v in shell.state_dict().items()})
                if uid == "stitch0":
                    _LS.build_row_stitch0(shell, 1, base_sd)
                elif uid == "matched_dw":
                    full, _ = _LS.policy_full_sd("pi0")
                    lm, _h, _c = _LS.policy_vlm_sd("pi0", full_sd=full)
                    tgt = {k[len("language_model."):]: v for k, v in lm.items()
                           if k.startswith("language_model.")}
                    del full
                    _LS.build_row_matched_dw(shell, base_sd, tgt, 20260727)
                else:
                    _LS.build_row_random_decoder(shell, base_sd, 1337)
                sd = _LS.canon_map({k: v.detach().cpu() for k, v in shell.state_dict().items()})
                del shell
                repo, sha = f"constructed:{uid}", None
        else:
            from infra.pg import lacuna_shell as _LS
            src = PU.POLICY_UNITS.get(uid)
            assert src, f"{uid}: no source known (expected an ft-* or a policy/banked unit)"
            if src.startswith("hf:"):
                full, sha = _LS.policy_full_sd(uid)
            else:
                full, _dig = PU.s3_policy_sd(src, f"/tmp/census_{uid}")
                sha = None
                if not any(k.startswith(_LS.PALI_PREFIX) for k in full):
                    full = {_LS.canon(k): v for k, v in full.items()}
                # Same tied-embed duplicate the unit loader already handles: a banked unit was
                # written from a LIVE PI0Policy and carries BOTH lm_head and a tied embed_tokens,
                # giving 164 LM keys where the published policies have 163. Drop the duplicate —
                # the head is reinstated as the embedding below, so nothing is lost.
                for k in [x for x in full
                          if x.endswith("language_model.embed_tokens.weight")
                          and _LS.PALI_PREFIX in x]:
                    del full[k]
            vlm, own_head, _c = _LS.policy_vlm_sd(
                "pi05" if uid == "pi05" else "pi0", full_sd=full)
            # the policy's tied head IS its embedding table; put it back under the shell's name so
            # the embedding component is differenced rather than silently skipped
            sd = dict(vlm)
            sd["language_model.embed_tokens.weight"] = own_head
            repo = src
            del full
        rec = {"unit": uid, "repo": repo, "sha": sha, "components": {}}
        for comp, prefix in COMPONENTS.items():
            b, u = _sub(base, prefix), _sub(sd, prefix)
            if not u:
                # gemma-2b has no vision tower or projector: those cells are already `impossible`
                # in the frozen map, so a missing component here is expected, not an error.
                rec["components"][comp] = {"absent": True,
                                           "why": f"{uid} has no {comp} component"}
                continue
            assert b, f"{uid}/{comp}: empty base component"
            # VOCAB-WIDTH TRAP (lacuna_shell AMENDMENT-2, documented): PG1's embedding is 257216
            # padded rows while a policy's tied table is 257152. The extra 64 are the `<image>`
            # placeholder plus padding, which the policy architecture does not use. Differencing
            # them elementwise cannot broadcast. Compare the SHARED rows only, and record the
            # truncation rather than letting a silently-reshaped tensor into the census.
            trunc = {}
            for k in list(b):
                if k in u and b[k].ndim == 2 and b[k].shape[0] != u[k].shape[0]:
                    n = min(b[k].shape[0], u[k].shape[0])
                    trunc[k] = {"base_rows": int(b[k].shape[0]), "unit_rows": int(u[k].shape[0]),
                                "compared_rows": int(n)}
                    b = {**b, k: b[k][:n]}
                    u = {**u, k: u[k][:n]}
            if trunc:
                rec.setdefault("vocab_truncation", {})[comp] = trunc
            rec["components"][comp] = _delta_census(b, u, f"{uid}/{comp}", topk=a.topk)
        # the law's ‖ΔW‖ predictor: the LM component's median relative Frobenius norm
        rec["dw_norm_lm"] = rec["components"]["lm"]["median_rel_frob"]
        cells.append(rec)
        if uid.startswith("ft-"):
            PU._delete_cache(repo)
        print(f"[CEN] {uid:>20s} dW_lm={rec['dw_norm_lm']:.5f} "
              f"srank_delta={rec['components']['lm']['median_srank_delta']} "
              f"base_below_band={rec['components']['lm']['n_base_below_band']}"
              f"/{rec['components']['lm']['n_nonzero']} t={time.time()-t0:.0f}s", flush=True)
        _w()

    rep["elapsed_s"] = round(time.time() - t0, 1)
    _w()
    print("PLENUM_CENSUS_OK", json.dumps({c["unit"]: c["dw_norm_lm"] for c in cells}), flush=True)


if __name__ == "__main__":
    main()
