"""HANDLE Arm X (GPU) — verdict-level replication of the core laws on a SECOND frozen public
model, PaliGemma-2 (`google/paligemma2-3b-pt-224`, Gemma-2-2B LM). Spec §3.1 Arm X, §3.2 (the
firewall), §6 R-X, §11 P11.

WHAT THIS ARM IS. Arm X asks, for each banked PG1 core law, ONE categorical question: does the
same frozen rule land the SAME branch on a different frozen public model? The deliverable is one
row per core law — {two-regime energy leg, within-level operator ordering, kernel theorems,
mid-stack spike depletion, (bonus) stiff-carries write-side} × {replicates / lands-elsewhere /
VOID}. A law that lands elsewhere on PG2 ACQUIRES its scope boundary — the external-validity datum
no amount of PG1 work can supply. Every landing is informative; a VOID is an honest
instrument-scoping measurement, never a failure.

THE FIREWALL (spec §3.2, reasoned in code below). This arm compares VERDICTS ONLY.
  1. Every PG2 decision threshold is EITHER (a) calibrated on PG2's OWN control data — matched
     seed bands, split-half operator agreement, PG2 Haar bulk references — OR (b) an ARCHITECTURAL
     / mathematical tolerance that is model-independent (theorem exactness ~0 by RMSNorm/RoPE
     algebra; the finite-difference wiring tolerance; participation-ratio math). NEVER a PG1
     number. No PG1 measurement is imported as a PG2 threshold anywhere in this file.
  2. The `pg1` field fed to `adjudicate_rx` is ONLY a categorical branch LABEL (a verdict string
     from the frozen PG1 result docs, `PG1_LABELS` below with provenance). It is a LABEL, not a
     number; it enters ONLY the final `pg1 == pg2` equality check and NEVER touches any PG2
     computation. `adjudicate_rx` (infra/pg/handle_core.py, NOT redefined here) reads
     {law:{pg1,pg2,void}} → per-law replicates/lands-elsewhere/VOID.
  3. Cross-lineage firewall: PG2 is Gemma-2-based; the RETIRED Gemma-2 deletion object is NOT
     touched — no LATLOC/LATABLATE-class deletion contrasts. Arm X only reproduces the
     operator / energy-law / spike / kernel-theorem CONSTRUCTIONS.
  4. Arm X is FULLY INDEPENDENT of the PG1 arms and never blocks them (spec §9.4).

REUSE LEDGER (the parent machinery reproduced on PG2 — nothing about the operator is re-derived).
  * Model load: `PaliGemmaForConditionalGeneration` (the repo's PG2 path — infra/aws_pg/jobs/
    smoke.py, infra/pg/entities.py), bf16, EAGER (sdpa mishandles the prefix-LM mask →
    reference_paligemma_sdpa_wrong_forward). Decoder layers via
    `gemma_scope.resolve_gemma2_layers` (generic Gemma-2 resolver); config resolved DYNAMICALLY
    (num_hidden_layers / hidden_size / num_key_value_heads / head_dim / rope_theta / softcap) —
    NOTHING hardcoded to PG1's 18 layers / d=2048.
  * Operator (SPECTER): `specter_core.make_residual_injector` / `mode_matvec` / `mode_quadform`
    / `lanczos` / `stable_spikes` / `participation_ratio` / `field_quadform` / `adjudicate_ro2_*`
    / `fd_directional_check`; the ppl/vqa operator ITEM builders `_specter_shared.build_ppl_item`
    / `build_vqa_item` / `wikitext_windows` (PaliGemma-generic — same processor conventions on
    PG2). Lanczos top-32 at the embedding-output site, both losses ppl+vqa.
  * Energy-law damage cells (CARRY/ATLAS): coherent-vs-iid residual fields at matched per-token
    energy, `_handle_shared.safe_ppl_gate` readout (the log(1+Δppl) scale).
  * Kernel theorems (SPECTER/ATLAS): the radial-gauge family (`adjudicate_ro2_radial`) and the
    counter-rotated post-RoPE-K coherent slice (`atlas_core.delta_postrope_coherent` +
    `delta_multihead` for GQA) vs a PG2 Haar bulk.
  * Adjudicator: `handle_core.adjudicate_rx` — FED, not redefined.

No try/except hiding — a wrong assumption RAISES (CLAUDE.md). Heavy imports inside main so the
module py_compiles on the control plane; hf_online_setup() before transformers/datasets.

  ./infra/aws_pg/pg run infra.aws_pg.jobs.handle_x --type p5.4xlarge,g6e.8xlarge --no-weights \
      --s3-prefix results/handle_x --budget-min 720 --args "--losses ppl,vqa"
"""
import argparse
import hashlib
import json
import os
import pathlib

PG2_REPO = "google/paligemma2-3b-pt-224"

# ---- frozen scoped-battery constants (spec §3.1 Arm X: ~20-cell + operator pass + spike census).
N_OP_PPL_X = 16          # ppl operator batch A (A1 = first 8, A2 = next 8)
N_OP_HELD_X = 8          # held-out batch B for the spike Rayleigh check
N_OP_VQA_X = 12          # vqa operator batch A (6 + 6)
LANCZOS_M_X = 44         # Lanczos iterations (top-32 Ritz reported); one restart at 2× on non-conv
TOPK_X = 32              # "Lanczos top-32" (spec §3.1)
EPS_PROBE_FRAC = 0.05    # operator probe amplitude ×site_rms (linear jvp ⇒ cancels; conditioning only)
TR_EPS_FRAC = 0.25       # two-regime DAMAGE amplitude ×site_rms (behavioural cell)
N_SEED_TR = 3            # coherent/iid seeds per level → the self-calibrated two-regime band
N_BULK_DRAWS = 8         # Haar bulk draws for the kernel-theorem references
FD_REL_TOL = 1e-2        # Gate-X finite-difference wiring tolerance (architectural, not PG1)
CONV_RESID_FRAC = 0.10   # top-8 Ritz residual ≤ 0.1·λ₁ ⇒ converged
WHITE_SIGN_SEED = 211    # the frozen white-envelope Rademacher sign-set (specter_core convention)

# ===========================================================================
# PG1 branch LABELS (categorical verdicts from the FROZEN PG1 result docs) — provenance recorded.
# THESE ARE LABELS, NOT NUMBERS. They enter ONLY the final `pg1 == pg2` equality in adjudicate_rx
# and NEVER touch any PG2 computation (the firewall, §3.2). Sourced from the lineage RESEARCH_INDEX
# entries 11–13 (BISPEC / ATLAS / SPECTER) + CARRY R-C — verdict strings, not baseline metrics.
# ===========================================================================
PG1_LABELS = {
    "two_regime_energy": (
        "H_two_regime",
        "BISPEC/ATLAS: at matched per-token residual energy a coherent field damages far more "
        "than an incoherent (iid) field, well-separated across sites (results/bispec_*, atlas_m_*)."),
    "operator_ordering": (
        "coherent_ordered",
        "SPECTER results/specter_o: at the embedding-output site the coherent (dc) operator "
        "carries STABLE spikes while the white (iid) operator is flat (PR 498-980, no stable "
        "spike) — coherent modes lead the within-level operator ordering."),
    "kernel_theorems": (
        "H_kernels-hold",
        "SPECTER results/specter_o: counter-rotated post-RoPE-K coherent slice = 2.3e-5×bulk "
        "(theorem verified) AND the radial gauge = 0.196×bulk (H_skip-share-measured) — both "
        "exact-architecture kernel checks land where the theorems require."),
    "midstack_spike_depletion": (
        "H_mid-depleted",
        "SPECTER results/specter_o: dc-ppl operator carries stable spikes at the stack ENDS "
        "(L0 & L14) but the MID site (L8) is spike-free with near-flat ladders — spikes deplete "
        "mid-stack."),
    "stiff_carries_writeside": (
        "H_partial",
        "CARRY results/carry_c_sealed.rc: the stiff subspace beats the matched-rank band but "
        "the flat complement carries MORE (Δcarry flat−stiff = +0.113) — H_partial."),
}


# ===========================================================================
# PG2 load + DYNAMIC architecture resolution (nothing hardcoded to PG1).
# ===========================================================================
def load_pg2(device="cuda", sha=None):
    """PG2 on GPU, bf16, EAGER (mandatory — sdpa mishandles the prefix-LM mask). Returns
    (model, proc, layers, arch) with `arch` resolved from the config, never assumed."""
    import torch
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

    from infra.pg.entities import resolve_submodule_paths
    from infra.pg.gemma_scope import resolve_gemma2_layers
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        PG2_REPO, revision=sha, torch_dtype=torch.bfloat16,
        device_map=device, attn_implementation="eager").eval()
    proc = PaliGemmaProcessor.from_pretrained(PG2_REPO, revision=sha)
    lm = model.get_submodule(resolve_submodule_paths(model)["language_model"])
    layers = resolve_gemma2_layers(lm)
    cfg = model.config
    tcfg = getattr(cfg, "text_config", cfg)              # PaliGemma nests the LM config
    d = int(tcfg.hidden_size)
    n_heads = int(tcfg.num_attention_heads)
    head_dim = int(getattr(tcfg, "head_dim", d // n_heads))
    arch = {
        "num_hidden_layers": int(tcfg.num_hidden_layers),
        "hidden_size": d,
        "num_attention_heads": n_heads,
        "num_key_value_heads": int(getattr(tcfg, "num_key_value_heads", n_heads)),
        "head_dim": head_dim,
        "rope_theta": float(getattr(tcfg, "rope_theta", 10000.0)),
        # Gemma-2 caps attention logits with tanh — the a-priori break-suspect for the T2 key
        # gauge theorem (a constant added to all keys does NOT commute with tanh(·/softcap)).
        "attn_logit_softcapping": (None if getattr(tcfg, "attn_logit_softcapping", None) is None
                                   else float(tcfg.attn_logit_softcapping)),
        "n_resolved_layers": len(layers),
    }
    assert arch["n_resolved_layers"] == arch["num_hidden_layers"], \
        f"resolved {arch['n_resolved_layers']} layers vs config {arch['num_hidden_layers']}"
    assert d > 0 and arch["num_hidden_layers"] >= 6, "PG2 architecture resolution failed"
    return model, proc, layers, arch


def three_depths(n_layers):
    """Early / mid / late sites for the spike census (spec §3.1: '3 depths'). The early site is
    the embedding-output site (residual entering layer 0 — the operator's home). Chosen
    dynamically from PG2's own depth; NEVER the PG1 (0,8,14) triple."""
    depths = [0, n_layers // 2, n_layers - 3]
    assert len(set(depths)) == 3 and 0 <= depths[0] < depths[1] < depths[2] < n_layers, \
        f"degenerate depths {depths} for {n_layers} layers"
    return depths


# ===========================================================================
# Leg A helpers — the two-regime energy DAMAGE cells (coherent vs iid at matched per-token energy).
# Self-calibrated hooks; no position tracker needed (each token normalised independently).
# ===========================================================================
def coherent_hook(u_unit, eps_abs):
    """One shared random direction added to EVERY token at per-token norm eps_abs (the coherent
    regime). u_unit (d,) unit."""
    from infra.pg.inherit_core import _split_hidden

    def hook(_m, args, kwargs):
        hs, rebuild = _split_hidden(args, kwargs)
        x = hs.float()
        field = float(eps_abs) * u_unit.to(x.device).view(1, 1, -1)
        return rebuild((x + field).to(hs.dtype))
    return hook


def white_hook(seed, eps_abs):
    """A fresh iid draw per token, renormalised to per-token norm eps_abs (the incoherent regime).
    Matched per-token energy to the coherent cell by construction."""
    import torch
    from infra.pg.inherit_core import _split_hidden

    def hook(_m, args, kwargs):
        hs, rebuild = _split_hidden(args, kwargs)
        x = hs.float()
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        g = torch.randn(x.shape, generator=gen).to(x.device)
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-12) * float(eps_abs)
        return rebuild((x + g).to(hs.dtype))
    return hook


def label_two_regime(levels):
    """Self-calibrated two-regime label over the per-level (coherent-band, iid-band) readings.
    `levels` = [{coherent:[dmg×seeds], white:[dmg×seeds], both_saturated:bool}]. A level SEPARATES
    iff the coherent seed-band and the iid seed-band are DISJOINT with coherent > iid (bands from
    PG2's OWN seeds — the firewall). Ceiling + VOID: both-saturated levels VOID; an inverted
    majority is its own branch. Majority over the valid levels."""
    valid = [L for L in levels if not L["both_saturated"]]
    if len(valid) < 2:
        return "VOID", {"n_valid": len(valid),
                        "reason": "fewer than 2 readable levels (both regimes saturated)"}
    sep, inv = 0, 0
    for L in valid:
        clo, chi = min(L["coherent"]), max(L["coherent"])
        wlo, whi = min(L["white"]), max(L["white"])
        if clo > whi:
            sep += 1
        elif wlo > chi:
            inv += 1
    n = len(valid)
    ev = {"n_valid": n, "n_separated_coherent_high": sep, "n_inverted": inv}
    if sep > n / 2.0:
        return "H_two_regime", ev
    if inv > n / 2.0:
        return "H_inverted", ev
    return "H_flat", ev


# ===========================================================================
# Operator helpers — site rms, matvec factory, one Lanczos operator estimate (SPECTER-faithful).
# ===========================================================================
def site_rms(layers, L, item, d, dev):
    """rms of the residual ENTERING layers[L] on a clean forward of `item` (delta zeroed)."""
    import torch
    from infra.aws_pg.jobs import _specter_shared as SS
    from infra.pg.inherit_core import _split_hidden
    cap = {}

    def hook(_m, args, kwargs):
        hs, _rebuild = _split_hidden(args, kwargs)
        cap["x"] = hs[0].detach().float()
    h = layers[L].register_forward_pre_hook(hook, with_kwargs=True)
    with torch.no_grad():
        SS.clean_forward(item, d, dev)
    h.remove()
    return float(cap["x"].pow(2).mean().sqrt())


def matvec_factory(items, mode, eps_probe, dev, ss_seed=None):
    """H_ω v with the eps_probe conditioning scale (linear in v ⇒ cancels exactly)."""
    from infra.pg import specter_core as SC

    def mv(v):
        return SC.mode_matvec(items, v.to(dev) * eps_probe, mode, sign_seed=ss_seed) / eps_probe
    return mv


def lanczos_estimate(items, mode, eps_probe, d, dev, ss_seed=None):
    """One Lanczos top-32 estimate with a single restart on non-convergence (SPECTER R-O1)."""
    from infra.pg import specter_core as SC
    res = SC.lanczos(matvec_factory(items, mode, eps_probe, dev, ss_seed), d, m=LANCZOS_M_X,
                     seed=17, device=dev)
    conv = bool((res["resid"][:8] <= CONV_RESID_FRAC * max(float(res["evals"][0]), 1e-30)).all())
    if not conv:
        res = SC.lanczos(matvec_factory(items, mode, eps_probe, dev, ss_seed), d,
                         m=2 * LANCZOS_M_X, seed=17, device=dev)
        res["restarted"] = True
        conv = bool((res["resid"][:8] <= CONV_RESID_FRAC * max(float(res["evals"][0]), 1e-30)).all())
    res["converged"] = conv
    return res


def count_stable_spikes(res_a1, res_a2, held_items, mode, eps_probe, dev, ss_seed=None):
    """Split-half + held-out Rayleigh stable-spike count on PG2's OWN operator (intrinsic
    calibration — split-half overlap ≥ 0.7 and held-out ratio ∈ [0.5, 2], specter_core constants).
    Returns (n_stable, spikes)."""
    from infra.pg import specter_core as SC

    def ray_b(u):
        return SC.mode_quadform(held_items, u.to(dev) * eps_probe, mode,
                                sign_seed=ss_seed) / (eps_probe ** 2)
    spikes, _clusters = SC.stable_spikes(res_a1, res_a2, ray_b, k=TOPK_X)
    return len(spikes), spikes


# ===========================================================================
# The write-side (bonus) inventory — spec §0.5-4: verify PG2 write sources on our storage.
# ===========================================================================
def writeside_inventory():
    """Record what PG2 write sources exist (spec §0.5-4). The CARRY stiff-carries write-side needs
    a per-task FT ROSTER with measurable per-task gains + range-guarded swap-shell cells (the
    PG1 `google/paligemma-3b-ft-<slug>-224` corpus). Verified inventory: PG2 has NO analogous
    per-task FT roster (`google/paligemma2-3b-ft-*` does not exist); only the base
    `paligemma2-3b-pt-224` and the GENERALIST `paligemma2-3b-mix-224` full fine-tune are seeded
    (infra/aws_pg/seed_weights.sh). A single generalist mix write is NOT the CARRY per-task
    roster, and porting CARRY's dense-Q stiff subspace to PG2 exceeds this scoped operator budget.
    → the write-side row is disclosed ABSENT ⇒ VOID (spec §3.2 'runs only if adapters verified,
    else disclosed absent'). This is an honest VOID row, not a failure."""
    return {
        "pg2_base": PG2_REPO,
        "pg2_generalist_full_ft": "google/paligemma2-3b-mix-224 (seeded; NOT a per-task roster)",
        "pg2_per_task_ft_roster": None,
        "roster_pattern_checked": "google/paligemma2-3b-ft-<slug>-224 (does not exist)",
        "verdict": "disclosed-absent",
        "void": True,
        "reading": "no PG2 per-task FT roster with measurable per-task gains exists; the "
                   "write-side stiff/flat carry cell is disclosed ABSENT and the law row is VOID "
                   "(spec §3.2/§9.4). mix-224 remains a candidate write source for a successor "
                   "once a stiff/flat swap-shell port + range guard are verified.",
    }


# ===========================================================================
# Main.
# ===========================================================================
def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")     # reference_hf_xet_wedge
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--losses", default="ppl,vqa", help="operator-pass losses (spec: both)")
    ap.add_argument("--n-op-ppl", type=int, default=N_OP_PPL_X)
    ap.add_argument("--n-op-vqa", type=int, default=N_OP_VQA_X)
    ap.add_argument("--n-held", type=int, default=N_OP_HELD_X)
    ap.add_argument("--n-ppl-seq", type=int, default=60)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    losses = [s.strip() for s in a.losses.split(",") if s.strip()]
    assert losses and set(losses) <= {"ppl", "vqa"}, f"bad --losses {a.losses}"

    from infra.pg.diff_harvest import hf_online_setup
    hf_online_setup()                                    # BEFORE transformers/datasets (pg rule)
    import torch

    from infra.aws_pg.jobs import _handle_shared as HS
    from infra.aws_pg.jobs import _specter_shared as SS
    from infra.pg import atlas_core as AC
    from infra.pg import handle_core as HC
    from infra.pg import specter_core as SC

    # Freeze-or-refuse (HANDLE's own tag + spec sha256). This arm is FULLY INDEPENDENT of the
    # PG1 arms (spec §9.4) — its own freeze entry, never blocks them.
    freeze = HS.assert_frozen("x")
    HS.install_pg()
    dev = "cuda"
    assert torch.cuda.is_available(), "no CUDA — Arm X refuses to run"

    rep = {"object": "handle_x_v1", "freeze": freeze, "model": PG2_REPO,
           "firewall": "verdicts-only; every PG2 threshold PG2-self-calibrated or architectural; "
                       "pg1 field is a categorical LABEL from frozen PG1 result docs, used ONLY in "
                       "the final pg1==pg2 equality; no LATLOC/LATABLATE deletion contrasts "
                       "(cross-lineage Gemma-2 firewall).",
           "pg1_labels": {k: {"label": v[0], "provenance": v[1]} for k, v in PG1_LABELS.items()},
           "legs": {}}
    tm = HS.StageTimer(rep)

    def _w():
        (out / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    _w()

    wd = "/tmp/handle_x"
    pathlib.Path(wd).mkdir(parents=True, exist_ok=True)

    # ---- GATE-X: anchors FIRST. Any leg whose PG2 anchor fails ⇒ honest VOID row. --------------
    with tm.stage("gate_x_load"):
        from huggingface_hub import HfApi
        sha = HfApi().model_info(PG2_REPO).sha
        model, proc, layers, arch = load_pg2(device=dev, sha=sha)
        d = arch["hidden_size"]
        depths = three_depths(arch["num_hidden_layers"])
        rep["model_sha"] = sha
        rep["pg2_arch"] = arch
        rep["depths"] = depths
        rep["embedding_output_site"] = depths[0]
    _w()

    # ppl anchor on PG2 — its OWN reference (NEVER compared to PG1's 22.43). VOID-all if it fails.
    with tm.stage("gate_x_ppl_anchor"):
        base = HS.safe_ppl_gate(model, proc, dev, n_seq=a.n_ppl_seq)
        base_ppl = base["ppl"]
        rep["base_ppl_anchor"] = {"ppl": base_ppl, "mean_nll": base["mean_nll"],
                                  "saturated": base["saturated"], "n_tokens": base["n_tokens"]}
        anchor_ok = bool(torch.isfinite(torch.tensor(base["mean_nll"])) and not base["saturated"])
        rep["anchor_ok"] = anchor_ok
        assert anchor_ok, "PG2 ppl anchor non-finite or saturated at baseline — Gate-X halt"
    _w()

    # operator batch A/B (ppl) — B=1 forwards, manifests content-hashed (spec §4.1 reuse).
    with tm.stage("gate_x_items"):
        wins_a = SS.wikitext_windows(proc, a.n_op_ppl, skip=0)
        wins_b = SS.wikitext_windows(proc, a.n_held, skip=a.n_op_ppl)
        rep["manifests"] = {"ppl_A": SS.batch_manifest([w["hash"] for w in wins_a]),
                            "ppl_B": SS.batch_manifest([w["hash"] for w in wins_b])}
    _w()

    # Gate-X finite-difference WIRING check at the embedding-output site (architectural tolerance
    # FD_REL_TOL — model-independent; certifies the jvp/vjp operator path on PG2). Operator legs
    # (B/C/D) VOID if it fails; the damage leg (A) is operator-free and still runs.
    L_e = depths[0]
    with tm.stage("gate_x_fd"):
        inst_e, hold_e = SC.make_residual_injector(layers, L_e)
        probe_items = [SS.build_ppl_item(model, proc, dev, w, inst_e, hold_e) for w in wins_a[:2]]
        rms_e = site_rms(layers, L_e, probe_items[0], d, dev)
        eps_e = EPS_PROBE_FRAC * rms_e
        gen = torch.Generator(device="cpu").manual_seed(17)
        v = torch.randn(d, generator=gen).to(dev)
        v = v / v.norm() * eps_e
        c = SC.env_coeffs("dc", probe_items[0]["T"], device=dev)
        delta = c.unsqueeze(1) * v.unsqueeze(0)
        q, q_fd, rel = SC.fd_directional_check(probe_items[0], delta, path="func")
        operator_ok = bool(rel <= FD_REL_TOL)
        rep["fd_wiring"] = {"q": q, "q_fd": q_fd, "rel_err": rel, "tol": FD_REL_TOL,
                            "operator_ok": operator_ok, "site_rms_L%d" % L_e: rms_e}
    _w()

    # =======================================================================================
    # LEG A — two-regime energy law ACROSS LEVELS (behavioural damage cells; operator-free).
    #   coherent (one shared direction) vs iid (fresh per token), matched per-token energy
    #   eps = TR_EPS_FRAC·site_rms, at each of the 3 depths, N_SEED_TR seeds each. The label is
    #   self-calibrated on PG2's OWN seed bands (the firewall). ~= (2 field types × 3 depths ×
    #   3 seeds) + baselines ≈ 20-cell battery.
    # =======================================================================================
    from infra.pg import bispec_core as BC
    with tm.stage("legA_two_regime"):
        levelA = []
        for L in depths:
            item0 = SS.build_ppl_item(model, proc, dev, wins_a[0],
                                      *SC.make_residual_injector(layers, L))
            rms_L = site_rms(layers, L, item0, d, dev)
            eps = TR_EPS_FRAC * rms_L
            coh, wht, sat_c, sat_w = [], [], [], []
            for s in range(N_SEED_TR):
                gseed = int(hashlib.sha1(f"handle_x|coh|{L}|{s}".encode()).hexdigest()[:8], 16)
                g = torch.Generator(device="cpu").manual_seed(gseed)
                u = torch.randn(d, generator=g)
                u = u / u.norm()
                with BC.hook_at(layers, L, coherent_hook(u, eps)):
                    pg = HS.safe_ppl_gate(model, proc, dev, n_seq=a.n_ppl_seq)
                coh.append(HS.safe_log1p_dppl(pg["mean_nll"], base_ppl)); sat_c.append(pg["saturated"])
                wseed = int(hashlib.sha1(f"handle_x|iid|{L}|{s}".encode()).hexdigest()[:8], 16)
                with BC.hook_at(layers, L, white_hook(wseed, eps)):
                    pw = HS.safe_ppl_gate(model, proc, dev, n_seq=a.n_ppl_seq)
                wht.append(HS.safe_log1p_dppl(pw["mean_nll"], base_ppl)); sat_w.append(pw["saturated"])
            both_sat = all(sat_c) and all(sat_w)
            levelA.append({"L": L, "site_rms": rms_L, "eps_abs": eps, "coherent": coh,
                           "white": wht, "coherent_saturated": sat_c, "white_saturated": sat_w,
                           "both_saturated": both_sat})
            print(f"[handle-x A] L{L}: coherent {[round(x,3) for x in coh]} "
                  f"iid {[round(x,3) for x in wht]}", flush=True)
        labelA, evA = label_two_regime(levelA)
        rep["legs"]["two_regime_energy"] = {
            "pg2_label": labelA, "evidence": evA, "levels": levelA, "void": labelA == "VOID",
            "self_calibration": "coherent vs iid seed bands computed on PG2; disjoint-band test; "
                                "no PG1 number used."}
    _w()

    # =======================================================================================
    # OPERATOR PASS (SPECTER, both losses) — feeds LEG B (ordering) and LEG D (spike census).
    # If the Gate-X FD wiring failed, all operator legs VOID honestly.
    # =======================================================================================
    op = {}                                    # {(depth, mode, loss): {res_a1,res_a2,n_stable,...}}
    if operator_ok:
        # ---- per-depth ppl items (batch A split A1/A2 + held-out B). vqa built once at L_e. ----
        with tm.stage("operator_items"):
            vqa_task = None
            vqa_rows = None
            if "vqa" in losses:
                from infra.pg import inherit_pg1 as IP
                vqa_task, _coco = IP.pg1_tasks()
                # A (n_op_vqa) + a DISJOINT held-out B (n_held) — B must not overlap A.
                vqa_rows, _h = IP.load_items(vqa_task, a.n_op_vqa + a.n_held)
        _w()

        def op_pass(L, mode, loss):
            """One (depth, mode, loss) operator estimate: A1/A2 Lanczos + held-out stable-spike
            count. Reuses SPECTER machinery verbatim on PG2. ppl uses wikitext items; vqa uses
            teacher-forced items (built at L_e only, per the spec's embedding-output operator)."""
            inst, hold = SC.make_residual_injector(layers, L)
            if loss == "ppl":
                A = [SS.build_ppl_item(model, proc, dev, w, inst, hold) for w in wins_a]
                B = [SS.build_ppl_item(model, proc, dev, w, inst, hold) for w in wins_b]
            else:
                A = [SS.build_vqa_item(model, proc, dev, vqa_rows[i], vqa_task, inst, hold)
                     for i in range(a.n_op_vqa)]
                B = [SS.build_vqa_item(model, proc, dev, vqa_rows[i], vqa_task, inst, hold)
                     for i in range(a.n_op_vqa, a.n_op_vqa + a.n_held)]
            rms_L = site_rms(layers, L, A[0], d, dev)
            eps_probe = EPS_PROBE_FRAC * rms_L
            A1, A2 = A[:len(A) // 2], A[len(A) // 2:]
            ss = WHITE_SIGN_SEED if mode == "white" else None
            r1 = lanczos_estimate(A1, mode, eps_probe, d, dev, ss_seed=ss)
            r2 = lanczos_estimate(A2, mode, eps_probe, d, dev, ss_seed=ss)
            n_stable, spikes = count_stable_spikes(r1, r2, B, mode, eps_probe, dev, ss_seed=ss)
            rec = {"lambda1_a1": float(r1["evals"][0]), "lambda1_a2": float(r2["evals"][0]),
                   "converged": bool(r1["converged"] and r2["converged"]),
                   "n_stable": int(n_stable), "site_rms": rms_L,
                   "top4_a1": [float(x) for x in r1["evals"][:4]]}
            print(f"[handle-x op] L{L}/{mode}/{loss}: lam1={rec['lambda1_a1']:.3e} "
                  f"n_stable={n_stable} conv={rec['converged']}", flush=True)
            return rec, r1, r2

        # LEG D: mid-stack spike depletion — dc-ppl at all 3 depths.
        with tm.stage("legD_spike_census"):
            spike_by_depth = {}
            depth_recs = {}
            for L in depths:
                rec, _r1, _r2 = op_pass(L, "dc", "ppl")
                depth_recs[L] = rec
                spike_by_depth[L] = rec["n_stable"] if rec["converged"] else None
                op[(L, "dc", "ppl")] = rec
            rep["legs"]["midstack_spike_depletion"] = _label_spike_depletion(depths, spike_by_depth,
                                                                             depth_recs)
        _w()

        # LEG B: within-level operator ordering — coherent (dc) vs incoherent (white), at the
        # embedding-output site, both losses. Label from ppl (primary); vqa banked collateral
        # (SPECTER found the vqa operator spike-free = H_field).
        with tm.stage("legB_operator_ordering"):
            order = {}
            for loss in losses:
                dc = op.get((L_e, "dc", loss)) or op_pass(L_e, "dc", loss)[0]
                op[(L_e, "dc", loss)] = dc
                wh, _r1, _r2 = op_pass(L_e, "white", loss)
                op[(L_e, "white", loss)] = wh
                order[loss] = {"dc_n_stable": dc["n_stable"], "white_n_stable": wh["n_stable"],
                               "dc_lambda1": dc["lambda1_a1"], "white_lambda1": wh["lambda1_a1"],
                               "dc_converged": dc["converged"], "white_converged": wh["converged"]}
            rep["legs"]["operator_ordering"] = _label_operator_ordering(order, primary="ppl")
        _w()

        # LEG C: kernel theorems — the radial gauge + the counter-rotated post-RoPE-K coherent
        # slice, both at the embedding-output site, self-calibrated against PG2's OWN Haar bulk.
        with tm.stage("legC_kernel_theorems"):
            rep["legs"]["kernel_theorems"] = kernel_theorems(model, proc, layers, L_e, d, arch,
                                                             wins_a[:min(len(wins_a), 8)], dev)
        _w()
    else:
        # honest VOID rows for the operator legs (Gate-X wiring did not certify on PG2).
        void_reading = ("Gate-X finite-difference operator wiring did not certify on PG2 "
                        f"(rel_err {rep['fd_wiring']['rel_err']:.2e} > {FD_REL_TOL}); the "
                        "operator legs are VOID (honest instrument-scoping row).")
        for law in ("midstack_spike_depletion", "operator_ordering", "kernel_theorems"):
            rep["legs"][law] = {"pg2_label": None, "void": True, "reading": void_reading}
        _w()

    # =======================================================================================
    # LEG E (bonus) — write-side stiff/flat: inventory + honest VOID (no PG2 per-task FT roster).
    # =======================================================================================
    with tm.stage("legE_writeside"):
        inv = writeside_inventory()
        rep["legs"]["stiff_carries_writeside"] = {"pg2_label": None, "void": inv["void"],
                                                  "inventory": inv, "reading": inv["reading"]}
    _w()

    # =======================================================================================
    # FEED adjudicate_rx (NOT redefined) — the per-law replication scoreboard. The pg1 field is
    # the categorical LABEL only; pg2 is the PG2-self-calibrated label; void short-circuits.
    # =======================================================================================
    law_verdicts = {}
    for law, (pg1_label, _prov) in PG1_LABELS.items():
        leg = rep["legs"].get(law, {"void": True, "pg2_label": None})
        law_verdicts[law] = {"pg1": pg1_label, "pg2": leg.get("pg2_label"),
                             "void": bool(leg.get("void", False))}
    rep["law_verdicts"] = law_verdicts
    rep["rx"] = HC.adjudicate_rx(law_verdicts)

    HS.assert_gpu_seconds(rep)
    rep["green"] = True                              # last statement (status flags go last)
    _w()
    print("HANDLE_X_OK", json.dumps({"per_law": rep["rx"]["per_law"],
                                     "n_lands_elsewhere": rep["rx"]["n_lands_elsewhere"]}))


# ===========================================================================
# Leg labellers (self-calibrated; each names a VOID branch and reachable alternatives).
# ===========================================================================
def _label_spike_depletion(depths, spike_by_depth, depth_recs):
    """LEG D label. `spike_by_depth[L]` = stable-spike count (None if non-converged). Mid-depleted
    iff the MID depth carries strictly fewer stable spikes than at least one END while an end has
    ≥1 (spikes live at the stack's ends). Self-calibrated: spike stability is intrinsic to PG2's
    operator (split-half overlap + held-out Rayleigh). VOID if the mid or both ends non-converged."""
    Le, Lm, Ll = depths
    if spike_by_depth[Lm] is None or (spike_by_depth[Le] is None and spike_by_depth[Ll] is None):
        return {"pg2_label": None, "void": True, "counts": spike_by_depth,
                "reading": "operator non-converged at the mid or both end depths — VOID"}
    mid = spike_by_depth[Lm]
    ends = [spike_by_depth[Le], spike_by_depth[Ll]]
    ends_ok = [e for e in ends if e is not None]
    max_end = max(ends_ok) if ends_ok else 0
    if max_end >= 1 and mid < max_end:
        label = "H_mid-depleted"
    elif max_end == 0 and mid == 0:
        label = "H_no-spikes"
    elif mid >= max_end and mid >= 1:
        label = "H_uniform"           # spikes not depleted mid-stack
    else:
        label = "H_flat-ends"          # ends flat, mid carries — the inverse pattern
    return {"pg2_label": label, "void": False, "counts": spike_by_depth,
            "detail": {str(L): depth_recs[L] for L in depths},
            "self_calibration": "split-half overlap + held-out Rayleigh band on PG2's own "
                                "operator; spatial pattern only; no PG1 number.",
            "reading": f"stable-spike counts by depth {spike_by_depth}; label {label}."}


def _label_operator_ordering(order, primary="ppl"):
    """LEG B label. Coherent-ordered iff the coherent (dc) operator carries ≥1 stable spike AND
    strictly MORE than the incoherent (white) operator at the embedding-output site (both on
    PG2's own split-half-stable operator — the firewall). Inverted / flat are reachable. VOID if
    the primary loss non-converged."""
    o = order.get(primary)
    if o is None or not (o["dc_converged"] and o["white_converged"]):
        return {"pg2_label": None, "void": True, "orders": order,
                "reading": f"primary-loss ({primary}) operator non-converged — VOID"}
    dc, wh = o["dc_n_stable"], o["white_n_stable"]
    if dc >= 1 and dc > wh:
        label = "coherent_ordered"
    elif wh >= 1 and wh > dc:
        label = "incoherent_ordered"
    else:
        label = "flat_ordering"        # neither mode leads (both 0, or tied)
    return {"pg2_label": label, "void": False, "orders": order, "primary_loss": primary,
            "self_calibration": "dc vs white stable-spike counts on PG2's own operator; "
                                "split-half stability intrinsic; no PG1 number.",
            "reading": f"[{primary}] dc n_stable={dc} vs white n_stable={wh}; label {label}."}


def kernel_theorems(model, proc, layers, L_e, d, arch, wins, dev):
    """LEG C — the exact-architecture kernel theorems on PG2, self-calibrated vs PG2's OWN Haar
    bulk. Two checks at the embedding-output site:

      (1) RADIAL GAUGE (RMSNorm annihilates x̂): radial residual field δ_t = eps·x̂_t vs a Haar
          tangential bulk. `adjudicate_ro2_radial` — thresholds (0.05 / 0.25) are ARCHITECTURAL
          (the RMSNorm Jacobian kills x̂ exactly), not PG1 numbers.
      (2) KEY GAUGE (a coherent post-RoPE-K shift moves no attention pattern): the counter-rotated
          post-RoPE-K coherent slice vs a Haar-dc bulk at k_proj, replicated across GQA kv-heads.
          On Gemma-2 this theorem is the a-priori BREAK-SUSPECT: attn_logit_softcapping applies
          tanh to the logits, and a per-query-constant key shift does NOT commute with tanh — so
          a large ratio here is a GENUINE scope boundary (lands-elsewhere), NOT a wiring halt.
          Hence we map the ratio to a LABEL and do NOT fail-loud on PG2 (on PG1 the same reading
          is a halt because the theorem is exact there — the firewall-aware interpretation split).

    Bulk references are measured on PG2's own operator ⇒ every threshold is architectural or
    PG2-self-calibrated. Label 'H_kernels-hold' iff BOTH land where the theorems require."""
    import torch

    from infra.aws_pg.jobs import _specter_shared as SS
    from infra.pg import atlas_core as AC
    from infra.pg import specter_core as SC
    from infra.pg.inherit_core import _split_hidden

    # ---- (1) radial gauge at the residual site ----
    inst, hold = SC.make_residual_injector(layers, L_e)
    A = [SS.build_ppl_item(model, proc, dev, w, inst, hold) for w in wins]
    rms_L = site_rms(layers, L_e, A[0], d, dev)
    eps = EPS_PROBE_FRAC * rms_L
    # capture the clean residual per item (zeroed delta) → per-token x̂ radial fields. On the
    # FIRST item also capture the k_proj OUTPUT (for the key-gauge conditioning scale) — done in
    # the SAME residual-injector forward so the holder width stays correct (d), never the wrong
    # k_proj width.
    xcache = {}
    kcap = {}

    def _cap(i):
        def hook(_m, args, kwargs):
            hs, _rb = _split_hidden(args, kwargs)
            xcache[i] = hs[0].detach().float()
        return hook

    def _kcap(_m, _a, o):
        kcap["o"] = o.detach().float()
    for i, itx in enumerate(A):
        h = layers[L_e].register_forward_pre_hook(_cap(i), with_kwargs=True)
        hk = layers[L_e].self_attn.k_proj.register_forward_hook(_kcap) if i == 0 else None
        with torch.no_grad():
            SS.clean_forward(itx, d, dev)
        h.remove()
        if hk is not None:
            hk.remove()
    rad_fields = [eps * xcache[i] / xcache[i].norm(dim=-1, keepdim=True).clamp_min(1e-12)
                  for i in range(len(A))]
    q_rad = SC.field_quadform(A, rad_fields) / (eps ** 2)
    gen = torch.Generator(device="cpu").manual_seed(510)
    q_tang = []
    for _s in range(N_BULK_DRAWS):
        g = torch.randn(d, generator=gen)
        u = (g / g.norm()).to(dev)
        tf = []
        for i in range(len(A)):
            x = xcache[i]
            xh = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            t = u.unsqueeze(0) - (xh @ u).unsqueeze(1) * xh          # project off x̂ (tangential)
            tf.append(eps * t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        q_tang.append(SC.field_quadform(A, tf) / (eps ** 2))
    bulk_tang = sum(q_tang) / len(q_tang)
    radial = dict(SC.adjudicate_ro2_radial(mean_rayleigh=q_rad, bulk_mean=bulk_tang),
                  q_radial=q_rad, bulk_tangential=bulk_tang)

    # ---- (2) key gauge (post-RoPE coherent K slice) at k_proj, GQA-aware ----
    hd = arch["head_dim"]
    n_kv = arch["num_key_value_heads"]
    theta = arch["rope_theta"]
    inst_k, hold_k = SC.make_proj_injector(layers[L_e], "k_proj")
    items_k = [SS.build_ppl_item(model, proc, dev, w, inst_k, hold_k) for w in wins]
    # k_proj-output rms (captured above on the residual-injector forward) → the coherent
    # conditioning scale (cancels in the linear form).
    kproj_width = int(kcap["o"].shape[-1])
    assert kproj_width == n_kv * hd, f"k_proj width {kproj_width} != n_kv*head_dim {n_kv*hd}"
    crms = float(kcap["o"].pow(2).mean().sqrt())
    epsk = 0.05 * crms * (hd ** 0.5)
    gk = torch.Generator(device="cpu").manual_seed(520)
    q_key, q_bulk = [], []
    for _s in range(N_BULK_DRAWS // 2):
        g = torch.randn(hd, generator=gk, dtype=torch.float64)
        u = g / g.norm()
        # post-RoPE coherent shift on ONE head, replicated across all GQA kv-heads (matched energy).
        fn = AC.delta_multihead(AC.delta_postrope_coherent(u * epsk, base=theta), n_kv, hd)
        fields = [fn(torch.arange(itk["T"]), dev) for itk in items_k]
        q_key.append(SC.field_quadform(items_k, fields) / (epsk ** 2))
        gb = torch.randn(kproj_width, generator=gk, dtype=torch.float64)
        ub = (gb / gb.norm()) * epsk
        fb = [ub.float().to(dev).unsqueeze(0).expand(itk["T"], kproj_width).contiguous()
              for itk in items_k]
        q_bulk.append(SC.field_quadform(items_k, fb) / (epsk ** 2))
    mean_key = sum(q_key) / len(q_key)
    mean_bulk = sum(q_bulk) / len(q_bulk)
    r_key = mean_key / mean_bulk if mean_bulk > 0 else float("inf")
    # Firewall-aware mapping: architectural tolerances (theorem is exact ⇒ ~0), NO fail-loud on
    # PG2 (a break is a scope boundary, not a wiring bug).
    if r_key <= 1e-3:
        key_label = "theorem-verified"
    elif r_key < 0.1:
        key_label = "measured-leak"
    else:
        key_label = "theorem-breaks"
    key = {"ratio": r_key, "mean_key": mean_key, "mean_bulk": mean_bulk, "label": key_label,
           "note": ("attn_logit_softcapping=%s — the a-priori theorem-breaker on Gemma-2"
                    % arch["attn_logit_softcapping"])}

    kernels_hold = (radial["verdict"] in ("H_gauge-confirmed", "H_skip-share-measured")
                    and key_label in ("theorem-verified", "measured-leak"))
    label = "H_kernels-hold" if kernels_hold else "H_kernels-break"
    return {"pg2_label": label, "void": False, "radial": radial, "key_coherent": key,
            "self_calibration": "radial/key Rayleigh both normalised by PG2's own Haar bulk; "
                                "thresholds are architectural (RMSNorm/RoPE exactness), never "
                                "PG1 numbers.",
            "reading": f"radial={radial['verdict']} (ratio {radial['ratio']:.3g}); "
                       f"key={key_label} (ratio {r_key:.3g}); label {label}."}


if __name__ == "__main__":
    main()
