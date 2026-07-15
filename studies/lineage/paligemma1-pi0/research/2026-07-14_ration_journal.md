# RATION — execution journal

Live lab journal for RATION (`2026-07-14_ration_spec.md`). Append at every milestone
(`feedback_dispositional_journals`). Predictions logged **before** unblinding (§11).

---

## 2026-07-14 · Grounding + pre-freeze amendments (§0.5-style)

Worktree `science/ration` off `science/conflux` (richest `infra/pg/` + parent result docs).
`.pgvenv` symlinked; `pg ps` clean ($0 idle); S3 artifacts confirmed present:
`carry_scope/out/carry_q_bank.pt` (16.8 MB), `specter_o/out/{operator,library}_bank.pt`,
`specter_o_l8l14/out/operator_bank.pt`.

Two grounding sweeps (parent result docs + reuse-surface signatures) surfaced **three real
instrument defects** in the spec's reuse ledger. Each is resolved here as a **pre-freeze
amendment**, decided + documented + executed (`feedback_autonomous_research_specs`); none is a
question for the user. The amendments preserve the estimand exactly — they fix *which verified
surface* realises it.

### A-RATION-1 (intervention layer) — primary = **L0**, layer-sweep = labelled transfer arm
The susceptibility operator Q is banked **only at L0** (`carry_q_bank.pt`, `metric_key="L0/dc/ppl"`;
CONFLUX `conflux_result.md:85,116` — *"only L0 Q is banked", "no cross-layer Q is banked"*). Its
top eigenstructure is **layer-specific** (SPECTER R5: L0 spikes are new structure not recurring at
L8/L14; `specter_result.md:62-68`). The existing loader `load_completion_env` hardwires
`sigma_basis_L0`, so a *matched* Q at L8/L14 is not readily materialisable.
→ **The MDE contrast (susceptibility vs sink-aware variance) runs at L0**, the one layer where Q is
the matched, validated object (also the strongest per-layer write-excess site, CONFLUX R8
`conflux_result.md:81-86`). **Arm L (18-layer sweep)** is re-scoped to a *labelled transfer arm*:
the L0-Q basis is applied at every layer to ask **where the L0 map retains leverage** — reported as
transfer, never as a per-layer matched operator. This removes a basis-mismatch confound from the
headline while keeping the sweep's scientific content.

### A-RATION-2 (behavior instrument) — primary readout = **wired PG1 VQA harness**, not `run_ai2d_eval`
`eval_p1.run_ai2d_eval` is **unusable** for RATION: it self-loads **PaliGemma-2-mix-224 with SDPA**
(`eval_p1.py:98-104`), takes **no hook**, and returns **aggregate only** (no per-item, no item-ids).
That violates the PG1 firewall, uses the wrong-forward SDPA (`reference_paligemma_sdpa_wrong_forward`),
and cannot be injected or paired. The "≈74.7 AI2D" pointer is **absent from every parent doc** (the
only "74.7" in the corpus is an unrelated re-learning figure, `lit_registry.md:248`).
→ The multimodal behavior readout is the **wired PG1 VQA harness** actually used by CARRY —
`inherit_pg1.pg1_tasks()["vqav2"]` + `load_items` + `eval_pg1(..., ctx=install())`, which is
**PG1-eager, hookable, per-item 0/1 exact-match, paired by content hash** (base VQAv2 through this
harness ≈ **0.846**, n=800 — `carry_result.md:45`, ample range). The secondary readout is wikitext
ppl (`safe_ppl_gate`/`clean_text_perplexity`, per-window), which is **modality-matched to the
ppl-mode Q**. Estimand unchanged (a real multimodal VQA accuracy, item-paired, on frozen PG1 through
the injection hook).
**Co-primary framing:** because Q is ppl-mode, the **ppl leg is the modality-matched prescription
test** (guaranteed range, base_ppl 22.42583 eager) and the **VQA leg is the transfer/practical test**.
Both are pre-registered with equal rigor; each gets its own b̄* via its own range guard; VQA VOIDs
gracefully if base pt-224 shows no VQA range. The headline verdict is stated per readout.

### A-RATION-3 (estimator) — item-paired bootstrap, not `bootstrap_S_ci`
`battery_tasks.bootstrap_S_ci` bootstraps an **unpaired 3-arm normalized** `S=(cfg−floor)/(ceil−floor)`
— not the item-paired difference the estimand (§2/§7) specifies. → E is a **paired-item bootstrap**
(resample items once, recompute both policies' per-item damage, difference), seed 1337, two-sided CI
(`carry_core.paired_gain` family — the lineage's paired estimator). Matches §7 verbatim.

### A-RATION-4 (Q object identity + no-circularity note)
Susceptibility `(R,w) = (evecs, evals)` read **directly** from `carry_q_bank.pt` (L0, ppl-mode,
k_stiff=679) — the dense materialised completion operator (ρ=0.927), **not** the K-FAC weight-space
`Q(ΔW)` that failed (ρ=0.103; `specter_result.md:118-121`). The intervention **rotates** activations
into the Q eigenbasis (full-rank orthonormal R) and quantises per-coordinate — it is **not a
projection** (no rank reduction) and the readout is independent behavior, so the CONFLUX R9
Q-projection circularity (`conflux_result.md:88-92`) does **not** apply. `MASSIVE_COORDS =
{738,674,604,2015}` (`carry_result.md:47`; re-detected on discovery).

### Fixed design constants (frozen at freeze, listed for the D-suite)
- Quantiser range per coordinate in basis R: `center ± K_SIGMA·std`, `K_SIGMA=4`, derived from banked
  `(mean_x, C_x)` at L0. Uniform mid-tread, `2^b` levels; `b=0 → 1 level = center`.
- Water-fill: `b_i = clip(round(b̄ + ½·log₂(w_i/geomean(w))), 0, b_max)`, renormalised to hold b̄
  (integer renorm by greedy ±1 on the largest fractional residuals).
- Sink-aware variance: Σ_x eigenbasis; eigendirections carrying the sink (Σ over sink coords of
  u_j[c]² ≥ 0.5) pinned to b_max on discovery; rest water-filled by σ² to hold b̄.
- Budget grid `b̄ ∈ {2,3,4,6,8}`, `b_max=16` (spec §3).
- Discovery/confirmation: 50/50 by content-hash (the `carry_split` salt, re-salted `ration|`).

**Reuse verified (file:line, grepped not transcribed):** `inherit_pg1.load_pg1` /
`decoder_layers` / `eval_pg1` / `pg1_tasks` / `load_items` (`inherit_pg1.py:35,47,141,150,177`),
`inherit_core._split_hidden` (`inherit_core.py:70`), `_specter_shared.{build_ppl_item,build_vqa_item,
safe_ppl_gate,wikitext_windows,clean_forward}`, `carry_core.{materialize_q,stiff_split,paired_gain}`,
`_carry_shared.load_q_bank`, `_regrain_shared.{fetch,pinned_pg1_sha,effect_from,effect_se}`,
`specter_core.range_guard`, `bispec_core.saturation_guard`. NEW: `ration_core.py` only.
