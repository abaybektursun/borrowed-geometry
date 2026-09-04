# invariant_core-FUNC — is the universally-untouched q/k input subspace LIVE or INERT?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Pre-registration (confirmatory).** Upgrades the discovery-grade journal
`2026-06-14_invariant_core_func_journal.md` to a frozen contract. Status: **FROZEN** — the three
§13 code amendments have landed and the weight-free dry-run (§9.1, 11 tests in
`infra/aws_pg/tests/test_invariant_core_func.py`) is green. Substrate-reuse verified at `5fe0924`.

## 0. Status + provenance
- Worktree `../ntm-frozen-gemma-invfunc`, branch `science/invariant-core-func`, substrate freeze SHA `5fe0924`.
- Instrument: `infra/aws_pg/jobs/invariant_core_func.py` (+ amendments, §13). Launcher: AWS `pg` (no Modal credits).
- Parents: `invariant_core` (the discovery — untouched q/k subspace, q_proj 18/18 layers beyond a
  matched-random rotation null, z up to −1850; `2026-06-13_invariant_core_journal.md`); `invariant_core-TRIV`
  (it is a q/k-shared mildly-low-σ band, σ̄ratio 0.65–0.91, not dead-weight).
- **Provenance rule:** every number recomputed from `invariant_core_func.json` at analysis time; nothing
  quoted from prose. Preflight anchor (native blank-image MMLU ≈ 25.49, chance) cited from
  `studies/lineage/paligemma1-pi0/results/xgen/controls.json @ d8caace`; **re-verified at run, not transcribed.**
- Firewall: this is PaliGemma-1 / Gemma-1 (18-layer). No numeric transport to/from Gemma-2 / PaliGemma-2.

## 1. Question + hypotheses
`invariant_core` is **geometry only**: it shows *where* no fine-tune writes, not whether that subspace
*does* anything. The program's named failure mode is the elegant geometric object that turns out
behaviorally empty (the rank-≈10² "storage constant", the "point of no return"). This experiment
adjudicates whether `invariant_core` is the next one.

*Decision the result informs:* do we treat the untouched q/k input subspace as a **functional preserved
invariant** (cite it, build on it) or **retire it as a gradient-starvation artifact**?

| ID | hypothesis | killed by |
|---|---|---|
| **H_LIVE** | the band carries real activation **and** removing it costs LM competence MORE than matched-random and base-bottom-σ subspaces of the same size | ACT energy ≤ null **or** ablation ppl-rise not separated from BOTH nulls |
| **H_INERT** (boring/null) | the band is gradient-starved in data space — little activation flows there, so it is untouched by construction and behaviorally silent | ACT energy ≫ null **and** ablation hurts ≥1.5× more than both nulls |
| **H_instrument-floor** (the trap) | ablating *any* k-subspace at this k barely moves ppl → the readout has no dynamic range → both verdicts uninterpretable | the **positive control** (top-σ ablation, §5) produces a large ppl-rise, establishing dynamic range |

## 2. Estimand (ICH E9 + instrument)
- **Population:** the native `google/paligemma-3b-pt-224` LM decoder in its in-distribution multimodal
  forward (uniform-gray 224 image present), scored on wikitext-2-raw test windows (general next-token
  competence) and MMLU-all (sanity floor).
- **Contrast (treatment):** input-subspace ablation `x' = x − QQᵀx` applied to q_proj **and** k_proj of
  every decoder layer, with `Q` ∈ {U_unt, matched-random, base-bottom-σ, **top-σ (positive control)**, none},
  swept over k ∈ {8, 32, 128}.
- **Variable (per arm):** blank-image wikitext-2 per-token cross-entropy → **perplexity** (graded, the
  decisive readout — has dynamic range on the native base); blank-image MMLU % (sanity floor only — at
  chance on native pt-224, **cannot** carry the contrast).
- **Intercurrent events:** preflight failure (native MMLU off cached chance, or projector non-idempotent) →
  abort, no contrast. ACT gate INERT → stop at INERT, no ablation (pre-specified).
- **Summary measure:** Δppl(arm) = ppl(arm) − ppl(none); the headline statistic is the **paired contrast**
  Δppl(U_unt) − Δppl(random) and Δppl(U_unt) − Δppl(bottom-σ) at the largest k, each with a 95% paired
  bootstrap CI.
- **Instrument identity:** `_InputProject` (q+k forward-pre-hook, complement projection); capability via
  `text_eval.mmlu_blankimg` + `_ppl_blankimg` (self-aligned text tail, no decode round-trip); per-arm
  pairing key = the **wikitext window set** (identical windows scored under every arm → paired bootstrap).

**Scope (load-bearing limit, stated up front):** the functional claim is about the model's **general LM
competence (perplexity)**, *not* about the specific MMLU knowledge that is deleted downstream (that
capability is at chance on native pt-224 — no dynamic range). "LIVE" would mean the untouched subspace is
load-bearing for next-token competence. The further reading — that it is the read-substrate latent
capabilities are elicited *from* (consistent-with Quantifying Elicitation's attention-efficiency, Fig 8) —
is a **downstream hypothesis, not measured here.**

## 3. Design — the Minimum Decisive Experiment
**The MDE is the ACT energy gate alone.** If the untouched band holds ≤ `ACT_LIVE_RATIO`× the
matched-random activation energy at every k, it is gradient-starved → **INERT**, settled with one forward
pass over a few hundred prompts and no ablation. The ablation contrast (with its controls) is the
corroboration that the LIVE branch requires. Everything beyond the ACT gate exists to make a LIVE verdict
defensible; the cheapest decisive observation is the energy read.

## 4. Data
- **U_unt** built from the q_proj consensus Gram over the **full N5c cloud** (all `google/paligemma-3b-ft-*-224`,
  ~24 fine-tunes; SHAs pinned in `invariant_core_func.json`), bottom-k eigvecs per layer. Verbatim reuse of
  `invariant_core`'s load/diff path.
- **Capability:** `cais/mmlu` (all), and `Salesforce/wikitext` wikitext-2-raw test. Content-hash + window
  count logged. n_act = 400 MMLU prompts (energy read); n_ppl_seq ≥ 120 windows of 512 tokens (ppl).
- **Forward parity:** identical blank-image gray=128 multimodal forward across every arm and the baseline.

## 5. Controls (each gates a specific claim)
- **Positive (NEW — §13):** ablate the **top-k largest-σ** right-singular directions of the base q_proj
  (the most-used input directions). Must produce a large ppl-rise → proves the ablation readout has dynamic
  range at this k. **Gates interpretability of any null result.** If top-σ ablation does not clear the
  random-null band, the contrast at that k is **VOID** (instrument floor, not INERT).
- **Null #1 — matched-random:** k random orthonormal input directions, reported as a **band over ≥3 draws**
  (NEW — §13; the as-authored single draw is upgraded). Controls for "removing k dims of this scale."
- **Null #2 — base-bottom-σ:** the base's barely-used input directions — controls for "removing
  *low-σ* dims" specifically (U_unt is a mildly-low-σ band, so bottom-σ is the sharper null than random).
- **Shuffle/structure:** the ACT gate's `k/n` analytic expectation for a random subspace is the
  no-structure reference for the energy read.
- **Seed stability:** random arms over ≥3 seeds; verdict must be seed-stable (instability = non-result).

## 6. Metrics + frozen decision rules
Frozen on synthetic/control data **before** the live contrast (calibrated offline, §9):
- **ACT gate:** `ACT_LIVE_RATIO = 2.0`. Proceed to ablation iff mean(U_unt/random energy ratio) ≥ 2.0 at
  some k; else **INERT** (stop).
- **Positive-control validity gate:** at each k, top-σ Δppl must exceed the random-null band upper edge;
  else that k is **VOID**.
- **H_LIVE** iff, at the largest valid k: paired-bootstrap **lower** CI of [Δppl(U_unt) − Δppl(random)] > 0
  **and** of [Δppl(U_unt) − Δppl(bottom-σ)] > 0, **and** ratio Δppl(U_unt)/Δppl(null) ≥ 1.5 for both nulls.
- **H_INERT** otherwise (with a valid positive control).
The point-estimate rule in the current code (`unt_over_rand ≥ 1.5` on raw differences) is **superseded** by
the CI rule above.

## 7. Statistical analysis plan
- **Paired bootstrap** over wikitext windows: resample window indices once per draw, apply to **all arms**
  (same windows), recompute each arm's token-weighted ppl and the contrast → CI on the *difference*
  (NEW — §13; the current per-arm independent bootstrap cannot bound the contrast). n_boot = 1000, seed 1337 logged.
- **Multiplicity:** BH-FDR across the {k} family (and across per-layer reads if per-layer verdicts are
  reported). Headline = the largest valid k.
- Effect reported as Δppl ± paired-bootstrap CI, against the random-null band and the bottom-σ arm.

## 8. Threats-to-validity
| threat | effect on result | mitigation |
|---|---|---|
| readout has no dynamic range at this k | INERT is uninterpretable (false null) | **positive control** (top-σ) — VOID the k if it fails |
| single random draw is noise | spurious LIVE/INERT | random null as a **band over ≥3 draws/seeds** |
| ppl-rise tiny/noisy | over/under-call | **paired** bootstrap CI on the contrast; largest-k = most-powered |
| band defined on q, ablation hits q+k | q/k asymmetry | discovery shows q/k-shared (114× random); report k-only arm as sensitivity |
| bf16 forward roundoff | ppl noise | logits→fp32 for CE; projector + Gram in fp64 (already in code) |
| "LM competence" ≠ deleted capability | over-reading LIVE | estimand scope §2 fixes the claim to general ppl; the elicitation reading is flagged hypothesis-only |
| contamination of U_unt by a few large ft | band skewed | per-ft unit-Frobenius normalisation (inherited from `invariant_core`) |

## 9. Blind protocol + runbook (strict order)
1. **Weight-free dry-run (pre-freeze gate):** on tiny synthetic tensors — planted-band recovery (U_unt
   overlap ≈ 1), LIVE-activations → ratio ≫ 2 (proceeds), INERT-activations → ratio ≈ 0 (stops), projector
   idempotent (resid < 1e-9), top-σ positive control raises synthetic ppl, paired-bootstrap CI on a planted
   contrast brackets the truth. No GPU. (Extends the journal's existing numpy gate with the §13 additions.)
2. **Fail-fast preflight (first GPU step):** load full pt-224; assert projector idempotent; reproduce native
   blank-image MMLU within ±3.0 of the recomputed cached chance number → harness wired. Abort on fail.
3. **Controls before contrast:** compute the ACT energy gate and the positive control first; freeze nothing
   after seeing U_unt's ablation ppl.
4. **Unblind once:** fill §11 grid whatever the result; INERT and VOID are reported, not relabelled.
5. Critic-before-belief; fail-loud (no try/except, no synthetic fallback) — already the code's contract.

## 10. Artifacts + figures
- `invariant_core_func.json` (band info, preflight, activation_energy[+aggregate], ablation arms+contrast,
  verdict_basis, verdict); per-window ppl arrays for the paired bootstrap.
- **F1** ACT energy: U_unt vs random band vs `k/n`, per layer × k. **F2** ablation Δppl per arm
  (U_unt / random-band / bottom-σ / **top-σ positive control**) vs k, with paired-contrast CI overlaid.
  Each panel: CI + null overlaid + provenance footer (run id · SHA · input hash).

## 11. Pre-registered prediction grid (filled at unblind)
**Unblinded 2026-06-18.** Verdict **LIVE**. Source: `results/invcore_func/invariant_core_func.json`
(base_sha `35e4f464`, 24 ft, 18 layers); base blank-image ppl = 22.43. Frozen rules (§6) applied as
written, no post-unblind swap. Δppl = ppl(arm) − ppl(none); CI = 95% paired bootstrap on the contrast.

| k | ACT ratio (U_unt/rand) | top-σ Δppl (pos-ctrl) | Δppl U_unt | Δppl rand-band [min,max] | Δppl bottom-σ | contrast CI vs rand (BH p) | contrast CI vs bot-σ (BH p) | verdict |
|---|---|---|---|---|---|---|---|---|
| 8 | 43.97 | +1548 ✓valid | +41.92 | +0.032 [−0.007,+0.095] | +0.120 | [+39.27,+44.67] (0.0) | [+39.19,+44.58] (0.0) | LIVE |
| 32 | 14.65 | +1520 ✓valid | +51.12 | +0.303 [+0.038,+0.460] | +0.320 | [+47.58,+54.28] (0.0) | [+47.55,+54.25] (0.0) | LIVE |
| 128 | 4.44 | +3651 ✓valid | +49.14 | +2.063 [+1.886,+2.284] | +1.106 | [+43.95,+50.50] (0.0) | [+44.87,+51.45] (0.0) | **LIVE (headline)** |

Headline (largest valid k=128): removing U_unt costs +49.14 ppl vs +2.06 (random) and +1.11 (bottom-σ)
— 23.8× / 44.4×, both paired-CI lower bounds ≫0, BH-adjusted p=0. All three k pass the top-σ validity
gate (positive control raises ppl off-scale, +1.5k–3.7k). 17/18 layers carry the activation energy
(L0 is the lone inert layer, ratio 0.0007 — the circularity falsifier). Result doc:
`2026-06-18_invariant_core_func_result.md`.

## 12. Compute budget + references
- **Compute:** one self-terminating AWS `pg` GPU job (g6e.8xlarge / p5.4xlarge, `--no-weights`). Smoke
  (3-ft cloud, wiring) ~90 min → full (24-ft, 18 layers, k=8/32/128) ~300 min. A few GPU-h total; cached
  weights, no training.
- **References (claim-verified):** `invariant_core` journal (the discovery); Donoway et al.,
  *Quantifying Elicitation of Latent Capabilities*, NeurIPS 2025 (attention-efficiency Fig 8 — tagged
  **consistent-with / hypothesis-only**, not predicted-by).

## 13. Reuse ledger + required pre-freeze amendments
**REUSED (verified present @ `5fe0924`):** `invariant_core.{PG1_REPO, N_LAYERS, _load_decoder,
_decoder_matrices, _ftype, _delete_cache}`; `text_eval.{MMLU_REPO, _q_block, mmlu_blankimg}`;
`gemma_scope.resolve_gemma2_layers`; `entities.resolve_submodule_paths`; `diff_harvest.hf_online_setup`.
**NEW (this job):** `_consensus_gram_qproj`, `_InputCapture`, `_InputProject`, `_ppl_blankimg`,
`_base_bottom_sigma`, `_random_subspace`; plus the §13 amendments — `_base_top_sigma` (positive
control), `_paired_contrast_ci`, `_avg_per_window` (random-band mean), `_bh_adjust` (FDR),
`N_RAND_DRAWS=3`. The superseded per-arm `_ppl_boot_ci` was removed.

**Amendments — LANDED before freeze (the spec's value over running the code as-is):**
1. **Positive control** ✓ — `top_sigma` ablation arm (largest-σ right-singular vectors of base q_proj)
   + the per-k validity gate (top-σ Δppl must clear the random band's upper edge; else that k is VOID).
   Without it an INERT verdict is uninterpretable (§5, §6).
2. **Random null as a band** ✓ — single random draw replaced by `N_RAND_DRAWS=3`; band {mean,min,max,std}
   reported, validity gate keys off the upper edge (§5, §7).
3. **Paired-contrast CI** ✓ — `_paired_contrast_ci` bootstraps the *difference* ppl(U_unt) − ppl(null) on
   shared resampled windows (the baseline cancels); verdict moved from point-estimate ratios to the
   paired lower-CI>0 rule at the largest valid k, with BH-FDR across {k} reported (§6, §7).

Dry-run gate (§9.1) green: 11 weight-free tests cover planted-band recovery, the ACT LIVE/INERT
ratio split, projector idempotency (incl. the real `_InputProject` hook end-to-end), the top-σ vs
bottom-σ selection, and the paired-bootstrap CI bracketing a planted contrast / straddling zero.
