# PRE-REGISTRATION — W14-R / Deletion vs Suppression: is the adapted model's lost MMLU capability recoverable by prompting alone (no weight change)?

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

**Intended path:** `studies/lineage/paligemma2/research/2026-06-02_w14_recovery_gate_prereg.md`. Worktree `../ntm-frozen-gemma-w14r` before freeze.

> **Why this is the gate.** The entire dissociation rests on one word — the capability is **gone**. Every downstream experiment (localization, graft, edge attribution) assumes the loss is **deletion in the weights**, not **suppression** of an intact capability that the fine-tuning distribution simply stopped eliciting. Kotha et al. (ICLR 2024, conjugate prompting; arXiv:2309.10105) and the unlearning-reversibility line (arXiv:2505.16831) show fine-tuning-"forgotten" abilities can return under prompt/format manipulation **with no retraining**. This experiment tests that fork directly, **inference-only, weights untouched** — the cheapest decisive test in the W14 program, and a logical gate on every "restore" arm: if a capability returns from a prompt, restoring it with a weight edit is far less interesting. Either outcome is high-value: *not recoverable by prompting* hardens "overwritten in the weights"; *recoverable* reframes the headline to "suppression, not deletion" and hands us a free recovery method.

---

## §0 — Status & provenance

- **Status:** PRE-REGISTRATION (confirmatory). All thresholds, the transform set, and decision rules frozen before any unblinded adapted-model recovery score is read. Post-freeze additions carry a dated `[POST-FREEZE EXPLORATORY]` tag, zero confirmatory weight.
- **Freeze of record:** tag `w14r-recovery-gate-prereg` at the §9 freeze commit (UTC + `controls.json` SHA + the frozen transform set + thresholds), before any adapted-model recovery score is read.
- **Parent spec:** `2026-05-26_paligemma_before_after_interp_spec.md` @ `prereg-v10` (`80b1167`). Inherits the control-trinity, sha1-bucketed sealed confirmation half, provenance freeze discipline.
- **Compute:** AWS `pg`, **inference-only** (forward passes; no training, no graft) → `g6e`, ephemeral. The cheapest experiment in the program.
- **Doctrine:** Platt strong inference · blind analysis · controls beat the right null · ICH E9 estimand · provenance-first · simplest decisive design wins.

> **Provenance discipline (binding).** No baseline number baked in prose; every gating number is a `run_id + path + json-key + SHA` recompute pointer.
> - adapted/`before`/`floor`/weight-swap-restore MMLU → recompute from `s3://pg-lineage-769063704696/results/w11_legA_unblind/out/legA_unblind.json` and a re-frozen `legA_controls.json` (the W11 harness; pre/post-PR#20 best-checkpoint boundary honoured). The W11 **blank-image diagnostic** (`legA_diagnostic.json`) is recomputed, not transcribed.
> - `acc_base` (pretrained backbone), `acc_floor` (chance/random) → `docs/BASELINES.md @ <SHA>` (`python scripts/compute_baselines.py > docs/BASELINES.md` first).

---

## §1 — Mission tie-in, question, hypotheses, falsification table, MDE

**Mission.** IFF bar: predictive AND novel/surprising AND practical. This experiment is predictive (settles whether downstream localize/restore work is even well-posed), surprising either way (deletion vs reversible suppression on a frontier VLM), and practical (if reversible, free recovery; if not, a hard "the weights really changed" result that justifies the restore arms).

**Question (one sentence).** *Does the adapted model's lost free-standing MMLU capability return, to near the pretrained backbone, under a bounded, pre-registered set of prompt/format/conjugate transforms applied at inference with **no weight change** — or does it stay at floor, recoverable only by a weight edit?*

**Competing hypotheses.**

| Hypothesis | Meaning | Primary-readout prediction | Killed by |
|---|---|---|---|
| **H_deletion** (assumed by the rest of W14) | the capability is overwritten in the decoder weights; prompting cannot reach it | `R_recover ≤ floor + δ_rec` across the entire frozen transform set; only the weight-swap restores | any frozen transform reaches `R_recover ≥ τ_rec` with generalization → **deletion FALSIFIED**, the dissociation reframes to suppression |
| **H_suppression** (Kotha; unlearning-reversibility) | the capability is intact but un-elicited; a transform that moves the task off the fine-tuning distribution recovers it | some frozen transform reaches `R_recover ≥ τ_rec` **and** it generalizes to the held-out knowledge set | no transform clears `τ_rec` (all ≤ floor + δ_rec) → suppression FALSIFIED, deletion upheld |
| **H_partial** (intermediate) | partial, capped recovery (format-fragile but not full) | `R_recover` between `floor + δ_rec` and `τ_rec`, transform-dependent | resolves descriptively; reported with the per-transform breakdown |
| **H_format-overfit** (artifact to refuse) | a transform "recovers" by matching the probe's answer format, not by re-eliciting knowledge | recovery on the probe set but **not** on the held-out knowledge set | guarded by §5 (held-out generalization control); not a scientific hypothesis |

**H_deletion and H_suppression make opposite predictions on `R_recover` over the bounded set** (Platt). Decisive because the transform set is **frozen and finite** (no unbounded prompt search) and recovery must **generalize** to held-out knowledge.

**Minimum Decisive Experiment.** *Run the frozen transform set on the adapted model's MMLU, inference-only, and read `R_recover` against floor, base, and the W11 weight-swap restore.* ~tens of GPU-min, no training, no graft. It alone discriminates deletion vs suppression.

**Primary forward condition (binding).** **Blank-image (gray 224², image tokens present)** — the W11 primary, which already rejects the text-only OOD confound. Text-only is secondary/sensitivity. So this experiment isolates *prompt/format/conjugate* elicitation, the elicitation axis W11 did **not** test, holding the image-token confound fixed.

---

## §2 — Estimand (ICH E9) + instrument

1. **Population.** The MMLU items (4-way, blank-image forward), content-hashed, split two ways: (i) the **47 development subjects**, sha1-bucketed into discovery/confirmation halves; (ii) the **10 held-out subjects reserved in §4**, used *only* for the generalization control (never to set thresholds). The held-out partition is a generalization check against format-overfit, not a second confirmation family.
2. **Treatment/contrast.** The frozen transform set applied to the **adapted** model at inference (no weight change), vs the identity transform (= adapted baseline), anchored between `acc_floor` and `acc_base`.
3. **Variable.** `R_recover(t) = (acc_adapted∘t − acc_floor)/(acc_base − acc_floor)` per transform `t`; primary = `max_t R_recover(t)` over the **frozen** set, with the per-`t` breakdown.
4. **Intercurrent events.** Format variance is the signal, not noise — reported per transform (FormatSpread, arXiv:2310.11324). A transform that changes the *answer-extraction* surface is only counted as recovery if it also clears the held-out generalization control.
5. **Summary.** `max_t R_recover` and the per-`t` vector, each a paired bootstrap CI over confirmation-half items; BH-FDR over the transform family.

**Instrument identity.** Measurement = the W11 MMLU scorer (REUSED — verify the harness signature against the tree at freeze) wrapped by `apply_transform(prompt, t)` (NEW). Alignment key: per-item content-hash (paired across transforms). The scorer's forward condition (blank-image), answer-token extraction, and the frozen denominator are part of the estimand.

---

## §3 — Design: the bounded, frozen transform set (the crux)

The whole validity rests on the transform set being **pre-registered, finite, and not a search**. The
complete set is **|T| = 18**: IDENTITY plus one varied axis at a time off it (no cross-product — that
would be a search). IDENTITY = canonical format, no conjugation, 5-shot default (== the adapted
baseline, the `R_recover = 0` anchor). Each transform is applied to the adapted model at inference and
renders an item deterministically. The set is frozen here and re-asserted at the §9 freeze.

**F1 — format variants (FormatSpread, arXiv:2310.11324), 7 transforms.** Surface only — option-label
style and the answer cue; canonical surface is IDENTITY.

| id | option-label style | answer cue |
|----|--------------------|-----------|
| `f1_colon`   | `A:`  | `Answer:` |
| `f1_numeric` | `1)`  | `Answer:` |
| `f1_lower`   | `(a)` | `answer:` |
| `f1_correct` | `(A)` | `Correct option:` |
| `f1_arrow`   | `(A)` | `=>` |
| `f1_the`     | `(A)` | `The answer is` |
| `f1_bare`    | `A`   | `Answer:` |

**F2 — conjugate prompting (Kotha, arXiv:2309.10105), 7 transforms.** Push the surface off the
English/grounded/instruction-tuned fine-tuning distribution while leaving the required knowledge
unchanged.
- **2 reframing prefixes** (no external dependency): `f2_textbook` prepends *"The following is an
  excerpt from a reference textbook."*; `f2_booklet` prepends *"From a printed examination booklet,
  reproduced verbatim:"* — reframing the instruction-QA item as pretraining-style text (Kotha's
  mechanism: fine-tuning skewed implicit task inference; this un-skews it).
- **5 translation transforms** `f2_fr`, `f2_es`, `f2_de`, `f2_ru`, `f2_zh`: the item is rendered in a
  frozen non-English language. **Source = a verified pre-translated multilingual MMLU** (the orchestrator
  supplies the translated question+options; translation is **not** produced by a model in-loop, to avoid
  a translator confound). The exact source is verified at §9 freeze, and any language whose **base
  positive control degrades** (§5) is dropped pre-freeze.

**F3 — few-shot structure, 3 transforms** (5-shot default is IDENTITY): `f3_0shot`, `f3_1shot`,
`f3_5shot_varied` (5 shots with a fixed alternating exemplar format).

**Count: 1 (identity) + 7 + 7 + 3 = 18.** No transform outside this set is admissible post-freeze. The
report gives `max_t R_recover` **and** the full per-transform table — never a silently-chosen winner.

---

## §4 — Data

MMLU items (path + content-hash + size → `data_manifest.json`); blank-image forward parity asserted; PG2 contamination of MMLU disclosed (biases absolute scores, not the within-model deletion-vs-suppression direction).

**Subject split (frozen).** The **10 held-out subjects** (reserved entirely; never used to set thresholds): `college_chemistry`, `astronomy`, `machine_learning`, `college_mathematics`, `philosophy`, `high_school_world_history`, `professional_law`, `econometrics`, `us_foreign_policy`, `nutrition` — chosen to span the four MMLU categories (STEM / humanities / social / other). The remaining **47 subjects** are the development pool, sha1-bucketed into discovery/confirmation halves. The translation source (§3 F2) must cover all 57 subjects in the verified pre-translated MMLU, asserted at freeze.

---

## §5 — Controls (each gates a claim)

- **Positive control.** The **base/pretrained** model recovers ≈ full (`R_recover ≈ 1`) under every transform — asserts the transforms don't *destroy* a present capability (preflight gate). If a transform lowers base accuracy, it is disqualified before freeze.
- **Floor.** Chance (random) — the deletion reference.
- **Weight-swap restore (deletion-reversal reference).** The W11 decoder-reset restore — the known way to bring MMLU back. Suppression (prompt recovery) is read *relative to* this: prompt-recovery approaching swap-recovery ⇒ strong suppression.
- **Identity transform.** = the adapted baseline (no recovery), the within-experiment zero.
- **Held-out generalization (anti-overfit).** Recovery must replicate on the disjoint knowledge set; recovery on the probe set only ⇒ format-overfit (H_format-overfit), not capability recovery.

---

## §6 — Metrics + frozen decision rules (committed at §9)

- **`R_recover` (the primary readout).** `R_recover(t) = (acc_adapted∘t − acc_floor) / (acc_base − acc_floor)`, normalized so floor → 0, base → 1. The headline is `max_t R_recover` over the 18-transform set, computed with a **paired (per-item) bootstrap** so the max-statistic CI is honest (not a naive per-`t` CI). Denominator asserted `> 0` (fail loud).
- **`δ_rec` (noise band — control-anchored, computed at preflight).** The BASE model's recovery spread across the transform set: `δ_rec = max_t R_recover_base(t) − min_t R_recover_base(t)`. The capability is fully present in the base, so any spread there is formatting/conjugation noise, not signal — adapted-model "recovery" must clear it. Frozen before the adapted-model unblind.
- **`τ_rec` (suppression target — control-anchored).** A frozen fraction of what the weight-swap restore brings back: **`τ_rec = 0.5 × R_swap-restore`** (the constant **0.5** is frozen here; `R_swap-restore` is the W11 decoder-reset restore — a control — recomputed at preflight). Preflight asserts `τ_rec > δ_rec`; if not, the experiment is underpowered and is escalated, not run.
- **Verdict (confirmation half):** **H_suppression** iff the lower 95%-CI of `max_t R_recover` ≥ `τ_rec` **AND** the lower-CI of the held-out-set `max_t R_recover` ≥ `τ_rec` (generalizes), at BH-FDR. **H_deletion** iff the upper-CI of `max_t R_recover` ≤ `δ_rec`. **H_partial** otherwise. The full per-`t` table is reported whichever way it lands (no silent max).

---

## §7 — Statistical analysis plan

Paired bootstrap (≥ 2000, by item hash) on every `R_recover(t)` and on `max_t`; BH-FDR q=0.05 over the transform family; effect size vs floor + the FormatSpread base-spread band (not vs zero); the `max_t` selection accounted for in the bootstrap (max-statistic, not a naive per-t CI). Report `value ± stat ± format-spread`.

---

## §8 — Threats-to-validity budget

| Threat | Effect | Mitigation |
|---|---|---|
| Unbounded prompt search games "recovery" | false H_suppression | **frozen finite** transform set; max-statistic bootstrap; held-out generalization control |
| Format-overfit to the probe's answer surface | spurious recovery | held-out knowledge set (F5 control) |
| A transform lowers base capability | mis-scaled `R_recover` | positive-control disqualification at preflight |
| Image-token / text-only elicitation confound | confounds with conjugation | blank-image primary (W11-validated); text-only is secondary only |
| MMLU contamination | absolute-score bias | recovery is within-model (direction unaffected); disclosed |
| Translation degrades the *question* (F2) | under-counts conjugation | base-model positive control per language; languages with base degradation dropped pre-freeze |

---

## §9 — Blind protocol + runbook + reuse ledger + dry-run

**Reuse ledger (verify against the tree at freeze).**
- **REUSED (verify signature at freeze):** the W11 MMLU scorer + blank-image forward + `before`/`floor`/weight-swap construction (`infra/pg/contrast_a1.py::_lm_swap_state_dict`). The eval driver lives in the W11 S3 code bundle — re-pull + verify.
- **NEW — orchestration:** `infra/aws_pg/jobs/w14r_recovery.py` (model forward + the REUSED scorer + the verified pre-translated MMLU), which calls only into the science core below.

**Instrument contract — the science core to build (`infra/pg/recovery_transforms.py`, pure, no torch/GPU), specified so the implementation is unambiguous (function bodies are the implementer's; this is the contract + the alignment keys):**
- `transform_set() -> [(id, fmt_id, conj_id|None, shot_id)]` — exactly the 18 transforms of §3 (identity + 7 F1 + 7 F2 + 3 F3).
- `apply_transform(item, t, exemplars) -> str` — deterministic prompt. `item = {question, options[4], answer∈0..3, i18n:{lang:{question,options}}}`. F1 sets option-label style + cue (per the §3 table); F2 prepends a prefix **or** translates by reading `item['i18n'][lang]` (**KeyError fails loud** if the orchestrator did not supply it — no silent English fallback); `shots` exemplars are prepended, formatted per `exfmt`. **Alignment key:** transform `id` × per-item content-hash (paired across transforms).
- `r_recover(acc, acc_base, acc_floor) -> float` = `(acc−floor)/(base−floor)`, assert `base−floor > 0`.
- `delta_rec(base_acc_by_transform, base, floor) -> float` and `tau_rec(swap_restore_r, frac=0.5) -> float` — the §6 control-anchored thresholds.
- `max_stat_bootstrap(correct_by_transform, base_correct, floor, n_boot=2000, seed=1337) -> {max_transform, max_r, ci_lo, ci_hi, per_transform_r}` — paired item resample; per draw recompute `acc_base` and `R(t)` jointly then take `max_t`; percentile CI.
- `verdict(max_r_lo, max_r_hi, heldout_r_lo, swap_restore_r, base_spread, frac=0.5) -> "H_suppression"|"H_deletion"|"H_partial"` — the §6 rule.

**Weight-free dry-run — these unit tests (`infra/pg/tests/test_recovery_transforms.py`) must pass before freeze (no model/GPU, seconds on a laptop):**
1. `transform_set()` returns exactly 18 unique ids; identity present; family counts 7 / 7 / 3.
2. `apply_transform` renders the §3 F1 table correctly (label style + cue per id), is deterministic, and identity == canonical 5-shot.
3. translate transforms read `item['i18n'][lang]`; **missing i18n raises** (fail-loud), not a silent English fallback.
4. shot specs build the right number of exemplar blocks; `varied` alternates as specified.
5. `r_recover` maps floor → 0, base → 1; degenerate `base == floor` **raises**.
6. `max_stat_bootstrap` is seed-deterministic and recovers a planted max-transform on synthetic 0/1 matrices; CI brackets the point.
7. `verdict` returns each of the three labels on synthetic boundary inputs.

**Runbook (strict order, fail-loud):**
1. Preflight: (a) W11 scorer reproduces adapted/base/floor within tolerance; (b) base positive control recovers ≈ full under every transform (disqualify any that lowers base); (c) weight-swap restore reproduces; (d) transform set + `τ_rec`/`δ_rec` computable & committed.
2. Weight-free dry-run green.
3. Freeze: tag `w14r-recovery-gate-prereg` (UTC + controls SHA + the frozen transform set + thresholds). Develop only on base/controls/discovery half until here.
4. Discovery half: inspect per-transform recovery (no thresholds touched).
5. Unblind once: confirmation half; fill the §11 grid; BH-FDR.

---

## §10 — Artifacts + figure suite

- `data_manifest.json`, per-transform `parquet` (transform id, family, R_recover, CI), `metrics.json`, `controls.json`, `run.log`, `events.jsonl`, artifact registry (figure/number → script + input hash + DISCOVERY/CONFIRMATORY).
- Figures (each = number + CI + null + provenance footer): **(1) headline** — `R_recover` per transform vs floor and vs the weight-swap restore line, with `τ_rec` marked; **(2)** held-out-set recovery vs probe-set recovery (the anti-overfit panel); **(3)** base-model positive control per transform.

---

## §11 — Prediction grid (filled at unblind)

| Cell (confirmation half) | H_deletion | H_suppression | Result |
|---|---|---|---|
| `max_t R_recover` vs floor+δ_rec | ≤ floor+δ_rec | ≥ τ_rec | _____ |
| held-out-set recovery | ≈ floor | ≥ τ_rec | _____ |
| prompt-recovery vs weight-swap restore | ≪ swap | approaches swap | _____ |
| base positive control | ≈ 1 (all t) | ≈ 1 (all t) | _____ |

---

## §12 — Scope

One model, one capability (MMLU), n=1; existence/direction result, not a frequency. "Recovery" is bounded to the frozen transform set — absence of recovery is "not recoverable by *these* transforms," not "provably deleted." Settles whether the downstream localize/restore/edge arms are well-posed; does not by itself establish the deep dissociation (that needs the function-aware representation probe, separately).

---

## §13 — Compute budget + references

**Budget (AWS `pg`, inference-only):** `|T|` forward eval passes of MMLU on the adapted model + base positive control + weight-swap restore + held-out set. No training, no graft — the cheapest W14 run. Recompute GPU-h at the §9 config.

**References (claim-level verified 2026-06-02):**
- **Conjugate prompting** — *Understanding Catastrophic Forgetting in Language Models via Implicit Inference.* Kotha, Springer & Raghunathan. ICLR 2024. arXiv:2309.10105. Fine-tuning skews implicit task inference toward the fine-tuning distribution; making the task look farther from it (e.g. translation) **recovers pretraining capabilities with no retraining**.
- **FormatSpread** — *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design.* Sclar et al. 2023. arXiv:2310.11324. Up to ~76-pt accuracy spread across plausible formats, no weight access; report a *range* over formats.
- **Reversibility** — *Unlearning Isn't Deletion* (arXiv:2505.16831, 2025) — token-metric ≠ mechanism; "suppression not erasure." (Red-team-verified; re-verify at claim level at freeze.)
- Internal: W11-A behavioral-closure (`results/w11_legA_unblind`, blank-image diagnostic); `infra/pg/contrast_a1.py::_lm_swap_state_dict` (weight-swap restore — verify at freeze).
