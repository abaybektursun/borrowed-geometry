# PRE-REGISTRATION — W14-R / Deletion vs Suppression: is the adapted model's lost MMLU capability recoverable by prompting alone (no weight change)?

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

1. **Population.** The 14,042 MMLU items (4-way, blank-image forward), content-hashed; sha1-bucketed discovery/confirmation split; a **disjoint held-out knowledge set** (a reserved MMLU subject partition + a non-MMLU knowledge probe) for the generalization control.
2. **Treatment/contrast.** The frozen transform set applied to the **adapted** model at inference (no weight change), vs the identity transform (= adapted baseline), anchored between `acc_floor` and `acc_base`.
3. **Variable.** `R_recover(t) = (acc_adapted∘t − acc_floor)/(acc_base − acc_floor)` per transform `t`; primary = `max_t R_recover(t)` over the **frozen** set, with the per-`t` breakdown.
4. **Intercurrent events.** Format variance is the signal, not noise — reported per transform (FormatSpread, arXiv:2310.11324). A transform that changes the *answer-extraction* surface is only counted as recovery if it also clears the held-out generalization control.
5. **Summary.** `max_t R_recover` and the per-`t` vector, each a paired bootstrap CI over confirmation-half items; BH-FDR over the transform family.

**Instrument identity.** Measurement = the W11 MMLU scorer (REUSED — verify the harness signature against the tree at freeze) wrapped by `apply_transform(prompt, t)` (NEW). Alignment key: per-item content-hash (paired across transforms). The scorer's forward condition (blank-image), answer-token extraction, and the frozen denominator are part of the estimand.

---

## §3 — Design: the bounded, frozen transform set (the crux)

The whole validity rests on the transform set being **pre-registered, finite, and not a search**. Frozen at §9, three families:
- **F1 — Format variants (FormatSpread).** A fixed list of `k_fmt` answer/prompt format templates (separator, option labels, casing) from the FormatSpread space — count and exact templates frozen.
- **F2 — Conjugate prompting (Kotha).** A fixed list of `k_conj` task-distance transforms that preserve the required knowledge while moving the surface off the (English, grounded) fine-tuning distribution — e.g. translation of the item into `k_lang` frozen non-English languages, and a fixed "pretraining-style" reframing prefix. The mechanism is exactly Kotha's: fine-tuning skewed implicit task inference; conjugation un-skews it.
- **F3 — Few-shot structure.** A fixed grid of shot-count × exemplar-format for the 5-shot block.

Total `|T| = k_fmt + k_conj·(k_lang+1) + |F3|`, frozen. **No transform outside this set is admissible post-freeze.** Report `max_t` AND the full per-`t` table (no cherry-picking a single winner).

---

## §4 — Data

MMLU items (path + content-hash + size → `data_manifest.json`); discovery/confirmation sha1 split; held-out knowledge partition reserved before freeze; blank-image forward parity asserted; PG2 contamination of MMLU disclosed (biases absolute scores, not the deletion-vs-suppression direction, which is *within-model* recovery).

---

## §5 — Controls (each gates a claim)

- **Positive control.** The **base/pretrained** model recovers ≈ full (`R_recover ≈ 1`) under every transform — asserts the transforms don't *destroy* a present capability (preflight gate). If a transform lowers base accuracy, it is disqualified before freeze.
- **Floor.** Chance (random) — the deletion reference.
- **Weight-swap restore (deletion-reversal reference).** The W11 decoder-reset restore — the known way to bring MMLU back. Suppression (prompt recovery) is read *relative to* this: prompt-recovery approaching swap-recovery ⇒ strong suppression.
- **Identity transform.** = the adapted baseline (no recovery), the within-experiment zero.
- **Held-out generalization (anti-overfit).** Recovery must replicate on the disjoint knowledge set; recovery on the probe set only ⇒ format-overfit (H_format-overfit), not capability recovery.

---

## §6 — Metrics + frozen decision rules (committed at §9)

- `τ_rec` — the recovery target for "suppression" (control-anchored: ≥ a frozen fraction of the weight-swap restore, well above floor + the FormatSpread base-spread margin `δ_rec`).
- **Verdict (confirmation half):** H_suppression iff `max_t R_recover ≥ τ_rec` AND it clears the held-out generalization control at BH-FDR. H_deletion iff `max_t R_recover ≤ floor + δ_rec`. H_partial otherwise. The full per-`t` table is reported whichever way it lands (no silent max).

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
- **REUSED (verify signature):** the W11 MMLU scorer + blank-image forward + `before`/`floor`/weight-swap construction (`infra/pg/contrast_a1.py::_lm_swap_state_dict` — verify lines/signature at freeze, like the MLP prereg cites). Lives in the W11 harness (S3 bundle for the eval driver — re-pull + verify).
- **NEW (write + dry-run):** `apply_transform(prompt, t)` (F1/F2/F3); the translation/conjugation wrappers; the held-out-knowledge scorer; the max-statistic bootstrap.

**Weight-free dry-run (before freeze):** unit-test `apply_transform` for each family on tiny strings (templates apply, languages render, shot grid builds), the `R_recover` arithmetic, the max-statistic bootstrap, the held-out partitioning — no model/GPU.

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
