Intended path: `studies/lineage/paligemma2/research/2026-07-01_readout_mask_result.md`
(frozen prereg: `2026-07-01_readout_mask_prereg.md`; live journal: `2026-07-01_readout_mask_journal.md`;
figures `figs/rmask_*`; slug `rmask`.)

---

# RMASK — RESULT: the Gemma-2 MMLU-MCQ "deletion" is an information LOSS at the linear readout, not a readout mask (H_loss)

## §0 Status + provenance
- **CONFIRMATORY** result for the frozen pre-registration `2026-07-01_readout_mask_prereg.md`
  (freeze **SHA 2095c0d**, tag `rmask-freeze-2095c0d`). All thresholds, the probe protocol, the layer set,
  the discovery/confirmation split, and the decision rule were fixed numerically before the confirmation
  contrast was decoded.
- **Run.** `infra.aws_pg.jobs.rmask_cell` on a **g6e.8xlarge (NVIDIA L40S)**; artifact
  `s3://pg-lineage-769063704696/results/rmask/out/rmask.json`. Generation firewall: Gemma-2 only (26-layer),
  `attn_impl="eager"`, decoder-swap gate `0.164` (the swapped `gemma-2-2b` decoder is distinct from PG2).
- **Recompute-don't-snapshot.** Every number below recomputes from `rmask.json` at SHA 2095c0d; this prose is
  not a source. Baselines (deleted/intact MCQ, chance) were recomputed on the SAME confirmation items in-run.
- **Split.** discovery `is_grid_subset` n=1904 (probe FIT + C-selection); sealed confirmation
  `is_confirmation` n=7453 (probe TEST, hash-parity disjoint). The probe never saw a confirmation label
  until the single scoring pass.

## §1 Headline
On the sealed confirmation half, a frozen L2-multinomial-logistic probe predicting the gold MMLU answer
(4-way, chance 0.25) from the **deleted** model's last-token residual is **at chance at every probed depth**,
while the same probe on the **intact** model's residual decodes to a validated ceiling that rises with depth.

**VERDICT = H_loss** (the frozen §6 rule): the gold answer is **not linearly present** in the deleted
residual by mid-to-late stack.

Headline layer (the pre-registered pivot promoted L_head **16 → 20**; see §3):

| quantity (confirmation, n=7453) | value | 95% item-bootstrap CI |
|---|---|---|
| deleted-L20 probe acc | **0.265** | [0.255, 0.275] |
| intact-L20 probe acc (ceiling) | 0.438 | — |
| deleted-L4 probe acc (surface floor) | 0.266 | — |
| shuffled-label null (5 seeds) | 0.253 | seeds 0.248–0.256 |
| **masking gap** (deleted-L20 − deleted-MCQ) | +0.033 | [0.019, 0.047] |
| **computation gap** (deleted-L20 − deleted-floor L4) | **−0.00** | [−0.014, 0.013] |
| **ceiling gap** (intact-L20 − deleted-L20) | **+0.173** | [0.159, 0.188] |
| deleted / intact model own-MCQ | 0.232 / 0.449 | (chance 0.25) |

δ_decode = 0.10, γ_ceiling = 0.10 (frozen). The deleted probe does not beat the surface floor (comp gap ≈ 0),
sits 0.173 below a validated ceiling, and the shuffled null is at chance — the H_loss signature.

## §2 The identification triangle (why the deleted null is REAL, not a weak instrument)
The prereg's central design guarantee: three anchors make no outcome instrument-ambiguous.

| anchor | result | reading |
|---|---|---|
| **Ceiling / instrument validity** | intact-L20 probe **0.438** (CV 0.420 ≥ chance+δ=0.35); ≈ the intact model's OWN MCQ 0.449 | the probe reads ~all the linearly-available answer signal → a deleted null is a real absence, not tool weakness. **Preflight passed.** |
| **Surface floor (L_e=4)** | deleted-L4 **0.266**; deleted-L20 **0.265** → comp gap ≈ 0 | the deleted residual decodes the answer no better than an early surface layer — no mid-stack answer computation. |
| **Shuffled-label null** | **0.253** (seeds 0.248–0.256) ≤ chance+0.03 | the probe reads structure, not memorization; the fitted-probe operating chance is 0.253. |
| Positive control (intact) | intact probe 0.438 ≈ intact MCQ 0.449 | the probe recovers the model's own answer where one exists. |

## §3 Full decodability-vs-depth profile (F1, mandated full sweep)
Held-out confirmation probe accuracy (chance 0.25) at every frozen layer, both models:

| layer L | deleted probe | intact probe |
|---|---|---|
| 2 | 0.259 | 0.259 |
| 4 (floor) | 0.266 | 0.279 |
| 8 | 0.282 | 0.270 |
| 12 | 0.280 | 0.286 |
| 16 | 0.266 | 0.352 |
| 20 (L_head) | 0.265 | **0.438** |
| 25 | 0.266 | 0.460 |

- **Deleted: flat at chance at every depth** (max 0.282). The answer is not linearly present anywhere in the
  deleted residual, early or late.
- **Intact: builds monotonically** from chance (early, surface) to 0.46 (late) — genuine answer computation
  across depth.
- **The pivot.** The prereg headline layer was L16 (the LATLOC/LATABLATE/FLENS locus), but the intact-L16
  probe CV (0.313) did not clear chance+δ=0.35, so the frozen fail-fast preflight promoted L_head to the
  first layer in the fixed order 16→20→12→25→8 that does: **L20** (intact CV 0.420). This is a
  pre-specified, blind-held instrument-validity move, not a post-hoc choice. **The conclusion is
  layer-invariant**: at L16 the deleted probe is 0.266 ≈ chance while intact is 0.352 — same qualitative
  result. The pivot only sets where the ceiling is strongest.

## §4 Pre-registered prediction grid — FILLED 1:1 (at L_head=20)

| Cell | H_mask | H_loss | H_partial | Observed (confirmation) | Verdict |
|------|--------|--------|-----------|-------------------------|---------|
| deleted acc − deleted-MCQ (masking gap) | > δ | ≤ δ | > δ | **+0.033** [0.019,0.047] → ≤ δ | **H_loss** |
| deleted acc − L_e floor (computation gap) | > δ | ≤ δ | > δ | **−0.00** [−0.014,0.013] → ≤ δ | **H_loss** |
| intact − deleted (ceiling gap) | ≤ γ | ≫ δ | > γ | **+0.173** [0.159,0.188] → ≫ δ | **H_loss** |
| shuffled-null acc | ≤ chance+0.03 | ≤ chance+0.03 | ≤ chance+0.03 | **0.253** ≤ 0.28 | **pass** (not artifact) |
| intact preflight (instrument valid) | pass | pass | pass | **pass** (pivoted L16→L20) | **pass** |
| data-efficiency saturation index | ≈ 1 | n/a (floor) | intermediate | flat at chance ∀ size {25→all}; sat on near-chance = **n/a** | **H_loss** (no signal to be data-efficient about) |
| readout-alignment (deleted) | aligned | n/a | partial | **0.017 = random null** | **n/a** (proxy uninformative; see §5) |

Every H_loss cell lands on its H_loss prediction; no H_mask or H_partial prediction is met.

## §5 Interpretation + honest scope
- **What is decided.** The MCQ-answer-selection signal is not linearly readable from the deleted model's
  last-token residual at any of 7 depths, judged against a validated intact ceiling and a chance shuffled
  null. **H_mask is falsified** — the answer is not sitting there linearly for a frozen probe to recover.
- **The masking-gap whisper is not preserved computation.** The masking gap (0.033) excludes zero, but the
  deleted model's own MCQ (0.232) sits *below* chance while a fitted probe reaches chance (0.265); the
  computation gap ≈ 0 confirms no signal above the surface floor. The whisper is "probe reaches chance vs a
  slightly-sub-chance readout," not mid-stack answer information.
- **Data-efficiency corroborates.** The deleted probe is flat at chance for every train size (25, 50, 100,
  200, 500, all-1904) — the null is not a data limitation; the signal is absent.
- **Readout-alignment is a null for both models** (0.017 = random-null for deleted and intact). The rough
  cross-layer proxy (an L20 probe direction in whitened space vs the final-layer unembedding, with 6 layers +
  final norm between) is uninformative at this depth gap. It is not load-bearing: the verdict rests on the
  decodability triangle.
- **Scope (load-bearing).** H_loss here means *not LINEARLY decodable at the last-token readout position*. It
  does **not** establish information-theoretic absence: a non-linear readout, a different token position, or
  sample-efficient re-learning could still recover the capability. This is consistent with the
  unlearning/relearning literature (suppressed knowledge persists in weights and re-emerges with a little
  fine-tuning; §6). The claim is specifically that the "readout mask of preserved **linear** computation"
  model (H_mask) is wrong for this deletion.

## §6 Reconciliation with the banked lineage (recompute at analysis time)
- **LATLOC restoration (ΔRF 0.365)** patched the **intact** residual *into* the deleted stream — it injects
  the signal, it does not read it from the deleted residual. RMASK shows the deleted residual carries no
  linear answer to read. Consistent.
- **LATLOC cloze +57%** is a different readout (generative recognition), not the 4-way MCQ answer at the
  readout position. RMASK addresses only the MCQ readout.
- **Revision.** The banked "content preserved" model becomes: **content-recognition preserved (cloze) but
  MCQ answer-selection not linearly present by mid-to-late stack** — exactly the pre-specified H_loss-branch
  revision (prereg §1.4). LATABLATE's "78% generic shift over 22% item-specific content" stands, but that
  22% item-specific residual is not a linearly-decodable answer.

## §7 Related work (cite-verified at claim level; predicted-by vs consistent-with)
- **Linear/affine readout of predictions from residual streams** — Alain & Bengio 2016 (arXiv:1610.01644,
  linear classifier probes); **Belrose et al. 2023, the Tuned Lens** (arXiv:2303.08112): *"we train an affine
  probe for each block in a frozen pretrained model, making it possible to decode every hidden state into a
  distribution over the vocabulary."* → **consistent-with** the method: where the answer is linearly present,
  an affine probe finds it — our intact ceiling confirms the instrument; the deleted null is therefore a real
  absence.
- **Elicitation / superficial-alignment framing** — Zhou et al. 2023, LIMA (arXiv:2305.11206): *"almost all
  knowledge in large language models is learned during pretraining, and only limited instruction tuning data
  is necessary to teach models to produce high quality output."* → this view predicts capabilities are
  preserved and merely re-formatted (an H_mask-like expectation). Our H_loss is a **consistent-with**
  counterpoint at the linear-readout level: PG2's multimodal fine-tuning suppresses the MCQ answer deeply
  enough that it is not linearly readable — not merely a surface format mask.
- **Suppressed ≠ deleted (the scope caveat)** — Deeb & Roger 2024 (arXiv:2410.08827) and the adversarial
  unlearning line (arXiv:2409.18025): *"unlearning methods primarily obscure knowledge rather than eliminate
  it … re-emerges by fine-tuning on a small set of examples."* → **consistent-with** our scope: linear-readout
  absence does not imply the information is gone from the weights.

No citation is claimed as **predicted-by**: no prior work probed *this* PG2 MMLU-MCQ deletion's residual to
separate readout-mask from linear-loss.

## §8 Threats revisited (from prereg §8)
- Memorization → linear probe + held-out confirmation + shuffled null at chance (0.253). Closed.
- Surface-prompt decoding → the L_e=4 floor; deleted-L20 = deleted-floor. Closed (and moot: deleted has no
  signal at any layer).
- Weak-probe / wrong-layer null → the intact preflight decodes (0.438) and pivoted to a valid layer. Closed.
- Preserved-vs-relearned → n/a (no deleted signal to attribute).
- Discovery→confirmation leakage → hash-disjoint; scaler/C/weights frozen on discovery. Held.

## §9 §6 exit — the single-hop thread closes (H_loss branch)
The removability/presence question is **done**: the deleted−intact difference is not removable
(LATABLATE/FLENS) *and* the deleted residual does not carry the answer linearly (RMASK). The next question is
the **content-vs-selection dissociation** — does the surviving cloze-recognition use a later / answer-
conditioned pathway, and where does MCQ answer-selection die layer-by-layer? Not another decomposition of the
deleted−intact difference.

## §10 Figures
`figs/rmask_F1_decodability_profile` (the mandated full depth sweep: deleted vs intact probe curves, chance,
deleted/intact MCQ, L_e floor, shuffled-null band, L_head marker), `rmask_F2_headline` (the L20 gaps with
CIs), `rmask_F3_data_efficiency` (deleted probe flat at chance across train sizes), `rmask_F4_readout_
alignment` (both at the random null). PNG (review) + PDF (paper); provenance footers carry SHA 2095c0d.
Registry: each figure reads `results/rmask/out/rmask.json` @ SHA 2095c0d; CONFIRMATORY.
