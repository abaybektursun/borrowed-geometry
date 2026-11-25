# W14-R execution journal — deletion-vs-suppression recovery gate

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

Running lab notebook for executing `2026-06-02_w14_recovery_gate_prereg.md`. Append-only;
newest section at the bottom. Every number carries a `source` pointer (file + key). Confounds
get a numbered entry with **evidence → resolution → status**. Nothing here is a result — the
adapted-model recovery scores are still blind (pre-freeze).

Worktree: `ntm-frozen-gemma-w14r` (branch `w14r/recovery-gate`). Prereg path:
`studies/lineage/paligemma2/research/2026-06-02_w14_recovery_gate_prereg.md`.

---

## Runbook position (§9)

1. Preflight gate — **not started** (needs the two seams bound + GPU on pg).
2. Weight-free dry-run — **GREEN** (7/7, `infra/pg/tests/test_recovery_transforms.py`). Pre-realign.
3. Freeze tag — not yet.
4. Discovery — not yet.
5. Unblind — not yet.

Current work: binding the two seams (`w11_scorer`, `load_mmlu`) against the **real** in-repo
W11 instruments before any GPU run; realigning the transform renderer to the W11 prompt so
IDENTITY reproduces the §0 anchors.

---

## Provenance ledger (artifacts pulled 2026-06-02)

Local: `studies/lineage/paligemma2/results/w14r_recovery/provenance/`
(pulled with `aws s3 cp ... --profile fuelos --region us-east-1` — the pg bucket
`pg-lineage-769063704696` is account 769063704696; the local default identity is account
408087796705 and is DENIED, so the `fuelos` profile is mandatory for pg S3).

| artifact | source | holds |
|---|---|---|
| `legA_unblind.json` | `s3://pg-lineage-769063704696/results/w11_legA_unblind/out/` | `mmlu` (after/before/floor/denom), `S_text_capability`, `perplexity`, `after_per_item` (14042×0/1) |
| `legA_controls.json` | same prefix | `harness`, `mmlu.{base,BEFORE,FLOOR}.per_item`, `item_hashes` (14042), `build_before_after_gate`, base CI |

(The 16 MB `job.log` was NOT pulled — not needed; cite by S3 path.)

### The real MMLU anchors (text-only) — `source: legA_unblind.json['mmlu']` + `legA_controls.json`

| symbol | value | meaning | source key |
|---|---|---|---|
| `acc_floor` | 0.24676 | chance (random-decoder PG2) | `mmlu.acc_floor` |
| `acc_after` (adapted) | 0.25424 | real PG2-LM — the R=0 baseline, what transforms act on | `mmlu.acc_after_pct/100`, `after_per_item` mean |
| `acc_before` (= **acc_base**, R=1) | 0.51674 | decoder-reset PG2 (= the weight-swap restore) | `mmlu.acc_before` |
| `frozen_denominator` | 0.26998 | `acc_before − acc_floor` (the §2 estimand denominator) | `mmlu.frozen_denominator` |
| `R_recover(identity)` | 0.0277 | `(after−floor)/(before−floor)` = `S_text_capability.point` | `S_text_capability` |
| standalone base (harness gate only) | 0.5289 [0.5211,0.5375] | base gemma-2-2b text-only — **positive control, NOT the denominator** | `legA_controls.checks.base_acc_ci95` |

---

## RESOLVED ANCHOR MAPPING (the crux — pin before any score is read)

W11 Leg-A (`w11_legA_unblind.py` + prereg amendment §3) defines the model states and the
canonical denominator. Mapping W14-R §6 quantities onto them:

- **R=1 anchor `acc_base` = `acc_before` = 0.51674** (the decoder-reset PG2, blank-/no-image,
  text-only). NOT the standalone base (0.5289). Rationale: W11's `S_text` uses
  `(after−floor)/(BEFORE−floor)` and W14-R §2 says "the frozen denominator is part of the
  estimand" → the denominator is `frozen_denominator = 0.26998`. Using the decoder-reset model
  holds the forward condition identical to adapted (differs only in decoder weights), which is
  the entire point of the swap control.
- **weight-swap restore = the SAME decoder-reset "before" model** ("resetting those weights to
  base is a clean causal swap"). Therefore **R_swap-restore = 1.0** by construction, and
  **τ_rec = 0.5 × 1.0 = 0.5**.
- **`δ_rec`** = the base positive control's recovery spread across the 18 transforms — measured
  at preflight on the base model (text-only), frozen before the adapted unblind.
- **Verdict thresholds become concrete:** H_suppression iff lower-CI(max_t R) ≥ **0.5** AND
  held-out lower-CI ≥ 0.5; H_deletion iff upper-CI(max_t R) ≤ δ_rec.

Per-item 0/1 arrays for **identity** already exist (base/BEFORE/FLOOR in `legA_controls.mmlu`,
after in `legA_unblind.after_per_item`), aligned by `item_hashes` — so the identity column of
the bootstrap needs NO re-run; only the 17 non-identity transforms re-score.

---

## CONFOUNDS / WRONG-ASSUMPTIONS CAUGHT

### C1 — §0 provenance pointer "acc_base/acc_floor → docs/BASELINES.md" is a legacy carry-over. RESOLVED.
**Evidence:** `scripts/compute_baselines.py` walks the **root** `results/*/metrics.json` and emits
**Dyck `per_length_err`** tables (the historical NTM pipeline). `docs/BASELINES.md` has **0**
mentions of MMLU/PaliGemma/acc_base/acc_floor (grep). Those MMLU quantities live in
`legA_unblind.json`, not BASELINES.md.
**Resolution:** For W14-R, `acc_base`/`acc_floor`/swap-restore come from `legA_unblind.json` +
`legA_controls.json` (the §0 *first* pointer). Do NOT run `compute_baselines.py` expecting MMLU.
**Status:** resolved; recorded so a future reader does not chase BASELINES.md.

### C2 — "Blank-image primary" contradicts W11's actual forward (TEXT-ONLY). FLAGGED — needs ratification.
**Evidence:** W14-R §1 binds *"Blank-image (gray 224², image tokens **present**) — the W11
primary."* But:
- W11 prereg amendment §3 (line 67-69): BEFORE/AFTER/FLOOR "all run **text-only** (image tokens
  **absent** = §4 C2 'blanked')".
- `legA_controls.harness` = *"MMLU 5-shot single-token-answer + wikitext-2-raw ppl, **text-only**"*;
  `text_only_probe_logits_shape = [1,1,257216]`.
- `text_eval.mmlu_accuracy` builds a pure-text prompt (subject header + exemplars + item), no
  pixel/image tokens anywhere.
**Root cause:** the spec author read W11's *"blanked"* (= image tokens **absent**, i.e. text-only)
as *"blank-image"* (= a gray image **present**). Different forwards.
**Implication:** the reused scorer + all §0 anchor numbers are **text-only**. A blank-image forward
would be a NEW, unvalidated instrument with different base/floor numbers.
**Resolution (proposed, pre-freeze amendment):** make **text-only the PRIMARY** forward (W11-identical,
provenance-consistent, reuses the scorer verbatim); demote blank-image to an optional secondary/
sensitivity arm. This swaps the spec's primary/secondary to match what W11 actually validated.
**Status:** FLAGGED for user ratification (it changes a binding primary readout). Proceeding on the
text-only branch since it is the only one with a validated instrument + recompute-able anchors.

### C3 — My `canonical`/IDENTITY render did NOT match the W11 prompt → would not reproduce the anchor. RESOLVED (realign in progress).
**Evidence:** `text_eval._q_block` renders `"{Q}\nA. {c0}\nB. {c1}\nC. {c2}\nD. {c3}\nAnswer:"`
with a per-subject `_subject_header`. W11-canonical label style = **`A.` (letter-dot)** + a
**subject header**; answer read by argmax over ` A`..` D`. My first cut used `(A)` parens and **no
subject header** → a different prompt → a different accuracy → IDENTITY ≠ adapted baseline →
preflight gate (a) fails.
**Resolution:** redefine `canonical` = W11's exact format (`dot_upper` label + subject header +
`Answer:` cue); the 7 §3 F1 rows remain deviations off it (none collides with `A.`). IDENTITY must
render byte-identical to `_subject_header + _q_block`.
**Status:** realigning `recovery_transforms.py` + tests now.

### C4 — Item content-hash scheme mismatch. RESOLVED (realign in progress).
**Evidence:** W11 hashes `sha1(question[:64])[:12]` (12-char). My `content_hash` used full-sha1 of
question+options+answer (40-char) → cannot align to the existing `item_hashes` / per-item arrays.
**Resolution:** adopt W11's exact hashing so the identity per-item arrays align directly and the
pairing key is shared with W11.
**Status:** realigning.

### C5 — F1 `numeric`/`lower` change the answer surface; the W11 scorer hardcodes ` A`..` D`. RESOLVED (design).
**Evidence:** `mmlu_accuracy` argmaxes over the 4 letter tokens only. F1 `f1_numeric` (answer `1`..`4`)
and `f1_lower` (`a`..`d`) need a different candidate-token set.
**Resolution:** `recovery_transforms` exposes `answer_candidates(t)` (the 4 surface tokens to score);
the scoring primitive argmaxes over THOSE, per transform. "Verbatim reuse" holds for canonical/F2/F3
(letters); F1 numeric/lower use the parametrized candidate set — a documented extension of the W11
extraction, not a rewrite.
**Status:** folding into the realign + the factored scorer primitive.

---

## W11 instrument reuse plan (the seams)

In-repo (verified, w14 branch — to bring into w14r):
- `infra/pg/text_eval.py::mmlu_accuracy(model, tokenizer, device, n_shots=5, n_per_subject=None,
  batch_size=4) -> dict{acc, per_item, per_item_hash, letter_token_ids, per_subject, ...}` — the
  text-only 5-shot single-token scorer. Loads `cais/mmlu` "all" (dev→shots, test→eval).
- `infra/pg/diff_harvest.py::build_before_after(device) -> (pg_after, pg_before, proc, paths,
  img_tok, gate)` and `build_random_after(pg_before, paths, device, seed) -> pg_random` — the
  AFTER/BEFORE(swap-restore)/FLOOR model states. (Both already present in w14r.)
- `infra/pg/contrast_a1.py::_lm_swap_state_dict` — the decoder-reset swap. (Present in w14r.)
- `infra/aws_pg/jobs/w11_legA_unblind.py` / `w11_legA_controls.py` — orchestration reference.

Integration architecture (§2 "scorer wrapped by apply_transform"):
- Factor the W11 scoring core into a `score_prompts(model, tok, device, prompts, answer_surfaces,
  gold_idx) -> per-item 0/1` primitive (same forward + extraction as `mmlu_accuracy`, but the
  prompt-building and candidate tokens come from W14-R). IDENTITY's builder must reproduce
  `mmlu_accuracy` byte-for-byte (regression-test it against the in-repo numbers).
- The W14-R prompt builder groups by subject, prepends the W11 subject header, renders 5
  same-subject exemplars + the item via `apply_transform`.

Still UNBOUND: `load_mmlu` multilingual `i18n` source (the F2 translations). Next: pick + verify a
pre-translated multilingual MMLU covering fr/es/de/ru/zh × 57 subjects, NOT model-translated.

---

## RATIFIED DECISIONS (user, 2026-06-02) — pre-freeze amendments

### D1 (C2) — run BOTH forwards: text-only PRIMARY + blank-image SECONDARY.
Matches W11's actual structure exactly (text-only was the registered primary; blank-image was the
`legA_diagnostic` exploratory check). Report both; the confirmatory verdict is on text-only.

### D2 (F2 source) — openai/MMMLU (PROFESSIONAL human translation), `ru → ja`.
F2 languages are now **fr/es/de/ja/zh**. Russian dropped (no clean professional source); Japanese
keeps max distance-from-English + non-Latin script for the Kotha effect. `recovery_transforms.py`
CONJ_LANG + transform_set updated (`f2_ja`); dry-run 8/8 green. openai/MMMLU schema:
`Question, A, B, C, D, Answer(letter), Subject`; 14 langs incl FR_FR/ES_LA/DE_DE/JA_JP/ZH_CN; English
base = `cais/mmlu` test (pair by subject+row-index to recover the English question → W11 hash).

## Blank-image SECONDARY anchors — `source: legA_diagnostic.json` (w11_legA_diagnostic_v3, n=30/subject)

| symbol | text-only (PRIMARY) | blank-image (SECONDARY) |
|---|---|---|
| acc_floor | 0.24676 | **0.2708** |
| acc_base = acc_before = swap-restore (R=1) | 0.51674 | **0.4883** |
| acc_after (adapted, R=0 baseline) | 0.25424 | **0.2386** |
| denominator (base−floor) | 0.26998 | **0.2175** |
| R_recover(identity) | 0.0277 | **−0.148** (after is BELOW the blank-image floor) |
| R_swap-restore → τ_rec | 1.0 → 0.5 | 1.0 → 0.5 |

**Blank-image caveat (confound C6):** the adapted model under a gray image scores 23.86% < floor
27.08% → R(identity) is **negative**. "Recovery" in the secondary arm is measured off a baseline the
adapted model already undershoots; treat the blank-image arm as a robustness/sensitivity read, not a
co-equal verdict. The diagnostic ran n=30/subject (~1710 items) — re-measure at full scale for the arm.

## More decisions surfaced while wiring the eval layer

### D3 — base model for the R=1 denominator AND δ_rec / positive control = `pg_before` (decoder-reset).
Use the decoder-reset BEFORE model (acc_before=0.5167 text-only) as: (i) the R_recover denominator
anchor (= `frozen_denominator` 0.26998, the §2 estimand), (ii) the weight-swap restore (→ R_swap=1.0,
τ_rec=0.5), and (iii) the base positive control + δ_rec spread. It is the W11 L₀ anchor, holds the
forward condition identical to adapted, and is the swap-restore — one consistent reference. The
standalone base gemma-2-2b (0.5289) is ONLY the harness-validity check (W11 already did it,
|Δ|=1.22), NOT the denominator. Identity per-item arrays for adapted/before/floor are already frozen
in `legA_*` → reuse them, re-score only the 17 non-identity transforms (+ before/floor under all 18
for δ_rec).

### C7 (CONFOUND, FLAGGED) — F2 translation few-shot exemplar source.
W11's 5 shots come from `cais/mmlu` **dev**; openai/MMMLU translates **test only** → the dev
exemplars cannot be translated. So a translation transform's prompt can be either:
- (A) English dev shots + translated test item — code-switched, weaker Kotha conjugation; OR
- (B) translated same-subject TEST items as the 5 shots (fully in-language, strong conjugation) —
  but the shot SOURCE then differs from identity (dev), so a recovered score conflates *language*
  with *exemplar-source*.
**Plan:** use (B) for the in-language conjugation (Kotha-faithful) AND add an **English-test-shots
sensitivity control** (same test-as-shots structure, English) to subtract the exemplar-source effect
— logged as a control, reported descriptively. Non-translation transforms keep English dev shots
(W11-identical; required so IDENTITY reproduces acc_after). Surfaced for user awareness; does not
block infra. Final choice pinned before the F2 scoring run.

## C8 (CONFOUND, caught by the smoke preflight + local probes) — MMMLU alignment + W11 hash collisions. RESOLVED.
The first smoke preflight (g6e.xlarge, nps=10) ran the whole pipeline (weights synced, models built,
code loaded) and **failed fast at the fail-loud answer cross-check**: `zh/high_school_world_history[1]
translated Answer 'C' != English answer 1` — exactly the guard working. Local diagnosis (datasets in
/tmp/pgvenv, GPU-free) found THREE issues:
1. **MMMLU per-subject row order ≠ cais for some items.** Pairing by (subject, `Unnamed:0`-SORTED)
   gives 0 mismatches for fr/es, but **de 5 / ja 1 / zh 176** items are misordered/relabeled in MMMLU
   (1.30% union). `Unnamed:0` is a per-subject index; zh's dataset iteration order also needed sorting.
2. **W11 hash `sha1(question[:64])` COLLIDES on 1637/14042 items** (templated "Statement 1 | …
   Statement 2 | …" questions share 64-char prefixes) — unsafe as a per-item pairing key. Even
   sha1(q+opts) has ~105 true MMLU duplicates.
3. Therefore pairing must NOT use the hash.

**Resolution (all GPU-free-validated):**
- `load_mmlu` sorts MMMLU by `Unnamed:0`, cross-checks each lang's answer, and **drops-and-logs** the
  ~1.3% items lacking a verified translation in ALL 5 langs (HALT only if drop > 5% = systemic). Every
  kept item has a verified fr/es/de/ja/zh translation.
- Items carry a unique **`gidx`** (the cross-transform PAIRING key) + a content `hash` (manifest only).
- The job scores into per-item **LISTS aligned by position** (gidx), not hash-keyed dicts; exemplar
  exclusion is by gidx. `RT.content_hash` (W11 [:64]) is now vestigial (kept for the W11 cross-ref).
- Local end-to-end check (nps=12): kept 676, dropped 8 (1.17%); gidx unique; identity = W11-exact;
  f2_zh renders the Chinese question with canonical `A.`/`Answer:` surface. Supersedes C4.
**Confound note:** the 1.3% dropped items are selected by TRANSLATION-dataset alignment, independent of
the adapted model's MMLU knowledge → no bias on the deletion-vs-suppression direction. Documented.

## C9 + C10 (caught by smoke preflight #2, both fixed)
Smoke #2 ran further: load_mmlu OK (676 kept, 1.17% dropped), 3 models built (L40S), IDENTITY scored
`after=0.2287 before=0.3050 floor=0.2553`, then crashed.

### C9 — f1_numeric is unscoreable by the single-token-answer instrument. RESOLVED (pre-freeze amendment).
The Gemma tokenizer splits `' 1'` into **2 tokens** (verified locally on the real
`google/paligemma2-3b-pt-224` tokenizer; all other surfaces ` A`..` D`, ` a`..` d` are 1 token). A
digit answer after "Answer:" makes the model emit space-then-digit, and the first predicted token
(space) doesn't discriminate. **Fix:** replace `f1_numeric` (`1)` labels, digit answers) with
**`f1_bracket`** (`[A]` labels, letter answers) — preserves the FormatSpread option-label variation,
keeps |T|=18 / |F1|=7, all single-token. The `5_varied` exemplar alternation switched to two letter
styles (dot/paren) so no digit answers anywhere.

### C10 — per-subject balancing shrinks the base-floor gap (the before=0.305 artifact). RESOLVED.
IDENTITY render is **byte-exact to W11 on real data** (verified locally), so before=0.305 is NOT a bug:
it's the **per-subject-balanced** `n_per_subject` subset over-weighting the many hard MMLU subjects a
2B model is near-chance on (macro ≪ the size-weighted micro 0.517). A 0.305-base gives a tiny
denominator (before−floor≈0.05) → unstable R. **Fix:** score a **SIZE-WEIGHTED global seeded
subsample** (`--n-score`, default 1500 dev / 600 held) drawn from the full aligned set, with the FULL
per-subject pool retained for translation few-shot. Reproduces the 0.517 anchor + a stable ~0.27 gap.

## C11 (the load-bearing scoring bug) — text scorer used the wrong tokenizer (no BOS). RESOLVED.
Size-weighted preflight reproduced after=0.2547 (✓0.2542) and floor=0.239 (✓0.247) but **before=0.329
(✗0.517)** — and 0.329 ≈ base Gemma-2 *zero-shot*, i.e. the few-shot context wasn't landing on the
real-capability model (invisible on the at-chance after/floor). Root cause, found by a **2-line local
tokenizer diff** (no GPU): W11 scored with `google/gemma-2-2b`'s tokenizer (`gemma_tok`), which
**prepends BOS (id 2)**; my scorer used `proc.tokenizer` (PaliGemma), which does **not** add BOS
(both report `add_bos_token=False`; gemma adds it anyway). No BOS → the Gemma decoder mis-runs →
few-shot collapses. Letter ids are identical, so extraction was unaffected.
**Fix:** the text path uses `gemma_tok` (BOS); the blank-image path keeps the full processor (inserts
image tokens + BOS — the W11 `mmlu_blankimg` path, which reproduced before_bi=0.4883). Job loads
`AutoTokenizer.from_pretrained(ENTITIES['L0'].repo_id)` and threads it through `score_transform`.

## OFFLINE INTEGRATION GATE (the brittleness fix) — `infra/pg/tests/test_recovery_integration.py`
Folded EVERY non-GPU check into one harness (6 tests, ~8 s, needs datasets+transformers+HF token):
data alignment + gidx-uniqueness (C8), **text tokenizer prepends BOS / processor does not (C11)**,
all-18 answer surfaces single-token (C9), all-18 render + IDENTITY byte-exact to W11 (C3), translation
surface. **Must go green before any pg launch.** Would have caught C3/C8/C9/C10/C11 with zero GPU
seconds — the prior round-trips were validating on GPU what was checkable offline. Run:
`HF_TOKEN=… /tmp/pgvenv/bin/python -m pytest infra/pg/tests/test_recovery_integration.py`.

## ✅ UNBLIND — VERDICT: H_deletion (both forwards) (2026-06-03, freeze a227e7e)
Source: `provenance/unblind_metrics.json` (recompute pointer; do not transcribe as a baseline).
Confirmation sha1-half (n=1500) + held-out 10 subjects (n=600), reading the frozen
`s3://…/results/w14r_frozen/controls.json`.

**§11 prediction grid (filled at unblind):**

| signal | H_deletion pred | H_suppression pred | text (PRIMARY) | blank (SECONDARY) |
|---|---|---|---|---|
| `max_t R_recover` vs floor+δ | ≤ δ_rec | ≥ τ | **0.105** CI[0.047,0.183] ≤ δ 0.331 → **del** | **−0.01** CI[−0.10,0.10] ≤ δ 0.388 → **del** |
| held-out-set recovery | ≈ floor | ≥ τ | lo **0.062** ≪ τ 0.5 | lo −0.653 ≪ τ |
| prompt-recovery vs swap-restore | ≪ swap (R=1) | approaches swap | ≪ (0.10 vs 1.0) | ≪ |
| base positive control | ≈1 (all t) | ≈1 (all t) | format R≈1.0 ✓; translation R≈0.70 (confound) |

**VERDICT (§6): H_deletion**, both forwards. The adapted model's lost free-standing MMLU capability
does NOT return under any of the 18 frozen prompt/format/conjugate/few-shot transforms with weights
untouched; the only weight-free move that restores it is the decoder-reset swap (R=1, a weight edit).
Confirmation max is a *format* tweak (text `f1_the` R=0.105 / discovery `f1_lower` 0.114) — inside the
base's own formatting-noise band δ_rec, NOT capability recovery; it fails the held-out generalization
gate (held-out lo 0.062 ≪ τ). **Kotha conjugation (translation, reframe prefixes) does not recover it.**

**Meaning for the program:** the W11 dissociation rests on "the capability is gone." This gate tested
deletion-vs-suppression directly, inference-only, and **upholds deletion** → the downstream W14
localize/restore/edge arms are well-posed, and the blog's "overwritten in the weights" headline is
HARDENED, not reframed to suppression. Scope: n=1, one model, one capability (MMLU), bounded to these
18 transforms ("not recoverable by THESE transforms," not "provably deleted").

**Compute:** preflight + discovery + unblind, g6e.xlarge (L40S), inference-only, ~3 × ~45 min.

## FREEZE + DISCOVERY (2026-06-03)
**FROZEN:** tag `w14r-recovery-gate-prereg` @ `a227e7e`; controls at `s3://…/results/w14r_frozen/
controls.json`. Blind intact (preflight scored adapted only on IDENTITY, never under a transform).

**DISCOVERY half (n=1500, both forwards) — strong H_deletion signal (inspection, no thresholds applied):**
- text: identity R=0.029 (≈ legA 0.028 ✓). max_t = **f1_lower R=0.114** CI[0.067, 0.205] — a *format*
  tweak, not conjugation. Every transform ≪ δ_rec 0.331 and ≪ τ 0.5. Translations top at f2_es=0.085;
  reframe prefixes 0.014; 0/1-shot ≈0. **Kotha conjugation does NOT recover the capability.**
- blank: identity R=−0.160; max_t = f1_lower R=−0.004 CI[−0.087, 0.100]. All ≤0.
→ max_t upper-CI (text 0.205 / blank 0.100) ≤ δ_rec → points to **H_deletion**: MMLU is gone in the
weights, not promptable back. Formal verdict pending the sealed-confirmation unblind.

## ✅ PREFLIGHT PASSED (2026-06-02, g6e.xlarge, n_score=1500, both forwards) — harness validated
After C1–C11, `PREFLIGHT_OK=true`. Anchors reproduce (size-weighted n=1500, BOS-fixed):
- **text:** after 0.260 (ref 0.254) · **before 0.530 (ref 0.517)** ✓ · floor 0.232 · δ_rec 0.331 · τ 0.5 ✓
- **blank:** after 0.219 (ref 0.239) · **before 0.475 (ref 0.488)** ✓ · floor 0.255 · δ_rec 0.388 · τ 0.5 ✓
Artifacts: `provenance/preflight_smoke.json`, `controls_smoke.json`.

**Pre-result observation (clean vs confounded arms), from the base positive control:**
- F1 format + F3 shot + F2-reframe transforms: base_acc 0.51–0.54 (text) ≈ identity → **base R≈1.0,
  CLEAN**. Recovery under these is uncontaminated.
- F2 translations degrade the BASE: text base_acc f2_es .466 / f2_fr .449 / f2_de .448 / f2_zh .441 /
  f2_ja .403 (vs identity .530) → base R≈0.70; **f2_ja disqualified** (>0.10 drop, §8). Under blank-image
  the translations collapse further → f2_fr/de/ja/zh all disqualified, only f2_es survives. **Translation
  is not capability-preserving here** — it makes MMLU harder for the base too → the translation arm is
  confounded and inflates δ_rec. The FORMAT arm is the decisive, confound-free conjugation-free probe.

**Caveat on the n=1500 disqualifications:** the f2_fr/de/zh base drops (0.06–0.09) sit near the 0.10
margin; at n=1500 (acc CI ≈ ±0.025) the kept/dropped boundary is noisy. → freeze the thresholds at a
LARGER n for robustness before the discovery/unblind.

## MILESTONE (2026-06-02) — full pipeline built, compiled, data-verified (pre-GPU)

Built + verified GPU-free:
- `infra/pg/recovery_transforms.py` — realigned to W11 ground truth; dry-run **8/8** incl. byte-exact
  IDENTITY==W11 regression.
- `infra/pg/recovery_eval.py` — `load_mmlu` (MMMLU+cais alignment, fail-loud answer-key check),
  `score_prompts` (text-only), `score_prompts_blankimg` (W11 `mmlu_blankimg`-faithful).
- `infra/pg/text_eval.py` — ported from the w14 branch (the reused W11 scorer).
- `infra/aws_pg/jobs/w14r_recovery.py` — full integration: 4 stages, both forwards, D3 anchors,
  C7 exemplar logic, anchor reuse. Compiles + imports.

**Data alignment VERIFIED on real data (HF datasets-server, no download):** MMMLU FR_FR row 0
↔ cais/mmlu test row 0 match on question/options/answer-letter/subject; per-subject order matches;
MMMLU `Subject` uses MMLU names (`abstract_algebra`); `Unnamed: 0` global index available as backup.
→ the positional alignment + the `tr_ans==ans` fail-loud check are correct. Confound risk cleared.

## Next steps (next iteration)
1. ~~Bind `load_mmlu`~~ DONE. **Run preflight on pg** (`pg run infra.aws_pg.jobs.w14r_recovery
   --type g6e.xlarge --args "--stage preflight --forward both --n-per-subject 20"`); check the 4
   gates; pull preflight.json + controls.json into the provenance dir.
2. (superseded) ~~Bind `load_mmlu`~~ → openai/MMMLU (fr/es/de/ja/zh) + `cais/mmlu` English base; build items
   `{question, options[4], answer, subject, i18n}`; align to W11 `item_hashes`; §4 subject split
   (10 held-out / 47 dev). hf_online_setup() before `load_dataset` (pg offline gotcha).
2. **Factor the scorer** in `text_eval`: a `score_prompts(model, tok, device, prompts,
   answer_surfaces) -> per-item 0/1` text-only primitive (same forward+extraction as `mmlu_accuracy`),
   plus a blank-image variant (proc gray 224² + image tokens, multimodal forward). IDENTITY builder
   must reproduce `mmlu_accuracy` byte-for-byte (regression).
3. **Rewrite `w14r_recovery.py`** to wire `diff_harvest.build_before_after`/`build_random_after` +
   the factored scorer, both forwards; emit per-transform per-item 0/1 + the §6 readout.
4. **Preflight on pg** (`pg run ... --stage preflight --type g6e.xlarge`): the 4 gates.
5. Freeze → discovery → unblind.
