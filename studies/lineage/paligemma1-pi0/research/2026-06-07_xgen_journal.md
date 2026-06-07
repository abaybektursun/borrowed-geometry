# XGEN — Cross-Generation Seal — research journal (append-only)

Prereg: `2026-06-07_xgen_crossgen_seal_prereg.md`. Branch `xgen/cross-gen-seal` off `main`
(base SHA `b9d0366`). Every number points to its artifact; never quote from prose. Firewall
stamp ("labels only") on every cross-generation comparison.

## Runbook DAG (prereg §9)
```
9.0  provenance + firewall gate (no GPU) ──┐
9.0b reuse-ledger re-verify (no GPU) ───────┤
9.1  weight-free dry-run gate (no GPU) ─────┼─► 9.3 FREEZE ─► 9.4 V2 carrier (CPU)
9.2  fail-fast preflight (~0.3 GPU-h) ──────┘                  9.5 V1 deletion (GPU)
                                                               9.6 unblind-once ─► 9.7 critic ─► 9.8 STOP/Phase-2
```

## Live status table
| step | what it decides | status | provenance |
|---|---|---|---|
| 9.0  provenance + firewall | comparators + power gate + θ_forget + cite-verify anchor | TODO | `BASELINES_XGEN.md` |
| 9.0b reuse-ledger re-verify | signatures/return-keys vs tree at freeze | **DONE** (recon `wf_be24a8c6`) | see entry 2026-06-07a |
| 9.1  weight-free dry-run | NEW swap-back + row-shuffle + S_text + split LOGIC | **PASS 16/16** | `infra/pg/tests/test_xgen_swapback.py` |
| 9.2  preflight (GPU) | base gemma-2b reproduces the Gemma-1 MMLU anchor (WIRING) | TODO | `xgen_deletion` positive control |
| 9.3  FREEZE | commit prereg + BASELINES_XGEN; thresholds immutable | TODO | git SHA + UTC |
| 9.4  V2 carrier (CPU) | f_perp + null + shuffle per 18×7 matrix | TODO | `results/xgen/carrier.json` |
| 9.5  V1 deletion (GPU) | S_text + OOD blank-image + ppl | TODO | `results/xgen/deletion.json` |
| 9.6  unblind-once | apply §6; fill the §11 grid; compare labels to PG2 | TODO | result doc |

---

## 2026-06-07a — 9.0b reuse-ledger re-verify + engineering build (no GPU)

**Ran.** A 7-agent recon fan-out (`wf_be24a8c6-507`) verified every §13 reuse-ledger entry
against the tree, then built the NEW instruments. All signatures/return-keys confirmed from
source (not transcribed).

**Verified (selected, file:line):**
- `text_eval.mmlu_accuracy(model,tokenizer,device,n_shots=5,n_per_subject=None,batch_size=4)` →
  `acc, per_item, per_item_hash, per_subject, …`; `per_item_hash = sha1(question[:64].encode()).hexdigest()[:12]`
  (`infra/pg/text_eval.py:132`), IDENTICAL recipe in `mmlu_blankimg` (`:226`). Drives a plain
  `GemmaForCausalLM` via `model(**enc, position_ids=pos, logits_to_keep=1)`.
- `gain_routing.decompose(...)` returns `f_perp = out_of_span/total`; `null_band(...)` returns
  `analytic_f_perp = 1 − r²/(m·n)` and percentile keys **`"p95.0"`** (float-formatted, NOT `"p95"`).
- `gain_routing.matched_decoder_weight_matrices(pg_lm_sd, l0_sd)` → `{key:(w_base, w_pg1)}`.
- `e0a._lm_decoder_sd` / `_norm_keys` extract PG1's decoder (strip `model.`); square attn `f_perp≡0`.

**Decisions / surprises.**
1. **Swap-back is the INVERSE of W11-A.** W11-A (`diff_harvest.build_before_after` +
   `contrast_a1._lm_swap_state_dict`) keeps PG's *extended-vocab* embed/head and swaps the
   decoder into the PaliGemma harness (PG vocab 257152 ≠ base 256000). XGEN keeps **base** Gemma-1
   embed/head and loads the target decoder into a pure `GemmaForCausalLM`. PG1's `embed_tokens`
   (extended vocab) is dropped; `lm_head` is tied → stays base. Built as `infra/pg/swap_back.py`.
2. **CORRECTNESS FLAG — the wrong base.** `ENTITIES["L0"]` = `google/gemma-2-2b` (**Gemma-2**). XGEN
   must use `ENTITIES["L0_g1"]` = `google/gemma-2b` (Gemma-1) and `ENTITIES["PG1"]` =
   `google/paligemma-3b-pt-224`. The swap-back wrappers use these + assert `model_type == "gemma"`.
3. **CORRECTNESS FLAG — the wrong anchor.** `text_eval.mmlu_accuracy` returns hardcoded
   `published=51.3` (Gemma-2's MMLU). XGEN must NOT compare against it. `xgen_deletion` takes
   `--published-mmlu` (default None → sanity gate ≥30%); the Gemma-1 anchor is cite-verified at §9.0.
4. **Dry-run caught a real bug pre-GPU:** percentile key is `"p95.0"` not `"p95"` — fixed in the
   carrier job before it could reach a GPU run.

**Built (NEW, prereg §13):**
- `infra/pg/swap_back.py` — pure core (`swapback_state_dict`, `random_decoder_state_dict`,
  `row_shuffled_after`, `s_text`, `boot_s_text`, `subset_by_hash`) + thin wrappers
  (`load_xgen_decoders`, `assemble_swapback_model`).
- `infra/aws_pg/jobs/xgen_carrier.py` (V2, CPU), `xgen_deletion.py` (V1, GPU),
  `xgen_figures.py` (CPU, weight-free).
- `infra/pg/tests/test_xgen_swapback.py` — the §9.1 dry-run gate.

**Validations run (no GPU, local).**
- §9.1 dry-run gate: **16/16 PASS** (`python -m pytest infra/pg/tests/test_xgen_swapback.py -q`).
  Covers: swap-back keeps base embed / swaps every decoder key / strict keys / fail-loud on
  missing+mismatch; FLOOR scale-matched + deterministic; row-shuffle collapses f_perp toward the
  dimension-counting null; square f_perp≡0; fp64 recon < 1e-10; S_text arithmetic; paired bootstrap;
  sha1 discovery/confirmation partition (disjoint+covers+aligned).
- `py_compile` of all 5 NEW files: **OK**.
- Figures offline smoke (stub `_fetch`, synthetic JSONs): all 3 figs (PNG+PDF) render; seal logic
  correct (synthetic H_forget + out-of-span → "generation-invariant").

**Infra lessons banked.**
- Local Mac has torch 2.11 / numpy / pytest / matplotlib but **no transformers** → the dry-run gate
  must be pure torch/numpy (model wrappers are §9.2 box-only). Drove the pure-core/wrapper split.
- Heavy imports kept inside functions so `swap_back.py` + jobs py_compile on the control plane.

**Open / NOT yet built (pre-freeze).** — RESOLVED, see entry 2026-06-07b.

## 2026-06-07b — adversarial review fold + recovery-gate REUSE + §9.0/§9.2 execution

**Adversarial code review** (`wf_acdd2958`, 3 lenses over the unexecutable GPU/box paths): no
runtime BLOCKER; core weight-space mechanics confirmed (strict-clean load, tied lm_head preserved,
126 matrices, w_before/w_after order, fp64 recon affordable). Folded the high-confidence MAJOR + the
MINOR/NITs:
- **θ_forget fix (decision-flipping):** the figure had hardcoded `1−SESOI=0.90` (W11-A's *preservation*
  bar). XGEN §6 θ_forget = FLOOR + eval-noise band (≈0 in S_text units; deletion-to-floor). Now
  data-derived: `swap_back.theta_forget` computes it on the discovery half (two independent FLOOR
  resamples → S_text-scale noise band); `xgen_deletion` emits it; the figure reads it.
- carrier: null computed for MLP shapes only; `descriptive_out_of_span` uses the §6 **3/3-seeds** rule
  (per-seed null p95), not mean-of-seeds. deletion: OOD per_item_hash alignment asserted; `--smoke`
  knob added. swap_back: dead `attn_impl` dropped; `boot_s_text` fail-loud on empty.

**Recovery gate = REUSE (user correction).** The §6 V1 conjunct-3 ("no prompt transform recovers")
is NOT a new battery — `infra/pg/recovery_transforms.py` is the frozen W14-R 18-transform battery
(verified-reuse; prereg §13 row updated by PI). Wired into `xgen_deletion._recovery_gate`:
- REUSE `recovery_transforms` (transform_set, apply_transform, answer_candidates, content_hash,
  delta_rec, max_stat_bootstrap, verdict) + vendored `recovery_eval` (load_mmlu, score_prompts) from
  the W14-R branch (`recovery_transforms.py` byte-identical main↔vla-plan; confirmed).
- **Scope = the 13 no-i18n transforms** (identity + 7 format + 2 reframe + 3 few-shot); the 5
  translations need MMMLU i18n → excluded, as in W14-R confound-free scoring.
- **max-statistic** gate (`max_t R_recover` vs τ_rec=0.5, δ_rec from BEFORE) → "no prompt transform
  recovers" = verdict **H_deletion**. (w14_arm3's *min*-over-transforms is restore-robustness, a
  different estimand — documented in the job.)
- **Key reconciliation (PI flag):** `recovery_transforms.content_hash` = `sha1(question[:64])[:12]`
  = `text_eval.per_item_hash` → the recovery discovery/confirmation split (by content_hash) shares
  the S_text item space. (load_mmlu's own `item["hash"]` = q+opts is NOT used for the split.)
- δ_rec/τ_rec depend only on BEFORE/FLOOR (controls) → AFTER-blind, so folding into one job is
  blindness-safe. All three §6 V1 conjuncts now emit from one `deletion.json`.

**Validations (all local, no GPU):** dry-run gate **19/19**; frozen W14-R battery test **8/8**
(`test_recovery_transforms.py`, vendored); py_compile all 7 files; figures offline smoke green
(F1/F2/F3 PNG+PDF, seal logic).

**§9.0 provenance.** Gemma-1 MMLU anchor **cite-verified = 42.3** (Gemma Tech Report
arXiv:2403.08295, 2B 5-shot row) → `BASELINES_XGEN.md`; passed as `--published-mmlu 42.3` (NOT 51.3).
init-family already PASS (E0a). Analytic V2 null = 1−r²/(m·n) (formula in BASELINES; shapes confirmed
from base_cfg at §9.4).

**§9.2 preflight smoke LAUNCHED** (AWS): `pg run infra.aws_pg.jobs.xgen_deletion --args="--smoke"
--no-weights --type g6e.8xlarge,p5.4xlarge --s3-prefix results/xgen_smoke --budget-min 90`. Models
load from HF on-box (gemma-2b + paligemma-3b-pt-224 NOT in seeded S3; e0a `--no-weights` precedent).
Validates the swap-back load + S_text + recovery gate + OOD on real weights (the WIRING only GPU can
check). [result pending — next entry]

**Infra lesson:** `pg run --args` needs the `=` form (`--args="--smoke"`); a space form
(`--args "--smoke"`) makes argparse swallow the leading `--`. `.pgvenv` is per-worktree (boto3),
not committed — bootstrapped for the xgen worktree.
