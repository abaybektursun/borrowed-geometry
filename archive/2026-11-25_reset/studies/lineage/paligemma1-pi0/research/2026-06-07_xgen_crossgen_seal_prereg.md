# Project A — XGEN: the Cross-Generation Seal (pre-registration)

> **Instrument note (added 2026-09-03, applies to every blank-image MMLU number below).** The blank-image
> letter readout scores an off-format token surface in the VLM shell: the PaliGemma processor appends a
> newline after `Answer:`, so the model answers with the no-space letter while the readout asks for the
> space-prefixed one. Re-measured on both surfaces on the same items, the accuracies are identical (the
> four-way ranking is surface-invariant) and the pipeline reproduces the banked per-item vectors exactly,
> so **no number here changes and nothing here is retracted**. One caveat does apply to interpretation:
> the blank-image shell itself costs the healthy model about 0.16 MMLU accuracy against a text-only
> forward (0.579 → 0.421), so a shell baseline is not the model's unconstrained ability. Full account:
> `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`; statuses: `studies/lineage/CLAIMS_LEDGER.md`.

> **One paragraph, for the executing agent.** PaliGemma-2 (Gemma-2, 26L) gave us a boundary
> theory of fine-tuning reuse. This project asks one thing: **does it replicate on PaliGemma-1
> (Gemma-1, 18L) — a different architecture the theory never saw?** You will port the two
> load-bearing PG2 *verdicts* to the `gemma-2b → PaliGemma-1` hop and check whether they recur.
> **The firewall is absolute: you compare VERDICT LABELS, never raw numbers, across generations.**
> Every threshold is frozen on PG1 control data before the real contrast. The whole project is
> ~2–4 GPU-h and reuses harnesses that already exist. Read §9 for the exact runbook; §A/§B/§C are
> the organization, artifact, and journal requirements you must satisfy.

---

## 0. Status & provenance
- **Type:** confirmatory held-out replication (gate-1: predictive / generation-invariance).
- **Study:** PaliGemma-1 (SigLIP + **Gemma-1-2b**, **18 layers**). **Generation: Gemma-1.**
- **Init-family already verified:** `infra/aws_pg/jobs/e0a_initfamily_gate.py` confirms PaliGemma-1's
  LM tower **is** `google/gemma-2b@9cf48e52` (rel-Frob median 0.315 vs wrong-base floor 1.328;
  126/126 = 18×7 matrices; MQA single-KV 256). So `ΔW₁ = W(PaliGemma-1 LM) − W(gemma-2b)` is a real,
  same-frame fine-tune delta — the object of this project.
- **Freeze rule:** frozen by committing this file; freeze tag = `git log -1 --format=%h` + UTC.
  No §6 rule changes after freeze; post-freeze additions are dated, labeled **EXPLORATORY**.
- **Provenance / firewall (hard gate, §9.0):** recompute the Gemma-1 base comparators into
  `BASELINES_XGEN.md` (run-id + S3 path + SHA). **Cross-generation rule:** you may cite the PG2
  *verdict labels* (H_forget; H_distributed/H_subspace-privileged; out-of-span carrier) but you may
  **never** transport a PG2 *number* into a PG1 threshold. PG1 thresholds are set on PG1 control data.

## 1. Mission tie-in, question, falsification table
**Mission / IFF.** The boundary theory's thinnest gate is *predictive* (out-of-sample). A held-out
replication on a **different generation** (18L, different attention vs Gemma-2's 26L) is the cheapest
genuine out-of-sample test. A *break* is equally valuable — it bounds the theory to Gemma-2.

**Question.** Do the two load-bearing PG2 verdicts recur on the `gemma-2b → PaliGemma-1` hop?
- **V1 — Deletion (W11-A / W14):** run as a standalone text model, does the PaliGemma-1 LM
  **delete** free-standing knowledge capability vs base Gemma-1, isolated to the decoder weights?
- **V2 — Out-of-span carrier (W15):** does ΔW₁'s change energy sit **out-of-span** of the base
  weight's dominant subspace (the structural signature that made cheap in-span reuse fail on PG2)?

| # | Hypothesis | Prediction on PG1 | Killed by |
|---|---|---|---|
| **V1-replicate** | the deletion verdict is generation-invariant | `S_text` at/near floor, OOD/suppression rejected | `S_text` stays high (capability retained) |
| **V1-break** | deletion is Gemma-2-specific | PG1 LM retains free-standing knowledge | `S_text` near floor |
| **V2-replicate** | out-of-span carrier is generation-invariant | median `f_perp` (rectangular MLP) **above** the dimension-counting null | `f_perp` at/below null |
| **V2-break** | the carrier is in-span on Gemma-1 | `f_perp` at the null | `f_perp` above null |
| **Underpowered** | PG1's knowledge headroom too small to read deletion | `(base − floor)` knowledge gap below the §6 power threshold | a wide, readable gap |

The crucial readout is the **verdict label per V**, compared to PG2's label (firewall). Replicate ⇒
generation-invariant boundary theory (a real gate-1 win). Break ⇒ a sharp boundary result.

## 2. Estimands (ICH-E9 five attributes)
**ESTIMAND-V1 (deletion, decoder-isolated — the W11-A method).**
- *Population:* the PaliGemma-1 LM decoder (18×7 matrices + norms), extracted and run as a standalone
  Gemma-1 text model with the **base `gemma-2b` `embed_tokens` + `lm_head` reattached** (the swap-back
  shell — `pi0_port`-style remap), on the MMLU 5-shot test set (`text_eval.mmlu_accuracy`).
- *Contrast:* `S_text = (AFTER − FLOOR)/(BEFORE − FLOOR)`, AFTER = PaliGemma-1 decoder, BEFORE = base
  gemma-2b decoder (both in the same swap-back shell), FLOOR = a random-reinit decoder.
- *Variable:* per-item single-token-answer correctness (0/1).
- *Intercurrent events:* OOD/format confound → the **blank-image diagnostic** (`text_eval.mmlu_blankimg`,
  gray 224² canvas, PG's in-distribution forward) + an 18-prompt-transform suppression check; a forward
  that diverges → fail-loud (assert finite).
- *Summary measure:* `S_text` with paired-bootstrap 95% CI; secondary corroborating axis
  `clean_text_perplexity` (wikitext-2) ratio AFTER/BEFORE.

**ESTIMAND-V2 (out-of-span carrier — weight-only, no gradients).**
- *Population:* the 18×7 ΔW₁ decoder matrices, paired by key via
  `gain_routing.matched_decoder_weight_matrices(pg1_lm_sd, gemma1_sd)`.
- *Contrast:* `f_perp` from `gain_routing.decompose(w_before, w_after, check_recon=True)` —
  the fraction of ΔW₁ energy outside `W_before`'s top-eff-rank span — **versus the dimension-counting
  matched-random null** (`gain_routing.null_band` / `matched_random_delta`), per matrix-shape.
- *Variable:* per-matrix `f_perp`.
- *Intercurrent events:* near-degenerate singular values (`degen_rtol=1e-3`) → matrix flagged,
  reported separately; square attention matrices have `f_perp ≡ 0` by construction → V2 is read on the
  **rectangular MLP** matrices (`gate/up/down_proj`), exactly as W12 does.
- *Summary measure:* median `f_perp` over MLP matrices with cluster-bootstrap CI, and the per-shape
  enrichment `f_perp / null`.

## 3. Design & the Minimum Decisive Experiment
**MDE = V1 + V2.** Both are cheap and together they test the behavioral *and* structural halves of the
theory. V2 is weight-only (CPU, near-zero). V1 is a swap-back text eval (one GPU box). The heavier
**entanglement** verdict (W15's carrier-overlap, needs gradients) is an **optional Phase 2**, gated on
V1 ∧ V2 replicating — do not run it blind.

## 4. Data & artifacts manifest
| artifact | source (reuse) | gate |
|---|---|---|
| `gemma-2b` (Gemma-1 base) | HF `google/gemma-2b@9cf48e52` | assert SHA; 18 layers |
| PaliGemma-1 LM | HF `google/paligemma-3b-pt-224` LM tower | E0a init-family PASS (already) |
| swap-back shell | `pi0_port.remap_backbone_lm` pattern + base `embed_tokens`/`lm_head` reattach | strict-load 0 unexpected/missing |
| MMLU / ppl eval | `text_eval.mmlu_accuracy`, `mmlu_blankimg`, `clean_text_perplexity` | base gemma-2b reproduces published MMLU within tol (positive control) |
| ΔW₁ decomposition | `gain_routing.decompose` + `matched_decoder_weight_matrices` | fp64 recon resid < 1e-10 |
| Gemma-1 base comparators | `scripts/compute_baselines.py` → `BASELINES_XGEN.md` | §9.0 |

### 4.1 Discovery / confirmation split (blind analysis — principle #5)
- **Cross-study framing.** PG2 is the **discovery generator** (it produced the verdicts *and* the
  decision-rule shapes). PG1 is the **held-out confirmation system** the analyst never tuned on. PG2
  thresholds are **not transported** (firewall); PG1 thresholds are re-derived on PG1 control/discovery
  data only.
- **Within-PG1 item split (V1).** sha1-bucket the MMLU `per_item_hash` (the verified alignment key,
  `sha1(question[:64])[:12]`) into a **discovery half** — on which you calibrate `θ_forget`, the
  eval-noise band, and the 18-prompt-transform set — and a **sealed confirmation half**, on which the
  headline `S_text` is computed **exactly once** under BH-FDR. The analyst who sets the thresholds does
  not see the confirmation half. Discovery values are generators, not magnitudes; the confirmation-half
  `S_text` is the reported number.
- **V2 (carrier).** The rule (`f_perp` > dimension-counting null) is analytic and frozen; "confirmation"
  is its single frozen application across the MLP matrices under BH-FDR (no item split — weight-only).
- **Perplexity.** Window-level only (`per_window`, no per-item hash) → a **corroborating** axis with a
  token-weighted window-bootstrap; never the headline split.
- **Label discipline (principle #7):** V1 (decoder-isolation swap-back = an intervention) is
  **CONFIRMATORY**; V2 (`f_perp`, a structural weight measurement) is **DESCRIPTIVE corroboration
  (exploratory)** — it carries no causal weight on its own.

## 5. Controls (trinity, frozen on control data before the real contrast)
- **Positive:** base `gemma-2b` in the swap-back shell reproduces published MMLU (~the lm-eval number,
  *recompute*, do not quote) → the eval + shell are wired correctly. ΔW₁ `decompose` recon resid < 1e-10.
- **Null / matched-random:** V1 FLOOR = random-reinit decoder (chance MMLU). V2 null = dimension-counting
  matched-random ΔW of identical shape/norm (`matched_random_delta`); `f_perp` must clear it.
- **Shuffle:** V2 — a row-shuffled ΔW₁ (destroys structure, preserves marginal) must collapse `f_perp`
  toward the null. V1 — the 18-prompt-transform check: if a prompt transform recovers MMLU, it is
  *suppression*, not deletion (the W14-R contrast).
- **OOD control (V1):** the blank-image in-distribution diagnostic — if AFTER recovers MMLU in PG1's
  native image-token forward, the loss was a forward-condition artifact, not genuine deletion.

## 6. Metrics & frozen decision rules
All rules immutable after §9.3. Non-waivable BH-FDR (q=0.05). Paired-bootstrap CIs on every number.
- **Power gate (set first, on base comparators):** the knowledge headroom `(MMLU_base − MMLU_floor)`
  must exceed `Δ_min = 0.10` (absolute) for V1 to be read on MMLU; **if below** (Gemma-1's base MMLU
  is lower than Gemma-2's), V1 is read on `clean_text_perplexity` ratio as the primary and MMLU as
  corroborating, and the narrower power is disclosed.
- **V1 verdict:** `H_forget` iff `S_text` upper-CI < `θ_forget` (frozen = FLOOR + the eval-noise band,
  set on control) **AND** the OOD diagnostic does not recover **AND** no prompt transform recovers.
  Else `H_retain`. (Mirrors W11-A's rule, re-frozen on PG1.)
- **V2 verdict:** `H_out_of_span` iff median MLP `f_perp` lower-CI > the dimension-counting null p95,
  3/3 weight-decomposition seeds (seed = the null draw), BH-FDR-pass. Else `H_in_span`.
- **The seal:** compare `{V1, V2}` **labels** to PG2's `{H_forget, out-of-span}` (firewall: labels only).
  All match → **generation-invariant** (gate-1 win). Any mismatch → **boundary** (report which, and
  investigate the 18L/attention difference as a follow-up). Underpowered → honest disclosure.

## 7. Threats-to-validity
| # | threat | effect | mitigation |
|---|---|---|---|
| 1 | Gemma-1 base MMLU lower → narrow deletion denom | V1 underpowered | the power gate (§6) → fall back to perplexity; disclose |
| 2 | swap-back shell mis-wired (embed/head mismatch) | spurious deletion | positive control (base reproduces published MMLU) — HALT if it fails |
| 3 | transporting a PG2 number into a PG1 threshold | firewall violation | §0/§9.0; all thresholds on PG1 control data; compare labels only |
| 4 | square attn `f_perp ≡ 0` mis-read as "in-span" | false V2-break | V2 read on rectangular MLP only (as W12) |
| 5 | first-order/weight-only V2 misses behavioral carrier | V2 structural-only | V2 is a *structural* verdict; the behavioral verdict is V1; both reported |
| 6 | multiplicity | false positive | BH-FDR non-waivable; thresholds frozen pre-contrast |

## 8. Honest scope
This project replicates the **verdicts**, not a mechanism in full. V1 is the behavioral summit
(decoder-isolated, instrument-free). V2 is the weight-space structural signature. It does **not**
run the full carrier gate (entanglement / install-orderability) — that is the optional Phase 2 and the
VLAT/W15 machinery. A clean two-verdict replication is a strong gate-1 result; it is not a new method.

## 9. Runbook (strict order; fail-fast; unblind-once)
**9.0 — PROVENANCE + FIREWALL GATE (no GPU).** Recompute into `BASELINES_XGEN.md`: base `gemma-2b`
MMLU (swap-back shell), the random-decoder FLOOR, the dimension-counting null per MLP shape. Confirm
init-family (E0a, already PASS). **Set the power gate and θ_forget from these.** Write the cross-gen
firewall note (labels-only).
**9.0b — REUSE-LEDGER RE-VERIFY (no GPU).** Re-run the §13 verification against the tree at the freeze
SHA (signatures, return keys, the NEW swap-back shell still absent, `per_item_hash` recipe). Any drift
→ correct the ledger before freeze.
**9.1 — WEIGHT-FREE DRY-RUN GATE (no GPU; proves the LOGIC, distinct from 9.2's WIRING).** Unit-test the
**NEW swap-back shell's pure logic** on tiny tensors: strict-load 0 unexpected/missing; the embed/head
re-attach produces a model whose forward shape is correct; `decompose` recon round-trip < 1e-10; the
row-shuffle null collapses `f_perp`; the `S_text` arithmetic and the `per_item_hash` discovery/confirmation
bucketing on planted inputs. Run the full pipeline minus model-forward on real tokenizers. **Gate: all
pass before freeze** (a NEW instrument is not frozen until its logic is dry-run-validated).
**9.2 — FAIL-FAST PREFLIGHT (~0.3 GPU-h; proves the WIRING on real weights).** Reuse
`infra/aws_pg/jobs/w11_preflight.py` to confirm base `gemma-2b` in the swap-back shell reproduces the
**recomputed Gemma-1 published MMLU anchor** (§9.0; NOT Gemma-2's 51.3) within tol 3.0pp. Gate: match →
proceed; mismatch → HALT (shell drift).
**9.3 — FREEZE.** Commit this prereg + `BASELINES_XGEN.md`; record SHA + UTC. Thresholds immutable.
**9.4 — V2 (CPU, ~minutes).** `pg run infra.aws_pg.jobs.xgen_carrier --type r7i.4xlarge --no-weights
--s3-prefix results/xgen_carrier --budget-min 60`. Compute `f_perp` + null + shuffle; write
`results/xgen/carrier.json`.
**9.5 — V1 (~1–2 GPU-h).** `pg run infra.aws_pg.jobs.xgen_deletion --type p5.4xlarge,g6e.8xlarge
--s3-prefix results/xgen_deletion --budget-min 150`. MMLU(AFTER/BEFORE/FLOOR) + blank-image diagnostic
+ prompt-transform check + perplexity; write `results/xgen/deletion.json`.
**9.6 — UNBLIND-ONCE.** Apply §6; fill the §11 grid; compare labels to PG2.
**9.7 — CRITIC-BEFORE-BELIEF.** An adversarial reviewer audits the swap-back, the power gate, and the
label comparison before belief. Regenerate figures after any fold.
**9.8 — STOP or Phase-2.** If V1 ∧ V2 replicate and you want the entanglement verdict too, run the
optional carrier-overlap Phase 2 (port the W15 retention arm). Otherwise the two-verdict seal is the
deliverable.

## 13. Instrument & code provenance — verified reuse ledger (principle #13)
> Verified against the tree at `/Users/abaybektursun/projects/ntm-frozen-gemma` via fan-out
> `wf_c037ff30` (not transcribed). **Re-verify at the §9.0 freeze** with the same discipline.

**Alignment keys (the per-unit IDs that make results paired):**
- **V1 (MMLU):** `per_item_hash = sha1(question[:64]).hexdigest()[:12]`, returned by
  `text_eval.mmlu_accuracy` / `mmlu_blankimg` **parallel to** `per_item` (0/1). This single key pairs
  AFTER/BEFORE/FLOOR per item, defines the §4.1 discovery/confirmation split, and catches reordering at
  unblind.
- **V2 (carrier):** the **state_dict key string** per matrix (the pairing key of
  `matched_decoder_weight_matrices`).

**Reuse ledger — verified NEW vs REUSED:**
| item | status | exact (verified) |
|---|---|---|
| `text_eval.mmlu_accuracy(model,tokenizer,device,n_shots=5,n_per_subject=None,batch_size=4)→dict` | REUSE | returns `acc, per_item, per_item_hash, per_subject`; layer-agnostic |
| `text_eval.mmlu_blankimg(...,gray=128)` (OOD diagnostic) | REUSE | `per_item`/`per_item_hash` aligned to mmlu_accuracy; `gray=128` fixed |
| `text_eval.clean_text_perplexity(...,window=2048)` | REUSE | returns `ppl` + `per_window` `[loss,n_tok]`; **no per-item array** → window-bootstrap, corroborating only |
| MMLU positive control (base vs published, tol 3.0pp) | REUSE-but-RE-ANCHOR | in `infra/aws_pg/jobs/w11_preflight.py`; **`published=51.3` is Gemma-2 — recompute the Gemma-1 published MMLU anchor at §9.0, do NOT reuse 51.3** |
| `gain_routing.decompose(w_before,w_after,top_k=None,degen_rtol=1e-3,check_recon=True)` | REUSE | returns `f_perp, E_gain, in_span_energy, out_of_span_energy, route_energy, recon_residual`; `C_route` only if `top_k` given |
| `gain_routing.matched_decoder_weight_matrices(pg_lm_sd,l0_sd)` | REUSE | pairs by state_dict key; PROJECTION_TYPES (q/k/v/o/gate/up/down) only |
| `gain_routing.matched_random_delta(shape,frob_norm,generator)` | REUSE | **single draw — caller loops ≥30** for the null band |
| `gain_routing.null_band(shape,n_draws,seed,top_k,...)` · `_svd_fp64(w)→(U,s,Vh,V,r)` | REUSE | analytic null band; fp64 SVD |
| `pi0_port.remap_backbone_lm` · `decoder_matrices` · `assert_18x7(...,n_layers=18)` · `e0a._lm_decoder_sd(model)` | REUSE | decoder extraction + 18×7 gate (embed_tokens dropped by design) |
| **prompt-transform suppression battery (V1 conjunct 3)** | **REUSE** | `infra/pg/recovery_transforms.py` — the **frozen W14-R 18-transform battery** (identity + 7 format + 2 reframe + 3 few-shot + 5 translation); key `transform_id × content_hash(item)`; weight-free test `infra/pg/tests/test_recovery_transforms.py`. **Wire via the `w14_arm3.py` protocol** (min-over-transforms vs frozen `τ_rec=0.5`/`δ_rec`, blank-image-normalized). **Scope = the 13 no-i18n transforms** (translations need MMMLU i18n — excluded, as in W14-R). Do NOT draft a new battery (breaks like-for-like replication). Reconcile `content_hash` ↔ `per_item_hash` so transforms + the discovery/confirmation split share the item space. |
| **swap-back shell: assemble a *runnable* Gemma-1 text model from an extracted decoder sd by reattaching base `embed_tokens` + `lm_head`** | **NEW — MUST BUILD** | **no such function exists** (extraction/sealing functions do, but not model-assembly). Port the W11-A decoder-reset construction: load fresh Gemma-1, strict-load decoder matrices + norms, attach base `embed_tokens`/`lm_head`, return a model `text_eval` can run. **The load-bearing new instrument — dry-run weight-free (§9.1).** |
| row-shuffle null (V2 shuffle control) | **NEW — MUST BUILD** | small helper: permute rows of ΔW, re-`decompose`, assert `f_perp` collapses to the null |
| `xgen_carrier.py` · `xgen_deletion.py` · `xgen_figures.py` | **NEW** | orchestration; reuse the figure-job idiom (BUCKET const, `_fetch` via `aws s3 cp`, `savefig` png+pdf, `--no-weights --type c7i.xlarge`) |

**PG2 verdict references (label-only; verified on `main`, commit b9d0366 — W15 is merged, no branch
pin needed):** `H_forget` (`…/2026-05-31_w11_behavioral_closure_result.md`); `H_distributed` +
`H_subspace-privileged` (`…/2026-06-03_w14_result.md`); `I-RANK-TAIL × R-ANTI`, `f_perp=0.81`
(`…/2026-06-05_w15_result.md`).

## A. Organization (Requirement 1)
```
studies/lineage/paligemma1-pi0/
  research/
    2026-06-07_xgen_crossgen_seal_prereg.md   ← this file (frozen at the §9.3 commit)
    2026-06-07_xgen_journal.md                ← append-only journal (§C)
    <date>_xgen_result.md                     ← result doc (written at §9.6)
    BASELINES_XGEN.md                         ← recomputed comparators (§9.0)
  results/xgen/                               ← carrier.json, deletion.json, metrics.json, controls.json
  figures/xgen_figures/                       ← PNG + PDF (§B)
infra/aws_pg/jobs/xgen_carrier.py             ← V2 job (CPU)
infra/aws_pg/jobs/xgen_deletion.py            ← V1 job (GPU)
infra/aws_pg/jobs/xgen_figures.py             ← weight-free figure generator (CPU)
```
Commit **specific files only** (never `git add -A`). One branch `xgen/cross-gen-seal`, off `main`.

## B. Artifacts & visualizations (Requirement 2)
- **`results/xgen/metrics.json`** — every number a figure or the result doc cites (S_text + CI, f_perp
  + null + enrichment, perplexity ratio, power-gap), each with `{run_id, s3_path, commit}`.
- **`results/xgen/controls.json`** — positive (base MMLU repro), FLOOR, null band, shuffle, OOD
  diagnostic, prompt-transform recovery.
- **Per-unit tables** (`results/xgen/*.parquet|json`) — per-subject MMLU, per-matrix `f_perp`.
- **Figures** (`infra/aws_pg/jobs/xgen_figures.py`, weight-free from S3 JSON, CPU, PNG dpi=150 + PDF,
  `bbox_inches='tight'`): **F1** S_text(AFTER/BEFORE/FLOOR) with the PG2 verdict label annotated as a
  *label-only* reference (no PG2 number); **F2** per-matrix `f_perp` vs the dimension-counting null +
  shuffle; **F3** the seal table (V1,V2 PG1 labels vs PG2 labels). Each figure: CI bars, null overlaid,
  finding in the title, a **provenance footer** (`run_id · commit · input-hash · BEHAVIORAL/WEIGHT ·
  FIREWALL:labels-only`). **Artifact registry** in the result doc maps every figure/number → script +
  input hash + DISCOVERY/CONFIRMATORY tag. Regenerate figures after any critic fold. Commit figures
  alongside the result.

## C. Research journal (Requirement 3)
`2026-06-07_xgen_journal.md`, **append-only**, pi-lineage format:
- **Header:** the §9 runbook DAG + a live status table — `step | what it decides | status | provenance(S3)`.
- **Per entry:** dated header (`## 2026-06-07 — 9.4 V2 carrier`) → prose (what was run + the exact
  `pg run …` command) → result (every number with its S3 path) → reasoning/interpretation → decisions,
  surprises, dead-ends → infra lessons banked. **Firewall stamp** on every cross-generation comparison
  ("labels only"). Every number points to its artifact; never quote from prose.

## 11. Prediction grid (fill at §9.6)
| readout | pre-reg prediction | observed (PG1) | null | PG1 label | PG2 label | match? |
|---|---|---|---|---|---|---|
| knowledge headroom (base−floor) | ≥ Δ_min? | | — | (power gate) | — | — |
| S_text (deletion) | the unknown | | FLOOR | H_forget / H_retain | H_forget | |
| OOD diagnostic recovers? | no (if H_forget) | | — | genuine / artifact | genuine | |
| median MLP f_perp | the unknown | | dim-count null | out-of-span / in-span | out-of-span | |
| **the seal** | — | — | — | **{V1,V2}** | **{H_forget, oos}** | **gen-invariant?** |

**Definition of done:** [ ] §9.0 comparators recomputed + cited (incl. the **Gemma-1** MMLU anchor, not
51.3); [ ] §13 reuse ledger re-verified against the tree at freeze; [ ] the **NEW swap-back shell** logic
dry-run-validated weight-free (§9.1) *before* freeze; [ ] positive control passed (else HALT); [ ] power
gate evaluated; [ ] thresholds calibrated on the **discovery half**, headline `S_text` measured **once**
on the **sealed confirmation half** (by `per_item_hash` bucket) under BH-FDR; [ ] V1 labeled
confirmatory, V2 descriptive; [ ] every number has CI + null; [ ] firewall: only labels compared to PG2;
[ ] grid filled; [ ] figures regenerated post-critic; [ ] the seal stated as generation-invariant /
boundary / underpowered, explicitly.

## 12. Compute budget & references
**Budget (GPU-h only; staged):** 9.0–9.1 = 0 (CPU/laptop). 9.2 preflight ≈ 0.3. 9.4 V2 ≈ 0 GPU
(CPU r-family). 9.5 V1 ≈ 1–2 GPU-h. **Total ≈ 2–3 GPU-h.** Phase 2 (optional entanglement) ≈ +2–3.
**References (verify at freeze, §9.0):** the PG2 verdict docs (W11-A, W14, W15 — labels only); the
energy/function-decoupling spine. No external citation enters the result doc without a claim-level check.

*The deliverable is the seal: a generation-invariant confirmation (firms "predictive") or a sharp
boundary. Either is a real gate-1 result — neither is a method.*
