# GB-7 — Adversarial critic pass on `papers/highenergy-lowgain/DRAFT.md`

Date: 2026-08-19. Reviewer stance: break it. Every number opened at its artifact with `python`,
indexed into, and recomputed where the paper reports a derived quantity. Citations checked at the
claim level against the source, not the ID. No file in `papers/` was edited; no git command was run.

**Count: ~140 numeric values checked against their named artifacts. 124 matched exactly.
16 did not** — they are the wrong estimator, the wrong object, the wrong unit, weaker than stated,
or cannot be located at the artifact the paper names. Two of the 16 change what a section is
entitled to say (§2's width trend inverts on its own artifact; Appendix E's cross-family ratio
comparison mixes ΔNLL with Δppl). One definitional sentence in §5 describes a statistic the
artifact does not compute. Citations: 25 `\citep` targets checked; all IDs resolve and all author
lists are correct except one venue claim; **4 claim-level mis-attachments** and one bib formatting
defect.

Artifacts opened: `gutenberg_gb1_verdict.json`, `gutenberg_gb1_arm_shares.json`,
`gutenberg_gb1_act_gate.json`, `gutenberg_gb2_reader_gain.json`, `gutenberg_gb5_rmsnorm.json`,
`gutenberg_gba_overlap.json`, `amundsen_am1_verdict.json`, `amundsen_am1_exploratory.json`,
`amundsen_am1b_verdict.json`, `amundsen_am3_verdict.json`, `amundsen_am3_config.json`,
`amundsen_am7_verdict.json`, `amundsen_reader_gain.json`, `amundsen_review_rederivation.json`,
`2026-06-13_invariant_core_full2_partial.json`, `2026-06-13_invariant_core_triv_metrics.json`,
`mendel_completion_report.json`, `s3://…/invcore_func/out/invariant_core_func.json`,
`s3://…/shackleton_census_g2b/out/atlas.jsonl`, plus the GUTENBERG spec/journal, the AMUNDSEN and
ERLANGEN result docs, and S3 listings for the four `†` in-flight paths.

---

# TASK 1 — every number to its artifact

## 1.1 BLOCKING

### T1-B1 · §2's width trend inverts on its own artifact

> "**79 of 79 decoder matrices** fall below the null at widths 8, 32 and 128, with mean $z$ of
> $-386$, $-535$ and $-759$ respectively, and the effect *grows* with width."

Artifact `2026-06-13_invariant_core_full2_partial.json`, `per_matrix[*].verdict_by_k`, n = 79:

| k | mean z | median real/null_mean | null_std/null_mean |
|---|---|---|---|
| 8 | −385.65 | **0.190** | 2.23e−03 |
| 32 | −535.11 | **0.331** | 1.39e−03 |
| 128 | −758.88 | **0.445** | 8.42e−04 |

The z's match to four significant figures (MATCH). **The effect does not grow with width — it
shrinks monotonically.** The real bottom-k eigenvalue is 5.3× below the null at k=8, 3.0× at k=32,
2.2× at k=128. Only the *z-statistic* grows, and it grows because the null's relative standard
deviation collapses by 2.6× across the same range (averaging 24 Haar-rotated spectra concentrates,
and more so the more eigenvalues you average). z here is a variance artifact of a 20-draw null, not
an effect size.

This project has already written the correct reading of exactly this pattern, for the sibling
instrument. `2026-06-18_invariant_core_func_result.md`: *"The ratio shrinks with k (1307× → 169× →
24×) only because the **nulls** grow with k, not because U_unt's effect does."* §2 makes the mirror
error in the opposite direction.

Two further facts about this statistic that the sentence should not be allowed to carry:
`p_lower` is **0.047619 (= 1/21) for all 79 matrices at all three widths** — every p-value is pinned
at the resolution floor of a 20-draw null, so "beyond the null" means "below 20 of 20 draws" and
nothing more precise. And `null_bottom_k.std` is ~1e−6 against a mean of ~1.6e−3, which is what
manufactures |z| in the hundreds.

**Minimal correction.** Delete "and the effect *grows* with width". Report the effect as the
real/null ratio (0.19 / 0.33 / 0.45) and state that it *attenuates* with width; keep z only as a
"below all 20 null draws at every width" statement, or report `p_lower = 1/21` (floor) explicitly.
R1's "exists far beyond a matched-rotation null" needs the same de-rating. This matters twice over
because a z inflated by a low-variance null is the exact species of unpriced comparison the paper
was written to catch.

### T1-B2 · Appendix E compares a ΔNLL ratio against a Δppl ratio, then calls it the firewall

> "**Firewall.** Numbers never cross a substrate boundary; only ratios are compared. … O1's band
> costs $0.15221$ nats to delete and O3's costs $0.15247$ … The comparable quantities are the
> ratios, and they differ: $2.90\times$ against $4.96\times$."

O1 (`gutenberg_gb1_verdict.json → sites.q.dnll`) is **ΔNLL in nats**: `core32` 0.1522054,
`energymatched32` 0.4417501, `E_over_C` 2.9023. Independently confirmed: ln(25.6514/22.0297) =
0.15185, and the banked per-window paired mean is 0.15221.

O3 (`amundsen_am1_verdict.json`) is **Δperplexity**: `C.mean` 0.15246831 against
`arm_ppl.core32 − arm_ppl.none` = 6.336517 − 6.185448 = 0.15107. O3's cost in *nats* is
ln(6.336517/6.185448) = **0.02413**, not 0.15247. `amundsen_am1b_verdict.json` names the field
`dppl`; the GUTENBERG spec §2 states "cost = Δppl/ΔNLL vs `none`, per-window paired", i.e. the
program deliberately ran both metrics.

Consequences:

1. The "coincidence" paragraph is a **unit conflation**. As written, "O1's band costs 0.15221 nats …
   and O3's costs 0.15247" reads as two nats values. It is nats vs perplexity points. The paragraph's
   conclusion (they are unrelated) survives; its stated content does not.
2. The headline cross-family comparison **is not the same statistic on both sides.** On a common
   metric, from the same artifacts:
   - in ΔNLL: O1 = 2.90×, O3 ≈ **5.62×** (corpus-aggregate; ln-based)
   - in Δppl: O1 ≈ **3.41×** (corpus-aggregate), O3 = 4.96× (per-window) / 5.95× (aggregate)
   The direction survives (O3 > O1 on either metric). The pair "2.90× against 4.96×" does not.
3. Appendix F claims the estimator question is resolved: *"§3 and A4 quote the per-window paired
   estimator throughout; the corpus-aggregate reading of the same contrast is a different number and
   is not mixed with it."* That closes the per-window-vs-aggregate axis only. The **ΔNLL-vs-Δppl axis
   is undeclared anywhere in the paper**, and it is the axis the firewall paragraph trips on.

**Minimal correction.** Label the metric on every cost row: A4/A4b/A4c/A5/A6 are ΔNLL; A9/A10 are
Δppl. Either recompute one family onto the other's metric before writing "2.90× against 4.96×", or
state the metrics explicitly and note the direction is metric-robust while the magnitudes are not.
Rewrite the coincidence sentence as "0.15221 nats (O1) and 0.15247 perplexity points (O3) — not the
same quantity, not even the same unit", which is a *stronger* version of the point being made.

### T1-B3 · §2 quotes three O2 numbers inside the chain the paper declares pure O1

> "It is not the weight null space: its overlap with the bottom-32 right-singular subspace of the
> same matrix is $0.038$, only $2.4\times$ chance, and the true null space behaves completely
> differently (reader gain $4\times10^{-5}$ …). It is not the top of the spectrum either: overlap
> with the top-32 singular directions is $0.0002$, below chance."

All three are **O2** values. Appendix A tags them O2 itself (A13, A11), and §8 declares "The §2--§3
chain is one object: the 24-fine-tune invariant core." Artifact `amundsen_reader_gain.json`:
`median.overlap_core_bottom32` 0.0376 (= 2.41× the k/d chance of 0.015625),
`median.overlap_core_top32` 0.000228, `median.gain_bottomsigma32` 3.596e−05.

O1's own values exist and differ materially — `2026-06-13_invariant_core_triv_metrics.json`,
`test_a_overlap_with_base_singular_subspaces.q_proj["32"]`:

| quantity | §2 states (O2) | O1 q_proj @ k=32 | O1 all-36 @ k=32 |
|---|---|---|---|
| overlap with bottom-32 right-singular | 0.038 (2.4× chance) | **0.0524 (3.36× chance)** | 0.0342 (2.19×) |
| overlap with top-32 singular | 0.0002, "below chance" | **0.0158 vs chance 0.0156 → 1.01×, i.e. AT chance** | 0.0129 (0.83×) |

So §2's "0.0002, below chance" is ~69× smaller than O1's own number, and O1's own top-σ overlap is
*at* chance, not below it (the below-chance statement is only true of the pooled 36-matrix set, and
only as "below random in 27/36 matrices" — which is what A2a correctly says).

**Minimal correction.** Replace the §2 sentences with O1's own artifact values (0.0524 / 3.36×;
top-σ 0.0158 ≈ chance, below random in 27/36 matrices) and cite
`2026-06-13_invariant_core_triv_metrics.json`. If the O2 numbers are kept, tag them O2 inline — but
then §8's "§2--§3 chain is one object" is false as written. The `deletion cost −0.0004 nats` in the
same sentence *is* O1 (`gb1 sites.q.dnll.bottomsigma32` = −0.000368), so the sentence currently
splices O1 and O2 in one parenthesis.

## 1.2 SHOULD-FIX

### T1-S1 · "94 of 98 windows" is the spectrum-matched count; the energy-matched count is 91

> §3: "the same protocol gives $4.96\times$ … with a spectrum-matched control at $5.03\times$ …,
> cheaper in 94 of 98 windows."
> A9: "core 0.15247 vs energy-matched 0.75698 → 4.96× …; spectrum-matched 5.03× … cheaper 94/98"

`amundsen_am1b_verdict.json → core_cheaper_in_n_windows = 94` (the **spectrum-matched** rider).
The count for the headline **energy-matched** contrast is
`amundsen_am1_exploratory.json → sign_test_core_below_ematch = **91**` (n_windows 98), which is also
what the AMUNDSEN result doc states: *"E/C = 4.96× [4.11, 5.94], with core cheaper in 91 of 98 paired
windows."* Both the §3 sentence and the A9 row place 94/98 next to the 4.96× claim.

**Minimal correction.** A9: "cheaper 91/98 (energy-matched); 94/98 (spectrum-matched)". §3: attach
the count to the arm it belongs to. Note this weakens nothing — 91/98 is still p ≈ 3e−18 on a sign
test — so there is no reason to carry the wrong number.

### T1-S2 · R3/§3's "2.03×" is a mis-round of 2.0249

Artifact `gutenberg_gb1_verdict.json → sites.qk.E_over_C = [2.024928, 1.961506, 2.095467]`. A4c
correctly prints 2.025. R3 and §3 both print **2.03×**. 2.0249 rounds to 2.02.

### T1-S3 · A9's "base ppl 6.187" is 6.185

`amundsen_am1_verdict.json → arm_ppl.none = 6.185448`. Appendix E's "6.19" is correct; A9's third
digit is not.

### T1-S4 · A8's "≈36.8" is not in the artifact A8 names

> A8: "base ppl 22.0297 (frozen band [18,28]; the sdpa mis-masking failure mode reads ≈36.8) |
> `.../gutenberg_gb1_verdict.json .gates`"

`gates` contains `ppl_none` 22.0297 ✓, `ppl_none_band` [18,28] ✓, and **no 36.8**. The value appears
only as prose in `2026-08-19_gutenberg_program_spec.md:72` and `_journal.md:109`. Appendix A's own
contract is "Every row names the machine-readable artifact it was recomputed from at write time";
this row does not, for that number.

### T1-S5 · "79 of 79 decoder matrices" is 79 of 108, from a file named `_partial`

`per_matrix` type census: q_proj 18, k_proj 18, v_proj 18, o_proj 18, **gate_proj 7, up_proj 0**.
`types` declares six types × 18 layers = 108. The file is
`2026-06-13_invariant_core_full2_**partial**.json`. 79/79 is a true statement about what ran; "79 of
79 decoder matrices" reads as the complete decoder. (Checked and clean: no exact-zero eigenvalues —
min `eig_min` is 9.13e−09 at o_proj — so unlike ERLANGEN's 5-FT k_proj case this is *not* a
rank-kernel gate-cannot-fail situation at 24 FTs.)

**Minimal correction.** "79 of the 79 matrices measured — q/k/v/o complete at 18 layers each,
gate_proj 7/18, up_proj unrun."

### T1-S6 · Appendix C's `p5 = 0.0008` is 0.001 at the source, and Appendix C names no artifact

> "median gradient share $16.25\times$ matched-random ($p_5$--$p_{95}$ $0.0008$--$25.56$, $n = 432$
> cells) against displacement $0.201\times$ ($0.080$--$0.280$, $n = 72$)"

`2026-08-04_erlangen_result.md:132`: q_proj gradient **16.25 [0.001, 25.56]**, displacement
**0.201 [0.080, 0.280]**; k_proj gradient **0.906** ✓; "432 gradient probes, 72 displacement
measurements per side" ✓; the 5-unit roster (cococap, okvqa, refcoco-seg, textvqa, vqav2) ✓ all
present in `invariant_core_func.json → cloud_repos`. Only `0.0008` is unlocatable — the result doc
says 0.001 and no ERLANGEN JSON is banked in this directory. Appendix C cites no artifact for any of
these, unlike Appendix A.

### T1-S7 · Appendix E's construction column hides what O2 and O3 actually are

Appendix E gives O2 and O3 the construction "census-bank core32" and O2 no base ppl at all.
`s3://…/shackleton_census_g2b/out/atlas.jsonl` (`census_roster_used`, `census_preflight_passed`)
shows O2 is the consensus core over **12 third-party community fine-tunes of `google/gemma-2b`** —
Indic-gemma-2b-Navarasa, NexaAI/Octopus-v2, kykim0/gemma-2b-ultrachat-sft, abhinand/gemma-2b-tamil,
google/gemma-2b-aps-it, mlabonne/Gemmalpaca-2B, kortivai/shiva-alpha-base-surgery-v2,
wandb/gemma-2b-zephyr-sft, pmking27/PrathameshLLM-2B, BachelorThesis/Gemma-2b_V03_BRONCO…,
vaishnavi18/zephyr-7b-gemma-sft, anakin87/gemma-2b-orpo — selected from 151 candidates with 6
rejected as adapters. O3 is the analogous 12-FT Qwen census (`2026-08-16_shackleton_journal.md` E21).

That is a materially different construction from O1's 24 *same-init sibling* fine-tunes released by
one lab, and it is the paper's own §2 premise ("all starting from the same weights") that the census
rosters do not obviously satisfy. In a paper whose central discipline is object identity, the
construction column should say "consensus core over 12 independently-trained community fine-tunes,
q_proj" and O2's base ppl should be filled in or marked not-measured.

### T1-S8 · A12's `bottom-σ 2e-05` is 2.49e−05

`gutenberg_gb2_reader_gain.json → median over qwen14b_rows[*].q_proj.bottomsigma32 = 2.4919e−05`.
Print 2.5e−05.

## 1.3 NOTE (verified, with a caveat worth stating)

- **"24% of the layer's activation energy"** is a *median across layers* (`median_share_core32`
  0.241396), not a mean. The mean over 18 layers is 0.2294 (0.2429 excluding layer 0). MATCH as
  written given "the layer's"; worth one word ("median across layers"). Independently, the O1 FUNC
  artifact's own estimator for the same quantity is `activation_energy_aggregate["32"].mean_ratio`
  = **14.65×** (mean_energy_unt 0.2276 / mean_energy_rand 0.0155) against A7's median-based 16.03×.
  Two O1 estimators, ~9% apart; A7 names the right file for the number it prints.
- **Reader gain "median … 0.13× / 0.26×"** is a **ratio of medians**, not a median of ratios
  (`per_site_median.q_proj.core_over_haar` = median(core)/median(haar), verified by recomputation).
  Immaterial for gemma-2b (0.13054 vs 0.13071) but not for 14B: median-of-ratios is **0.2395**
  against the printed 0.2551 — 6% apart. Same for the k/v/gate 14B entries, which
  `make_figures.py:115` also computes as `core32/haar32` medians.
- **Energy match fails at layer 0, in the direction that helps the paper**, and the paper discloses
  the failure (A7: "1/18 layers below the k/d floor") without quantifying it. Checked: at layer 0
  `e_target` 1.23e−05 vs `e_realized` 0.011988 — a 972× overshoot, so the twin gets a free
  ~Haar-sized ablation at layer 0 that the core does not. Bounded from the artifact: a whole-model
  Haar ablation costs 0.00658 nats, so one layer's worth is ≲0.0004 nats against the twin's 0.4418.
  E/C moves from 2.902 to ~2.900. **This attack does not land** — worth one sentence in the paper so
  a reviewer does not have to compute it.
- **Worst per-layer energy mismatch 1.84%** = layer 5 (0.018388), correct once layer 0 is excluded ✓.
  `energy_match_per_layer` `below_random_floor` count = 1 ✓. Realized shares 0.2425/0.2419/0.2450 =
  the three draws' medians ✓. Spectrum-matched removes 14.95% less energy → "~15%" ✓.
- **A14's ρ = −0.396 is 16/18 layers negative** (per-layer −0.74 … +0.24; layers 7 and 10 positive).
  §5 states "Coordinates that carry more energy are read less" flatly while applying a
  sign-stability test to the RMSNorm correlation it kills (13/18 negative, −0.85 … +0.78). Report
  16/18 for your own correlation and the double standard disappears.
- **`specmatched32` "preserving the per-eigendirection energy profile"** — the fidelity is banked and
  is not tight: `gutenberg_gb1_arm_shares.json → spectral_match_per_layer[*].profile_l1_rel_change`
  median **0.171**, max **0.357** (n = 54); O3's is 0.177 (`am1b.spectral_profile_l1_median`). The
  paper never reports it. Say "preserving the profile to a median 17% L1 change".
- **`rho_gain_lngain` is keyed "lngain"** = layer-norm gain, per the estimand string; not a log. The
  paper's ρ(gain, (1+γ)²) = −0.459 reads the right field ✓.
- **Appendix E's "roughly 7× chance structure"** divides the median Jaccard (0.0586) by the rotation
  null's **p95** (0.0080), not by the null's centre. That is conservative, so the number understates
  the ratio; fine, but "7× chance" is not literally chance.
- **O1's pre-registered rule uses marginal CIs, O3 banks the paired difference.** `gb1` has no
  `C_minus_E`; `am1` has `C_minus_E = −0.6045 [−0.7296, −0.4777]`. R2's "with disjoint confidence
  intervals" is the frozen rule (spec §3, GB-1) and is satisfied, and the paired ratio CI
  [2.738, 3.084] excluding 1 is the sharper test and is reported. Clean, asymmetric.
- **Everything else in Appendix A matched.** A1 z's; A2a σ̄-ratios and 27/36; A2c 114.3×; A3's ten
  values including `n_windows = 120` and `bh_unt_minus_rand = [0,0,0]`; A4 all eleven; A4b; A4c;
  A5's `topenergy32_dppl` 10837.716 and `tope_over_haar` 52693.93; A6; A7; A8's 22.0297 and band;
  A9's ratios/CIs/6.5%; A10; A11's seven; A12's ratios plus `g2b_gate.n_checks = 153, passed = true`;
  A13; A14; A15's 0.0586 / 0.029–0.145 / 0.0080 / 18/18 / DISTINCT; A17's 27.19% / 456 / 1.0815 /
  `informative: false`. Appendix C's 0.13% pos-0 energy, 15-of-32 median, 30× chance, per-layer
  3–20, and the MN-3 probe R² 0.0890 / 0.2009 / 0.0803 / ceiling 0.4021 all matched.
- **The four `†` rows are honest.** S3 confirms `gutenberg_gba2` (heartbeat + job.log only, 18:31)
  and `gutenberg_gb3_am1b_harden` (manifest + live log, 18:31) are genuinely mid-flight;
  `results/gutenberg_gb4` (A18) **does not exist in S3 at all**, which the provenance lint described
  in Appendix G would reject — a `†` row still blocks `make arxiv`, so this is only a NOTE.

---

# TASK 2 — every citation at the claim level

25 `\citep`/`\citet` targets. All arXiv IDs resolve; all author lists in `references.bib` are
correct as written (spot-verified against arXiv abstract pages and the export API). Four
mis-attachments, one wrong venue, one malformed entry.

## 2.1 BLOCKING

### T2-B1 · `sun2024massive` cannot be "re-priced" — it has no random null to re-price

> §6: "This re-prices published massive-activation and outlier-coordinate importance results
> \citep{sun2024massive, dettmers2022int8}"

arXiv:2402.17762 makes **no random-, Haar-, or energy-matched-subspace comparison anywhere.** Its
claim is an absolute ablation-catastrophe claim (LLaMA2-7B ppl 5.47 → ∞; LLaMA2-13B 4.88 → 5729;
zero-shot 68.95% → 36.75%), and its only control is *equal-count median-magnitude* coordinates — a
**lower**-energy control: "an equal number of activations—those with average magnitudes close to the
median magnitude—are similarly set to zero. We find this leads to no performance drop."

There is therefore no "×-above-random" claim in Sun et al. for a matched null to re-price. Worse,
**this paper's own positive control reproduces them**: `topenergy32` costs +10837.7 Δppl
(`gb1.gates`), i.e. deleting the top-energy coordinates is catastrophic, exactly as Sun et al.
report. §6 asserts its result overturns a literature that its own arm confirms.

**Minimal correction.** Drop `sun2024massive` from the re-pricing sentence. The honest version:
"our positive control reproduces the massive-activation ablation result \citep{sun2024massive}; what
we re-price is the class of claims that establish importance *against a random-subspace baseline*
\citep{dettmers2022int8}." That is a narrower and defensible claim, and it removes the internal
contradiction.

## 2.2 SHOULD-FIX

### T2-S1 · `xiao2023streamingllm` is not an energy- or variance-ranked coordinate instrument

> §1: "Energy- and variance-ranked instruments are how the field picks 'important' directions:
> massive activations \citep{sun2024massive}, attention-sink coordinates \citep{xiao2023streamingllm}"

Xiao et al.'s sinks are **token positions** (initial tokens), identified by attention-probability
mass, not coordinates and not ranked by energy or variance. They explicitly deny importance: sinks
receive strong attention "even if they are not semantically important." Two word-level errors in one
list item. Fix: "attention-sink *token positions*", and let `sun2024massive` carry the
coordinate-level claim. §7's use of the same cite is fine as a pointer to the activation-side
phenomenon, provided "whose weight-side conserved counterpart we study" reads as this paper's
contribution rather than as attributed.

### T2-S2 · `puccetti2022outlier` is not about quantization preservation

> §1: "outlier features preserved through quantization \citep{dettmers2022int8, puccetti2022outlier}"

arXiv:2205.11380 is about outlier dimensions driven by **pre-training token frequency**. Full-text
search finds quantization in exactly one motivational sentence citing *other* work (Bondarenko et
al. 2021; Dettmers et al. 2022) and in two reference entries. Zero quantization experiments. Move it
to the outlier-dimension clause, or substitute Bondarenko et al. 2021 if a second quantization cite
is wanted. (Bib metadata verified clean: Findings of EMNLP 2022, `2022.findings-emnlp.93`, pp.
1286–1304, all four authors correct.)

### T2-S3 · `chen2026gradientsink` — the bound is theirs; the per-coordinate inference is not

> §5: "\citet{chen2026gradientsink} bound the RMSNorm Jacobian by
> $\lVert \gamma \rVert_\infty / \mathrm{rms}(x)$, **which suggests** the normalization gain should
> organize per-coordinate reader gain."

The bound clause is exact: their **Theorem 2** states `‖J_rms(x)‖_op ≤ ‖γ‖_∞ / rms(x)`. The
consequent is **not in the source** — they use it only for backward-pass gradient attenuation in
pre-norm nets, with no per-coordinate reader-gain discussion. And an ∞-norm operator bound collapses
γ to its single largest element, so it is structurally *insensitive* to per-coordinate structure in
γ: it is close to the weakest possible motivation for a per-coordinate hypothesis. §5's framing is
"consistent-with" wearing "suggests"; the paper's own creed forbids that dressing. Rewrite as: their
theorem is an operator-norm bound; *we* proposed the per-coordinate extension, and it fails. The
disambiguation sentence in §7 (their gradient sink is token-position-indexed) **SUPPORTS** exactly —
their Definition 1 is indexed by token position s.

### T2-S4 · `gan2026thickets` is not optimizer-dependent feature geometry, and it is a poster

> §7: "optimizer-dependent feature geometry \citep{ruan2026muon, muonft2026, gan2026thickets}"

Neural Thickets (arXiv:2603.12228) is about the **parameter-space density of task experts around
pretrained weights**, motivating RandOpt, a gradient-free random-perturbation-and-ensemble method.
Optimizers appear only as a foil; the object is weight-space volume, not features. Drop it from that
list or re-cite it for what it shows. Separately, the **`note = {ICML 2026 Spotlight}` is wrong**:
`icml.cc/virtual/2026/poster/65901` lists it as a **Poster**. The Spotlight label rests only on the
`sunrainyg/RandOpt` README, which the official page contradicts. `muonft2026` is also a poster and a
thin fit for "feature geometry" (its object is knowledge disruption vs update strength);
`ruan2026muon` carries that sentence and does support it.

### T2-S5 · `sun2026anatomy` is original research, not a survey

> §7: "and surveys the area \citep{su2026sinksurvey, sun2026anatomy}"

arXiv:2603.05498 is a systematic empirical study that identifies the pre-norm configuration as the
causal enabler of massive-activation/sink co-occurrence and decouples them by ablating it. Bundling
it under "surveys" both mischaracterizes and undersells it — its causal pre-norm result is
mechanistically adjacent to this paper's own claims. `su2026sinksurvey` is the survey.

### T2-S6 · `balles2018dissecting` has two mutually exclusive venue fields

The entry carries **both** `booktitle = {ICML}` and `journal = {arXiv:1705.07774}`. Depending on
entry type one is silently dropped or the venue renders garbled. Content and venue are both correct
(ICML 2018; arXiv:1705.07774 v3 20 Jun 2018), and the citing sentence **SUPPORTS** verbatim ("the
update magnitude is determined by an estimate of their relative variance"). Fix to a single
`@inproceedings` with `booktitle` + `eprint`.

### T2-S7 · The paper's own prior-art sweep named three neighbours it then did not cite

`2026-08-19_gutenberg_gbc_priorart.md` §10 returns NO-SCOOP (four phrasings) — so §7's "a
four-phrasing prior-art sweep found none" **MATCHES** its artifact. But the same block instructs:
"Cite as the nearest norm-vs-basis neighbor" for **arXiv:2608.01624** (*Not the Dimension, the Norm*
— "a random frame whose Grassmann overlap with the SVD frame is at chance level performs identically
once a single scale factor is matched"), flags **arXiv:2606.20743** (*Massive Activations Are
Architecturally Robust*) as a closest-work, and proposes **arXiv:2310.17715** for §6's re-priced
list. None of the three appears in `references.bib`. The nearest-neighbour cite is the one a reviewer
will find; 2608.01624 is a matched-scale-null result in an adjacent setting and its absence reads as
avoidance. The same block also flags that `sun2026anatomy`'s ablation sections were checked only to
the abstract — that check is still open.

## 2.3 Clean (claim-level SUPPORTS, verified at source)

`zhou2026fora` (2606.31092) — **supports strongly and the worry was unfounded**: FORA "estimates,
per layer, the principal directions Q of the **input-activation covariance**", explicitly contrasted
against "dominant singular directions of the weights", with an ablation showing the gain comes from
capability-derived rather than weight-derived directions. The paper's sole falsifiable prediction is
correctly targeted. One nuance: FORA's Q is input-side, so "and that downstream layers barely read"
is this paper's addition, not FORA's — keep the sentence from implying otherwise.
`thomas2026nosubspace` (2607.05872) — supports both uses, and quantitatively backs "well below 1"
(only ~39 of 128 directions reproducible across minibatches; 0.73 vs 0.74 of maximal chordal
distance). `basu2026actionability` (2603.18353) — supports: steering "indistinguishable from random
perturbation (p=0.84)" is a cheap-baseline control, though baseline discipline is not its thesis.
`zhong2026pando` (2604.11061) — supports; black-box elicitation is the cheap baseline.
`hewitt2019control` — canonical, supports. `xie2026intruder`, `shuttleworth2024lora`, `hu2022lora` —
all support "LoRA spectral structure"; author lists exact. `li2026structural` — the three named
structural causes are literally its subtitle. `feng2026early`, `chaudhury2026transport` (single
author, matches bib), `grant2026vla` — all support their §7 descriptors, IDs and author lists exact.
`lossbasis2026` (gauge-equivariance of GD/Muon/Shampoo vs Adam's basis dependence) and
`orthoadam2024` (Adam identified as the cause of outlier activations; ICLR 2025 confirmed at
OpenReview `IjduZQK8gM`) — both support "adjacent basis-dependence results". `kingma2015adam`,
`dettmers2022int8` (intro use), `ruan2026muon` — support.

---

# TASK 3 — claims that outrun evidence

## 3.1 BLOCKING

### T3-B1 · "Reader gain" is defined as one thing and computed as another

> §5: "Define **reader gain** as downstream sensitivity **per unit of carried energy**: the squared
> Frobenius gain of the reading matrix restricted to the subspace, $\lVert W U \rVert_F^2 / k$"
> Abstract: "reader gain --- downstream sensitivity per unit of carried energy"

The artifact convention (`gutenberg_gb2_reader_gain.json → convention`) is
`gain = ||W U||_F^2 / k, fp64, **weight-only**`. The denominator is **k, the subspace dimension** —
there is no energy anywhere in the statistic. It is mean squared amplification per *unit-norm input
direction*, and it is computed from weights alone, with no activation statistics read at all.
`amundsen_reader_gain.json` and `gutenberg_gb5_rmsnorm.json` (per-coordinate `||W_q[:,j]||^2`)
confirm the same.

This is not cosmetic. If gain really were per-unit-of-carried-energy, then A14 — the ρ(gain, energy)
= −0.40 correlation, and R5's "gain falls as carried energy rises" — would be partly definitional.
The result is only meaningful *because* gain contains no energy. The definition sentence therefore
contradicts the paper's own headline mechanism ("high energy × low reader gain" as two independent
factors) and hands a reviewer a circularity objection that does not actually exist.

**Minimal correction.** "Define reader gain as the reader's mean squared amplification of unit-norm
directions in the subspace, `||WU||_F²/k`, relative to a Haar subspace of the same width at the same
site. It is a weight-only quantity: it contains no activation energy, which is what lets §5 factor
deletion cost into energy × gain."

### T3-B2 · The VOID token does not travel; the abstract and R3 say "replicates" unqualified

> Appendix B: "Inversion, second family (A9) | **VOID-INSTRUMENT** on its planted clause … **The
> VOID token travels with every use of this row**"
> Abstract: "The inversion **replicates** on a second family (Qwen2.5-14B, $4.96\times$)."
> R3: "The inversion is not substrate-specific: **it reproduces at** $4.96\times$ …"
> §3: "the same protocol gives $4.96\times$ … cheaper in 94 of 98 windows." *(no token)*

`amundsen_am1_verdict.json → verdict = "VOID-INSTRUMENT"`, `validity.planted_below_half_C = false`.
The AMUNDSEN result doc is blunter than the paper: *"**Substance: neither registered hypothesis
survived.**"* The rider that carries the finding is `am1b` (FINDING-SURVIVES), which is a
**single-run exploratory** arm whose own hardening cell (A9b) is still in flight and is listed as
blocking gate #1.

So the paper states its own rule and then breaks it in the two places a reader is most likely to
stop — the abstract and the result box. "Replicates" is also the strongest available word for a
result whose primary token is VOID and whose surviving support is exploratory and unhardened.

**Minimal correction.** Abstract and R3: "the inversion reproduces on a second family
(Qwen2.5-14B, 4.96×; frozen token VOID-INSTRUMENT on its planted clause, carried by the
spectrum-matched rider, hardening cell in flight)" — or, more simply, drop "replicates" for
"reproduces, on an arm whose planted control voided (Appendix B)". §3's paragraph needs the token
too.

## 3.2 SHOULD-FIX

### T3-S1 · "Every such instrument ranks it first" — no instrument was actually applied

> §1: "We exhibit a subspace that **every such instrument ranks first**"
> Abstract: "**Every standard importance instrument ranks this subspace highly** --- it carries 24%
> of the layer's activation energy at width 32, sits mid-spectrum, and is not the weight null space."

Exactly one instrument was applied: activation-energy share (16× a Haar subspace, A7). "Sits
mid-spectrum" and "is not the weight null space" are *not* importance instruments ranking it highly —
they are negative results excluding trivial explanations. Neither the massive-activation instrument,
the attention-sink instrument, nor the outlier-feature instrument of §1 was ever run on this
subspace. "Ranks first" additionally requires a ranking over candidate subspaces, which no artifact
contains.

**Minimal correction.** "We exhibit a subspace that the standard energy-ranked instrument ranks high
— 16× a Haar subspace's share of layer activation energy — and that is neither low-σ nor the top of
the spectrum."

### T3-S2 · The §4 "twin band" is not the twin's band; its lower edge is the Haar arm

> §4: "while sitting *below* **the energy-matched twin's damage band** at all six non-zero rungs"
> R4: "yet below **the matched twin's damage band** at every rung"
> `make_figures.py:99`: `label="energy-matched twin band"`

`amundsen_am3_verdict.json`: `twin_band_lo == twins.haar32` exactly, and
`twin_band_hi == twins.energymatched32` exactly, elementwise at all seven rungs. The shaded region is
the interval **between two different controls** (Haar below, energy-matched above) — not the
energy-matched twin's uncertainty band. The figure legend inherits the same mislabel.

Note this *understates* the result: being below the band's lower edge means the core is cheaper than
a plain **Haar** subspace at matched realized motion, at all six rungs. Say that.

Also: **R4's "at every rung" is 6 of 7.** `outside_band = [true,true,true,false,true,true,true]`;
the false is dose 1.0, the identity rung where `dppl_core = 0.0` and both twins are 0.0. §4's "all
six non-zero rungs" is correct; R4 is not.

### T3-S3 · "Dose-monotone" is monotone in |dose|; the signed response is non-monotone and its rule failed

> R4: "damage is **dose-monotone** at matched realized motion (Spearman $\rho = 0.94$)"

`dppl_core = [0.844, 0.328, 0.083, 0.0, 0.061, 0.296, 1.514]` over ladder
`[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]` — a U-shape about the identity rung.
`spearman_signed = {rho: 0.0, p: 1.0}`; only `spearman_magnitude` is 0.937. §4 qualifies correctly
("on dose magnitude") and discloses that the frozen signed rule failed its own positive control
(`positive_control.rho = −0.5, p = 0.267` ✓ MATCH). R4 drops both qualifiers. Add "in magnitude".

### T3-S4 · §2's "overlaps at chance" across layers hides a 50×-chance pair

> §2: "while the same band across different layers overlaps **at chance**."

`2026-06-13_invariant_core_triv_metrics.json → test_b_shared_residual_subspace.cross_layer_q_vs_q_k8`:

| pair | overlap | ÷ random (0.0039) |
|---|---|---|
| L0 vs L1 | 0.0007 | 0.18× |
| L0 vs L9 | 0.0008 | 0.21× |
| L0 vs L17 | 0.0008 | 0.21× |
| **L9 vs L17** | **0.1939** | **≈50×** |

Three of four measured pairs are at or below chance; the fourth is ~50× chance. The artifact's own
`decisive_numbers` summary already drops it ("~0.001 (=random)"), so the paper inherited a
pre-smoothed aggregate. Four pairs is also a thin basis for a layer-locality claim on an 18-layer
model. Fix: "cross-layer overlap is at chance for the three pairs involving layer 0, but the L9–L17
pair reaches ~50× chance — layer-locality is not uniform with depth", or run the full 153-pair grid.

### T3-S5 · The transferable-probe bullet is a pooled tie over a stratum where the core wins

> Appendix C: "**Not a transferable feature subspace** --- a frozen token probe read through the band
> reaches $R^2 = 0.089$ against $0.201$ through the most-written directions and $0.080$ through Haar
> (ceiling $0.402$): it loses to the structured control on every stratum."

Values MATCH `mendel_completion_report.json` MN-3 exactly (0.0890 / 0.2009 / 0.0803 / 0.4021). The
same artifact string continues: *"SUBSTRUCTURE: on the six ft-\* units core **BEATS** haar +0.0474
[+0.0342,+0.0593]; the pooled tie is driven by pi0/pi05 whose full-stream CEILING is negative
(−0.0830) -- the probe does not reach them at all."*

So the core-vs-Haar comparison — the one that licenses "not a transferable feature subspace" — is a
**pooled tie manufactured by two units on which the probe has no ceiling at all**, and on the six
units where the probe works the core beats Haar with a CI clear of zero. The core-vs-highway
comparison is the one that holds on every stratum. The bullet as written is an aggregate hiding a
failing stratum, in the paper's own most-disclosed appendix.

**Minimal correction.** "…loses to the most-written directions on every stratum; against Haar the
pooled reading is a tie, but on the six units where the probe has a positive ceiling the band beats
Haar (+0.047 [+0.034, +0.059]) — so it carries *some* readable content, just far less than the
structured control."

Related: this probe is a **fourth object** — MN-3's "8 units × 3 layers" roster includes π0/π0.5
policies. Appendix E is billed as "the full map" of "which object every number in this paper belongs
to" and does not contain it. Either tag Appendix C's rows with objects or narrow Appendix E's claim.

### T3-S6 · Two controls that cannot fail, presented as empirical anchors

`||WU||_F²` is *minimized* over all k-dimensional subspaces by the bottom-k right-singular subspace
and *maximized* by the top-k. So A11's `bottom-σ 3.6e-05` and `top-σ 15.6` (and A12's 2.5e−05 /
27.05) are **definitional floor and ceiling of the reader-gain statistic**, not measurements that
could have come out otherwise. §5's "The weight null space anchors the scale at $\approx 0$" is fine
as calibration. §2's use is not:

> "the true null space behaves completely differently (reader gain $4\times10^{-5}$ …)"

is offered as *evidence* that the avoided band is not the weight null space — from a quantity that is
zero for the null space by construction. Label these as the statistic's analytic bounds. (The
companion evidence in the same sentence — deletion cost −0.0004 nats [−0.00078, +0.00002] — *is* an
empirical result that could have failed, and it is the one that carries the claim.)

### T3-S7 · The abstract attributes a 5-fine-tune result to the 24

> Abstract: "**All 24** avoid the same small input subspace of every decoder matrix: **gradient flows
> into it, but weight updates do not come out.**"

The gradient-in/motion-out dissociation (16.25× / 0.201×) was measured on a **5-fine-tune** consensus
core, which Appendix C discloses plainly ("Scope, stated rather than smoothed") — but the abstract
states it of all 24 and of "every decoder matrix". The 24-FT artifact contains no gradient
measurement. Also "every decoder matrix" is 79 of 108 measured (T1-S5).

**Minimal correction.** "All 24 avoid the same small input subspace of every decoder matrix we
measured; on a 5-fine-tune core from the same family, gradient flows in at 16× matched-random while
displacement comes out at 0.20×."

## 3.3 NOTE

- **Positive controls: three of four reported, all validated.** A5 `topenergy32` +10837.7 Δppl
  (52694× the max Haar draw) ✓; A3 top-σ +3651.3 with `poscontrol_valid: true` ✓; A10's dose positive
  control ✓ reported *including its failure* on the signed rule — exemplary. **Not reported in the
  paper:** O3's positive control, which passed and reproduced its bank
  (`am1.validity.dppl_topenergy32` 103.584 vs `_banked` 103.620, `positive_control_reproduces: true`).
  Free credibility; report it in A9.
- **Appendix B cross-check: all eight rows match their artifacts.** INVERSION-HOLDS ✓
  (`gb1.verdict`, and the frozen rule in spec §3 GB-1 is exactly "energy-matched cost exceeds core's
  with disjoint 95% CIs"); VOID-INSTRUMENT + FINDING-SURVIVES ✓ (`am1`/`am1b`); A9b in flight ✓ (S3);
  AMBIGUOUS with signed ρ = −0.5, p = 0.27 and magnitude control 0.955 ✓ (`am3`); A3
  SOUND-WITH-CAVEATS with the q-vs-k split unrun and scope = general perplexity ✓
  (`2026-06-18_invariant_core_func_result.md` "Adversarial audit" + "Limitations" 1 and 2); reader
  gain exploratory ✓ (`amundsen_reader_gain.json.what` = "EXPLORATORY"); A14 exploratory rider ✓
  (`gb5.register` = "EXPLORATORY rider — no frozen claim"); A15 DISTINCT ✓. **The register itself is
  accurate; the defect is that R3/the abstract do not honour it (T3-B2).**
- **No gate-cannot-fail in the existence test at 24 FTs.** Checked directly because ERLANGEN found
  one at 5 FTs: min `eig_min` across all 79 matrices is 9.13e−09 (o_proj), no exact zeros, and with
  24 FTs the MQA k_proj/v_proj Grams have rank ≤ 24·256 = 6144 ≥ 2048, so the rank-kernel artifact
  that voided the 5-FT k_proj half does not apply here. Appendix C correctly scopes the k_proj half
  of the *5-FT* split as a rank-kernel artifact ("gradient ratio 0.906, at random") ✓.
- **The width-32 "resolution knob rather than a cliff" claim (§2, A2b) is entirely unsupported
  today** — A2b is `†` and `gutenberg_gba2` holds only a heartbeat. §2 asserts it in the body with a
  `†` pointer. Either move the assertion behind the marker or state it as an expectation.
- **The k=128 Haar reading is the most conservative of the three widths, and the paper does not say
  so.** `invariant_core_func.json.ablation`: `unt_over_rand` = 1307× (k=8), 169× (k=32), 23.8×
  (k=128), while `dppl_unt` is roughly flat (41.9 / 51.1 / 49.1). §3 quotes 23.8× as "the old reading
  at full strength" — which is honest and conservative, and worth one sentence of credit-claiming
  ("the ratio would read 1307× at k=8; we quote the weakest").
- **§7's "The two nonetheless land on largely the same residual coordinates (Appendix C)" is not
  what Appendix C measures.** Appendix C measures overlap between the band's leverage coordinates and
  **top position-0 activation-energy** coordinates (median 15/32, ~30× chance), not overlap with
  Chen et al.'s gradient-concentration coordinates. And 15/32 is 47% — "largely the same" overstates
  a minority overlap. Fix: "the band's leverage coordinates and the top position-0 energy
  coordinates share a median 15 of 32 (~30× chance), which we measure rather than assert; we have not
  measured overlap with their gradient-sink coordinates."
- **The gain–energy correlation has no interval and no null.** A14/R5 report ρ = −0.40 with no CI,
  no permutation null, and 2/18 layers of opposite sign. §5 and Appendix B label it exploratory and
  "consistent-with, not a law" ✓, which is the right handling — but R5 in the result box states it
  flatly alongside frozen results. Add "(exploratory)" in the box.
- **The falsifiable prediction in §6 is not falsifiable as stated.** "methods that protect
  activation-covariance principal directions are **partly** protecting directions that fine-tuning
  would not have moved and that downstream layers barely read" — "partly" admits no measurement that
  could refute it, and no threshold or estimand is given. Name the number: the overlap between FORA's
  Q and this paper's avoided band, and the value below which the prediction is dead.
- **§5's "near parity off the read path"** covers 0.87× and **0.74×**. 0.74 is a 26% attenuation on
  the off-path control — a quarter of the on-path effect, not parity. "Rises toward parity" (§5's own
  wording) is right; R5's "near parity" is not.
- **Clean bills worth recording, since each was a live attack.** (i) The layer-0 energy-match failure
  biases E/C by ≲0.002 on 2.902 — the attack does not land (computed in T1-NOTE). (ii) The
  unmatched-null and matched-null readings genuinely do come from one run of one instrument, one
  corpus (`wikitext-103-raw-v1:test@b08601e0 98×512`), one anchor (`ppl_none` 22.0297 inside the
  frozen [18,28] band) — R2's strongest structural claim holds. (iii) `amundsen_review_rederivation.json`
  independently re-derives AM-1 E/C, AM-1b S/C and AM-3 ρ to the last digit. (iv) The four `†`
  markers are honest: two paths are live in S3 right now, and Appendix F's self-corrections (79/79
  not 75/75; the −412 z was one matrix's value — verified, it is q_proj L0 at k=8; the 114× row was
  a q/k-shared statistic; the 17/18 was the energy-carrying-layer count, and
  `below_random_floor` = 1 confirms it) are all correct at the artifact.

---

## Recommended blocking set before submission

1. **T1-B1** — remove the inverted width-trend claim from §2/R1; re-report the effect as real/null.
2. **T1-B2** — label ΔNLL vs Δppl on every cost row; fix Appendix E's coincidence paragraph and the
   "2.90× against 4.96×" comparison.
3. **T1-B3** — replace §2's three O2 numbers with O1's own, or drop §8's one-object claim for §2.
4. **T3-B1** — fix the reader-gain definition sentence (abstract and §5).
5. **T3-B2** — make the VOID token travel into the abstract and R3, and stop saying "replicates".
6. **T2-B1** — remove `sun2024massive` from the §6 re-pricing sentence.
