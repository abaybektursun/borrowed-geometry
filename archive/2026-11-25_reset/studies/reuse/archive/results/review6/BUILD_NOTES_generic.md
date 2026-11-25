# SPEC6 build notes (builder, 2026-11-02)

Built on branch `research/normheld` against `SPEC6_generic.md` at `74d816774` plus the coordinator's W1 addition (reuse worktree `a474582ef`, read, not merged here). Where the spec cannot be built as written, the nearest build that keeps the gates and rules readable is described below. Nothing here changes a frozen file.

## Not buildable as written

1. **Known number (a), failing input "SPEC4's T_14 bank".** SPEC4 has no T_14 load (its loads are T_5 to T_13 and T_15). The failing input used is SPEC5's dating bank at T_14 (`results/reuse/dating/1/out/t14/dating/<case>.npz` on S3): a_P at T_14 on the same 150 cases' J contexts. All 150 cases' J contexts were checked present there, and SPEC4's T_15 falls npz hold the items' J contexts exactly. The job fetches both banks before any forward and stops if a context is missing.
2. **"20 contexts and one case"** (held identity, held completeness). A case has at most 12 J contexts. The 20 contexts are the first primary case with L ≥ 2: its J contexts, then its O* contexts, first 20. The held identity gate also reads the identity-held arm of every case, split and pair (every context of the load); its value is the maximum over both.
3. **Held completeness, "1e-4 relative" with "recomputed in fp32".** The norm returns its fp32 result cast to the model dtype. A bf16 output against an unrounded fp32 expectation differs by up to 2^-9 ≈ 2e-3 relative, over 1e-4 by construction. The probe casts the fp32 expectation (weight ⊙ y_ablated ⊙ inv_clean, inv recomputed by the probe from the clean forward) to the output dtype before comparing. The statistic is the maximum over ablated layers, contexts and positions at or after the window start of max|out − expected| / max|expected| per position. The set is the case's own set ranked without exclusion, so the divisor moves and the failing input (the free-scale output) can fail.

## Readings chosen where the text allows two

4. **Module.** §9 says to extend `infra/pg/reuse_birth.py`; that file is SPEC4's frozen instrument, so the additions are in a new `infra/pg/reuse_generic.py`, which imports it unchanged.
5. **Pairs, "own and cross (both sides)".** Read as the sets of both sides (own D(side 1), cross D(side 2)) read on side 1, which is the null's construction (§2). Side 2 is not read.
6. **Room failing input, "the labels of own and cross shuffled within pair".** Built literally, offline: in each pair the labels own and cross are swapped with probability 1/2 (`numpy.random.default_rng(0)`, pairs in sorted order) and the p95 of null′_1%_held is recomputed. SPEC4's room failing input instead re-read shuffled side labels; that version would cost about 2,000 more forwards and is not built.
7. **N1 to N3 statistic.** The rule reads the tercile-weighted median of the per-pair differences, bootstrapped over pairs within tercile (verdict2.planted_ref on the differences). The difference of the two weighted medians is reported beside N1.
8. **Live set.** SPEC4's cancel rule applied to this load's free-scale own′ and random′. The count cancelled under the held scale is reported.
9. **W1 failing input.** The ω ranking of the next live case in item order with layer ≥ L and another neuron, restricted to layers below L. The flag `--failing-input w1_shuffled` reads W1 on that ranking. It counts as failing as it must when W1's median is under 0.06 and reads "H_weights refuted". W1 has no gate of its own; the shuffled control is reported beside W1 in every run.
10. **Part A loads.** loadsG and loadsU are banked on the J side only, as SPEC4 banks them. They are weights, so they are the same for O*. W1's O* reading uses the J-side ω.
11. **Single-largest-member arm.** §6's definition: the member with the largest |ā| in the unexcluded cross set. It is read for every pair, also when the set holds no B_t member. The members-alone arm is not read for a pair whose unexcluded cross set holds no B_t member (`members_read` false in metrics.json).
12. **§8, "own′ and ceiling′ under 3% reported".** §3 reads no case or ceiling split under 3%. The verdict reports the pairs' own fall under each exclusion instead.
13. **Statistics over the bank** (the nulls, known number (c), the positive control, the room, the cancel share) are computed in the verdict, not in the job's metrics.json. The job's metrics.json holds held identity, held completeness, known numbers (a) and (b), the free identity gate, exclusion per cut and memory, each with its failing input and identity values.
14. **§7 rows** are embedded in the verdict and not asserted verbatim against the spec, because the spec changed during the build. The rows are copied from the reuse worktree's `a474582ef`. A verbatim check can be added at freeze.
15. **Step name** `generic/t15`, so the pipeline writes `out/generic/t15/`. The verdict's `--run` is the directory that holds `t15/`.
16. **Exclusion gate failing input.** The unexcluded pair sets checked against B_t: at least one member must be found. The sanity check found 10 to 131 per load.

## Instrument facts checked

- `Olmo3RMSNorm.forward` (transformers 5.20.2 in the harvest venv) computes in fp32 and casts to the input dtype. The held hook uses the same operations in the same order, so the empty set is exact. The class carries `@use_kernel_forward_from_hub("RMSNorm")`. `neurons_harvest.load_model` does not pass `use_kernels`, so the Python forward runs. A fused kernel would make the held identity gate fail before the units start.
- Arm counts at T_15, from the items, SPEC4's T_15 foreign.json and cap 12: about 37,900 readouts and 8,300 captures, with 11.1 M tokens forwarded. SPEC4's T_15 load forwarded 6.8 M tokens in 1,073 s.
