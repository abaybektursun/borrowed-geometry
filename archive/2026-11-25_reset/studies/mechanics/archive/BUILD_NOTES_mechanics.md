# BUILD_NOTES_mechanics (builder, branch research/mechanics, 2026-11-04; SPEC §2, §3, §8 and amendments 1, 2, 5 to 8 before freeze 1)

## What was built
- `infra/pg/mechanics.py`: the instrument, with `selfcheck()` on tiny tensors. It holds the sampling vocabulary (non-special ids, zero-count ids and the corpus's 1,000 most frequent ids removed), the seeded sequences of §2 and the narrow-set labels with their permuted copies, plus the hooks: `tap` on the down_proj input, `attn_tap` on the attention weights, `o_tap` on o_proj's input, `ablate` (zeroes head slices before o_proj) and `write_neuron`. The fp32 accumulators are `PosSum` (per-position sums of a and |a|), `Between` (the T and U variance ratios), `HeadScore` (the prefix score) and `CopyScore` (amendment 2). It also computes E, E_early, P, F, the q999 scale, the lines, the families, the layer-matched draw, the repeat flag and the weight side directly in fp32 (mean, std / norm, skew, kurtosis).
- `infra/aws_pg/jobs/mechanics_screen.py`: the job. The order is weights, scale, known activation, identity, ablation identity, passes (repeated, A, B, narrow, natural), heads, signatures, ablations (induction, random, negative-copy), detector, families, contexts, samples. It rewrites `metrics.json` after every step, uses eager attention throughout, and keeps no per-position activations.
- `infra/aws_pg/jobs/mechanics_dryrun.py`: the dry run. It builds a tiny random Olmo 3 and a tiny bank harvested with neurons_harvest's own LayerState and write_layers. A planted copying induction head is patched into eager attention as a stand-in with the real hook points. Run A is planted and run B is not. It recounts every signature, the head scores and the copying scores from stored activations in float64.
- `studies/mechanics/scripts/verdict_mechanics.py`: the scaffold. It has the bank reader, the gate readers and `--failing-input`. R1 to R5 raise NotImplementedError for the analyst. Full dry-run stdout: `results/dryrun/dryrun_mechanics_stdout.txt`.

## Dry run (`PYTHONPATH=. <harvest venv python> -m infra.aws_pg.jobs.mechanics_dryrun --out <dir>`), printed lines verbatim (the per-step `[mechanics] ... done` lines omitted)
```
SELFCHECK: mechanics.selfcheck passes {'between_pure': 1.0, 'between_noisy': 0.9707762502533369, 'scale': [0.5, 3.0], 'copy': [1.8471707304318745, -1.8471707304318745], 'layer_matched': [(0, 3), (0, 24), (0, 26)]}
RUN A (planted head [1, 0], 6-layer bf16 Olmo 3, 16 rows per set): status done, 36 forwards, 48916 tokens; families {'induction': 10, 'position': 10, 'token': 10, 'prevtoken': 10, 'first': 10, 'unexpected': 0, 'random': 10}; lines E 0.0724, P 0.0534, T 0.0251, U 0.0240, F 3.0000
  GATE known_activation: value 1.42e-03 (line 0.05) pass True; failing input (the next pole's bank (cyclic)) 9.99e-01 fails True
  GATE identity: value 0.00e+00 (line 1e-06) pass True; failing input (neuron (3, 0) written: + s_k at every position) 3.77e-01 fails True
  GATE scale: 768 scales read, 2 excluded [[2, 5], [3, 7]], NaN at excluded True; natural exceedance median 0.0005, mean 0.00049 (expected at most 0.001); pass True; failing input none
  GATE ablation_identity: value 0.00e+00 (line 0.0) pass True; failing input (all 4 heads of layer 1 ablated) 2.78e-01 fails True
  GATE detector: top head [1, 0] score 0.895 E_top 0.3393 (line 0.3) pass True; failing input (pass 2 shuffled) score -0.000 E_top 0.0747 fails True
  GATE samples: lines {'sequence': 10, 'natural': 2, 'pole': 5} want {'sequence': 10, 'natural': 2, 'pole': 5} pass True; failing input the file missing (LAYOUT line)
SAMPLING: {'n_nonspecial': 342, 'n_zero_count': 19, 'n_top_excluded': 10, 'n_top': 10, 'n_top_special': 0, 'n_sampling': 313, 'top_count_cut': 190, 'min': 4, 'max': 344, 'rule': 'ids below len(tok), not added tokens, non-zero count in the corpus tokens.npy, not among its n_top most frequent ids (amendment 5)'}; V equals the recount True; ids drawn outside V: 0
HEADS: induction (1, 0) prefix 0.895 copy 2.14e-03, (4, 3) prefix 0.001 copy 3.86e-04, (2, 3) prefix 0.000 copy 8.32e-05 ...; negative copy (4, 1) prefix 0.002 copy -2.08e-05, (4, 2) prefix 0.001 copy -3.46e-04, (2, 2) prefix 0.001 copy -5.91e-08 ...; 12 of 24 heads copy positively; largest copying score at (1, 0)
RECOUNT (float64 from stored activations vs the job's accumulators; max relative difference): E 7.2e-08, E_null 1.5e-07, E_early 3.5e-07, E_early_null 2.0e-07, P 6.3e-08, P_null 6.8e-08, T 2.4e-06, U 2.7e-06, T_null 2.9e-06, U_null 2.5e-06, R 5.7e-08, F 6.2e-08, wu_std_ratio 2.4e-07, wu_kurtosis 4.6e-07, wu_skew (absolute) 2.2e-07, head_score 2.0e-08, copy 9.2e-09
SCALE: neuron [2, 5] (q999 (0, 0) in the bank): valid False, every signature NaN True, in families []
SCALE: neuron [3, 7] (q999 (nan, x) in the bank): valid False, every signature NaN True, in families []
LAYOUT: verdict_mechanics.load_bank reads 37 signature arrays, 59 flagged neurons, 118 poles (118 context files, repeat flags 2354 of 5900); gate readers {'known_activation': True, 'identity': True, 'scale': True, 'ablation_identity': True, 'detector': True, 'samples': True}; failing inputs read as passing {'known_activation': False, 'identity': False, 'ablation_identity': False, 'detector': False}; samples gate on a copy without the file: {'pass': False, 'reason': 'samples/mechanics.jsonl missing: every rule cancelled'}
RUN B (no planted head): known_activation pass True; identity pass True; scale pass True; ablation_identity pass True; detector pass False; samples pass True; detector top head [3, 3] score 0.0018 (line 0.3)
ESTIMATE: 4052 rows of 257 tokens + 48 known prefixes = 1.09 M tokens; forwards 2.3 min at half E1's measured rate (7952 tokens/s full-depth, an assumption), x1.5 for eager attention, the accumulators and the copying score; + 2 min weight side (580 TFLOP fp32), 3 min contexts, 5.5 min download, corpus and load (E1: 162 s + 125 s), 4 min boot: about 18 min end to end, 0.30 GPU-h
MECHANICS_DRYRUN_OK
```
In the dry run the first induction head is the planted one, and that head also has the largest copying score. The model without a plant fails the detector gate (score 0.0018).

## Deviations and readings of the spec (as amended)
1. **Eager attention for every forward**, not only the head-score and ablation passes. The E^abl / E ratio and the ablation identity must compare forwards that run the same attention code. The known gate therefore compares eager activations against the sdpa-harvested bank.
2. **Known gate.** It uses the spec's units: median |diff| / median |topk.a| ≤ 0.05. E1b's units (/ max, line 1e-2) are reported beside it. The poles are + poles at layers 2, 16 and 30, with neurons drawn by default_rng(13).
3. **The ablation identity runs before the passes**, on the first 64 repeated rows, in the same batches. Its failing input ablates all heads of layer 8 (L/4), because the top head's layer is not known yet. An inexact identity therefore stops the job within seconds.
4. **The ablated E values use the unablated D_A.** E_abl, E_rand and E_neg come from ablating the repeated set only, as §2 words it.
5. **P null.** The 256 positions are permuted into the bins (default_rng(10)). Permuting the 8 bin means alone would leave max − min unchanged.
6. **Lines.** P, T and U use the 99.9th percentile of their null over the valid neurons, with no floor. E has the floor 0.2 and F the fixed line 3.
7. **Copying score (amendment 2).**
   - The path includes the gains g_final · g_attn,l. The positive per-position 1/rms factors are left out.
   - It is scored at the 126 pass-2 positions of the prefix score. The 32 random ids are one fixed draw from V (default_rng(15)).
   - Negative-copy heads are the top 8 by prefix score among heads with copy < 0.
8. **The top-1000 exclusion** ranks all ids by corpus count, special ids included; the count of special ids among them is recorded as n_top_special. s = np.maximum of the two pole values, so a NaN in either pole excludes the neuron.
9. **E_early** compares pass-2 positions 128 to 143 against the full pass-1 baseline (0 to 127). A and B use the same positions.
10. **Natural windows** also give R_nat and a reported check of s: the share of tokens with |a| > s, expected ≤ 0.001. The samples add 2 natural windows. The 5 named neurons are the tops of E, P, T, U and F.
11. **Repeat-flag window.** It is the 256 tokens ending at the marked token, inside its harvest window, which is what the model saw. The text comes from `neurons_harvest.context` and can start before that window.
12. **Weight side** is computed directly over the full vocabulary, not in closed form, so that skew and kurtosis are available. Kurtosis is m4/m2², normal = 3.

## Open questions
1. **P, T, U lines.** With no floor, about 352 valid neurons clear each line by chance. `counts.N_X_null` records that count. The "unexpected" family and R4's "any flag" inherit these chance flags. Freeze a floor, or use the null's maximum instead?
2. **Ablation identity tolerance.** It is exact (tol 0) and asserted. E1's identity arm read 0.0 on the GPU with identical batches. Keep it exact, or allow 1e-6?
3. **Detector.** It is recorded, not asserted. Its pass condition uses the top head's score minus its own mean on A.
4. **Pole samples.** The 5 samples take families round-robin in the order induction, position, token, prevtoken, first, unexpected, random. So "unexpected" appears only if an earlier family is empty.

## npz layout (every field in the scaffold's docstring)
`signatures.npz` [32, 11008]: s, valid, E, E_null, E_early(_null), E_abl, E_rand, E_neg, P(_null), T(_null), U(_null), R, R_nat, exceed_nat, F, w_norm, wu_{mean, std_ratio, skew, kurtosis}(_eff), D_rep, D_A, D_B, D_rep_{abl, rand, neg}; [32, 11008, 8] bins_{rep, A, B}. `heads.npz`: score (prefix), copy, repeated, A [32, 32]; top, negative, random (layer, head); copy_rand_ids. `families.json` (lines, counts, 7 families of [layer, neuron]); `flagged.npz` (per-position means, idmean, prevmean, member); `contexts/flags.npz` (pole, tok, a, repeat [m, 50]); `contexts/<pole>.jsonl` (text, window_ids, rank, repeat); `samples/mechanics.jsonl`, `samples/known_activation.json`.

## Lane: AWS g6e.2xlarge (fallbacks g6e.4xlarge, g6e.xlarge), expected about 18 min end to end, 0.3 GPU-h
Vast H100 not chosen: the lane's ceiling is closed ($35.69 of $42 spent; it needs the owner's top-up, `budget.json` and an image rental whose loading has wedged before, D15), unlikely within 10 min, and the forwards are only 3 to 4 min, so an H100 saves at most about 2 min. Peak GPU memory about 30 GB (weights 14.6, Between accumulators 11.5). Launch when told, from this worktree: `ln -s ../interp_research-reuse/.pgvenv .pgvenv` (the wrapper needs it at the root), then `./infra/aws_pg/pg run infra.aws_pg.jobs.mechanics_screen --args " --t T_15 --revision stage1-step1413814 --corpus s3://pg-lineage-769063704696/results/mdl/neurons/w1/q4b/1/out/corpus/corpus --bank s3://pg-lineage-769063704696/results/neurons/w3/grid/1/out/t15_step1413814" --no-weights --budget-min 120 --type g6e.2xlarge,g6e.4xlarge,g6e.xlarge --s3-prefix results/mechanics/screen/1 --detach --json` (prefix checked empty).
