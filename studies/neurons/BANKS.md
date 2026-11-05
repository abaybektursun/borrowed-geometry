# Banks of the clean-neuron line

Written 2026-11-04 from the committed verdicts' `inputs` blocks and the operations records under `infra/aws_pg/operations/`. One row per bank. S3 paths are under `s3://pg-lineage-769063704696/` (written `S3:` below). "Committed" is the size of the files in git; "local" is the size of the copy in the main worktree, which also holds files that are not in git. A sha is given where a verdict records one; every items sha below was checked against the committed file on 2026-11-04 and agrees. No S3 listing was made for this file (no AWS call), so S3 sizes are given only where an operations record states them.

## Shared upstream banks (read by many studies)

| bank | local path | S3 path | size | sha recorded | read by |
|---|---|---|---|---|---|
| W1 corpus (OLMo-3 tokenised text, document offsets) | none (was `../interp_research-neurons-harvest/bank/neurons/w1/q4b/1/out/corpus/corpus`, gone) | `S3:results/neurons/w1/q4b/1/out/corpus/corpus` and the copy `S3:results/mdl/neurons/w1/q4b/1/out/corpus/corpus` | not recorded | none | reuse `sameweights/verdict_sameweights.json` (`doc_offsets.npy`); the mechanics screen job and instruments E1b job (`--corpus`) |
| harvest grid: every neuron's 50 strongest passages at 16 OLMo-3 checkpoints | none | `S3:results/neurons/w3/grid/1/out/` and `S3:results/mdl/neurons/w3/grid/1/out` (`poles.json` beside it) | not recorded | none | the mechanics screen (`--bank .../t15_step1413814`); the reuse item builders; reuse SPEC12's harvest |
| explanation bank, W4 clusterer output on O7 | none (was `../interp_research-neurons-explain/bank/w4/o7_s_v2/explain`) | `S3:results/neurons/w4/o7_s_v2/explain/` | not recorded | none | reuse `lowlayer/verdict_lowlayer.json` (gate `dating_known`) |
| explanation bank, W5 verdict (the already-clean unblind) | none (was `../interp_research-neurons-explain/bank/w5/verdict`) | `S3:results/neurons/w5/` | not recorded | `verdict/metrics.json` a95bfa57bfe65246b00950d094f9fee5e87743ec2945296d1337b59a1e717e16 (already-clean RESULTS line 3); `samples/q1_G4_poles.jsonl` 9bb8deba3fd63a5f…, `samples/q1_Q4B_poles.jsonl` 6c05449674735ddd… (neuronoff verdicts) | every number of `studies/already-clean/results/RESULTS.md`; neuronoff `verdict_G4*.json`, `verdict_Q4B*.json`; reuse `lowlayer/verdict_lowlayer.json` |

## Study banks

| bank | local path | S3 path | committed / local | sha recorded | read by |
|---|---|---|---|---|---|
| neuronoff G4 run | none (was `../interp_research-neuronoff/bank/off/g4/1/out`) | `S3:results/neurons/off/g4/1/` | not recorded | 206 per-file sha256 in the verdict's `inputs` | `neuronoff/results/verdict_G4.json`, `verdict_G4_v2.json` |
| neuronoff Q4B run | none (was `../interp_research-neuronoff/bank/off/q4b/1/out`) | `S3:results/neurons/off/q4b/1/` | not recorded | 161 per-file sha256 in the verdict's `inputs` | `neuronoff/results/verdict_Q4B.json`, `verdict_Q4B_v2.json` |
| neuronrw runs | none | `S3:results/neurons/rw/` | not recorded | none | `neuronrw/results/verdict_arm*.json` (no `inputs` block) |
| UNITE inputs and arms | `studies/unite/results/j1`, `j4` | `S3:results/unite/` (RESULTS: bucket root `B`); inputs `B/inputs/7076e7e5407b/` | 0.2 MB, 1.9 MB / same | freeze items `7076e7e5407b` (`verdict_gradient.json → freeze.items`) | `unite/results/j4/verdict_direct.json`, `verdict_gradient.json` |
| REUSE sniper | `studies/reuse/results/sniper/1`, `sniper/2` | `S3:results/reuse/sniper/1/`, `sniper/2/` | 0.1 MB, 0.7 MB / same | none | `reuse/results/primary/verdict.json`, `amend2/verdict2.json` (`s3_run`) |
| REUSE primary | `studies/reuse/results/primary/1` | `S3:results/reuse/primary/1/` | 1.1 MB / same | items `primary_items.json` 82bb936e2da57e77… | `primary/verdict.json`, `amend2/verdict2.json`, `phase0/verdict_relatedness.json`, `amend2/judge*/verdict_judge.json`, `birth/verdict_birth.json` (`primary_run`) |
| REUSE amendment 2 | `studies/reuse/results/amend2/1` | `S3:results/reuse/amend2/1/` | 1.9 MB / same | items 82bb936e2da57e77… | `amend2/verdict2.json` |
| REUSE SPEC A/B | `studies/reuse/results/ab_sniper/1`, `ab_primary/1` | `S3:results/reuse/ab_sniper/1/`, `ab_primary/1/` | 0.2 MB, 2.9 MB / same | items 82bb936e2da57e77… | `ab_primary/verdict_heads.json` |
| REUSE SPEC3 reader batches | `studies/reuse/results/phase0/{coherence,relatedness}/` | none (API batches) | in git | none | `phase0/verdict_coherence.json`, `verdict_relatedness.json`; instruments `e0/verdict_e0.json` and `e3r/verdict_e3r.json` (known number) |
| REUSE SPEC4 birth | `studies/reuse/results/birth/1` | `S3:results/mdl/mendeleev_reuse_birth/cells/birth/` (vast.ai rental, verified copy) | 5.6 MB / same | items `birth_items.json` 918c94abe22c0a78…; `verdict_birth.json` 5e16a6a5bbda3b4e… (as read by SPEC10, SPEC11) | `birth/verdict_birth.json`; `dating/verdict_dating.json`, `amend5b/verdict_dating.json`, `sameweights`, `sharedinputs`, `sharedbirth` verdicts (`birth_verdict`, `birth_run`) |
| REUSE SPEC5 dating | `studies/reuse/results/dating/1`, `dating/2` | `S3:results/reuse/dating/1/`, `dating/2/` | 25.8 MB, 12.4 MB / same | items `dating_items.json` bbe55a410bd874ac… | `dating/verdict_dating.json`, `dating/amend5b/verdict_dating.json`; `lowlayer/verdict_lowlayer.json` (`deeper_SPEC5`) |
| REUSE SPEC6 generic | `studies/reuse/results/generic/1/generic/t15` | `S3:results/reuse/generic/1/` (`falls/`, `prebirth/` on S3 and local only) | 28.3 MB / same | none | `generic/verdict_generic.json`; `sameweights` (`spec6_bank`), `sharedinputs` (`spec6_falls`) |
| REUSE SPEC8 birth object | `studies/reuse/results/birthobject/1` | `S3:results/reuse/birthobject/1/` | 44.2 MB / same | items `birthobject_items.json` f31c40420c0bf7fa… | `birthobject/verdict_birthobject.json` and its `code_line_095` and read-rerun copies |
| REUSE SPEC9 same weights | `studies/reuse/results/sameweights/1` | `S3:results/reuse/sameweights/1/` | 9.2 MB / same | items 918c94abe22c0a78…; pg git c8e565d1434a | `sameweights/verdict_sameweights.json` |
| REUSE SPEC10 shared inputs | `studies/reuse/results/sharedinputs/1` | `S3:results/reuse/sharedinputs/1/` | 26.0 MB / same | items 918c94abe22c0a78…; pg git a60f97e01ee5 | `sharedinputs/verdict_sharedinputs.json` |
| REUSE SPEC11 shared birth | `studies/reuse/results/sharedbirth/1` | `S3:results/reuse/sharedbirth/1/` | 29.1 MB / same | items 918c94abe22c0a78… | `sharedbirth/verdict_sharedbirth.json` and its read-rerun copy |
| REUSE SPEC12 low layers | `studies/reuse/results/lowlayer/1` | `S3:results/reuse/lowlayer/1/` | 9.7 MB / same | items `lowlayer_items.json` 8e1475121fef43c1…; poles `lowlayer_poles.json` 613107792778ba03…; pg git 78d0ff61139f (T_0) | `lowlayer/verdict_lowlayer.json` |
| ALWAYSON background | `studies/alwayson/results/1` | `S3:results/alwayson/1/`; inputs `S3:results/alwayson/inputs/` | 3.5 MB / same | items `alwayson/inputs/items.json` 4c764a7f152aa3ad… | `alwayson/results/verdict/verdict.json` |
| ALWAYSON edit | `studies/alwayson/results/edit/1` | `S3:results/alwayson/edit/1/` | 45.2 MB / same | items ce9df361a270f7d7…; ten edited-weight sha256 (`reported.weights`) | `alwayson/results/edit/verdict_edit.json` |
| INSTRUMENTS E0, E0b, E3r reader batches | `studies/instruments/results/{e0,e0b,e3r}/{explain,keys}/` | none (API batches) | in git | per-file sha256 in each verdict's `inputs.artifact` | `e0/verdict_e0.json`, `e0b/verdict_e0b.json`, `e3r/verdict_e3r.json` |
| INSTRUMENTS E1 | `studies/instruments/results/e1/1/t15` | `S3:results/instruments/e1/1/` | 3.4 MB / 23.6 MB | items `e1_items.json` 21b132a08479ca6e…; E1 metrics 9e7acee8f75487ec… (as read by E6c) | `e1/verdict_e1.json`; `e5/verdict_e5.json`, `e6/verdict_e6c.json` |
| INSTRUMENTS E1b | `studies/instruments/results/e1b/1` | `S3:results/instruments/e1b/1/` | 4.7 MB / 35.0 MB | items `e1b_items.json` 4f17d05861cbbf07… | `e1b/verdict_e1b.json` |
| INSTRUMENTS E2 | `studies/instruments/results/e2/1`, `1_m2`, `1_m3` | `S3:results/instruments/e2/1/`, `1_m2/`, `1_m3/` | 2.0, 0.1, 0.1 MB / 72.6, 61.0, 60.3 MB | items 5e297bc722a302b5…; the verdict names `results/e2/bank`, which is not on disk | `e2/verdict_e2.json` |
| INSTRUMENTS E3 | `studies/instruments/results/e3/1` | `S3:results/instruments/e3/1/`; inputs `S3:results/instruments/e3/inputs/` | 0.4 MB / 194.5 MB | items `e3_items.json` 5914e374ab73558d…; metrics 24b6a2863631f9cb…; partitions 5ca20b5cce79857a… | `e3/verdict_e3.json` |
| INSTRUMENTS E3r items | `studies/instruments/inputs/e3r_items.json` | none | 2.9 MB in git | 41790201f0e80085… | `e3r/verdict_e3r.json` |
| INSTRUMENTS E4 | `studies/instruments/results/e4/1/t15` | `S3:results/instruments/e4/1/` | 1.0 MB / 6.6 MB | items `e4_items.json` 60d6279b8ae2371e… | `e4/verdict_e4.json` |
| INSTRUMENTS E5 | `studies/instruments/results/e5/1` | `S3:results/instruments/e5/1/` | 2.9 MB / 29.2 MB | items `e5_items.json` 4a0ee5bfb74a7ec2…, `e1_items.json` 21b132a08479ca6e… | `e5/verdict_e5.json` |
| INSTRUMENTS E6c | `studies/instruments/results/e6c/1/t15` | `S3:results/instruments/e6c/1/` | 0.5 MB / 15.5 MB | items 21b132a08479ca6e…; null lines `results/e5/marked_null_lines.json` | `e6/verdict_e6c.json` |
| INSTRUMENTS E6b | none yet | `S3:results/instruments/e6b/1/` | running on 2026-11-04 | none | no verdict yet |
| MECHANICS screen run 1 | `studies/mechanics/results/screen/1` | `S3:results/mechanics/screen/1/out/` (440.8 MB, mechanics README) | 337.2 MB (3,494 context files) / 337.2 MB plus 105.6 MB of npz not in git | `metrics.json` 2014d1aa36805587…, `signatures.npz` 6ecae4ea099a2d95…, `heads.npz` 7b191573d6f949b1…, `families.json` 4d71a6da452c85c6…, `flagged.npz` 1fccd24badeaf3cd…, `contexts/flags.npz` 294ef12c25c06bcc…; audit `audit_poles.json` 7cb482ec804e3724…; script bbedd1174560b732… | `mechanics/results/screen/1/verdict_mechanics.json` |

## Notes

- The already-clean study, neuronoff and the REUSE SPEC12 harvest read banks that are no longer on local disk; their numbers can be checked only after an S3 pull. `tools/check_results.py` therefore cannot resolve the numbers of `studies/already-clean/results/RESULTS.md` (every one comes from W5's `metrics.json`) and they carry `<!-- ref: none -->`.
- The E2 verdict's `inputs.bank` (`results/e2/bank`) does not exist in any worktree; the E2 generations sit in `results/e2/1*/` and on S3.
- Prefixes not found in an operations record but named in a RESULTS file: `reuse/sniper/1`, `reuse/sniper/2` (reuse README), `reuse/birth/1` (vast.ai, reuse RESULTS SPEC4 header).
