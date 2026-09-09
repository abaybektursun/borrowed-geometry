# Critic brief — what a different model must check before DEPTHANCHOR closes

The repo rule this exists for: *"A different model reads the artifacts before any result is closed."* The
critic's job is not to agree; it is to find the number that is wrong, the gate that could not have fired,
and the sentence the artifact does not support.

## What you are given

- `studies/depthanchor/SPEC.md` — §1–§12 the pre-registration, §13 the amendments A0–A12 with their reasons.
- `studies/depthanchor/JOURNAL.md`, `CLAIMS.md`, `results/RESULTS.md`, `results/verdict.json`.
- The banked artifacts under `s3://pg-lineage-769063704696/results/depthanchor/**/out/` — `metrics.json`
  per session plus `records.json`, `diagnostics.json`, `aggregate.json`, `freeze.json`, `samples.json`,
  `code_ladder.json`, `orientation.json`, `camera_bank.json`, `g0_rows.json`, `fidelity_rows.json`,
  `per_cell_maps.json`, `loop_rows.json`, `rollouts.json`, `films.npz`, and the figures.
- The code: `infra/pg/depthanchor_{core,cells,frames,model,libero,figures}.py`,
  `infra/aws_pg/jobs/depthanchor_*.py`.

Read with `aws s3 cp … - --profile fuelos --region us-east-1`. **Never** read `job.log` (multi-MB).

## The eleven checks

1. **Recompute the headline from `records.json`, not from `aggregate.json`.** Take the primary Δ
   (`delta_norm_cont`), rebuild the per-frame tables yourself, and reproduce: the frozen margin `m`, the
   median Δ_shuffle / C(f), the paired target-minus-background at |k| = 8, and the room ratios. A
   difference beyond floating point is a finding.
2. **Could each gate have failed?** For G0, G1, G2, G3, G4a, G4b: find the registered input that makes it
   fail and check that the artifact records that control firing. G3 must show a transposed-camera control
   at a large pixel error; G4b must have all three branches reachable. A gate with no failing input is a
   defect however green it reads.
3. **Is the label the rules produced, or the one someone wanted?** Walk §6 rules 1, 2a, 2b and 4 by hand
   against `aggregate.json` and confirm the label. Check specifically that rule 1's amended form (A11)
   was applied and that `read_positionally` is what gates rule 2.
4. **Open the samples.** `samples.json` carries real prompts, states, token ids and both action chunks for
   banked frames. Check that the injected grid appears in `generated_token_ids`, that `n_tail_tokens`
   matches the reference, and that the actions are in a plausible LIBERO delta-pose range.
5. **Cross-session reproducibility.** `contrast/…/metrics.json` `stages.cross_session` should show the
   model's own grid identical to the gate session's on every frame and the reference drift under 1e-4. If
   not, the merged aggregation compared two different models.
6. **Power.** `aggregate.json` `power` gives each paired interval's half-width against the depth-ablation
   ceiling and the seed floor. For every null clause in the prose, check that the resolution is stated
   and that no null is reported as an absence when its half-width exceeds the depth channel's range.
7. **Units.** Every Δ in the prose must say normalized-or-robot and which dimensions. Δ_z must be robot
   units (the three normalized translation dimensions have different scales). Check A2/A3 were honoured.
8. **The three vertical conventions (A7).** `orientation.json` carries `opengl`, `depth_flip` and
   `render_flip`. Confirm the pack used `render_flip` for its cell rows and `opengl` for its projection,
   and that the closed loop used the same. A mirrored grid would leave every number plausible.
9. **The closed loop.** Check `edits_not_completed` per arm (an arm that fell back to the model's own grid
   on many steps is not that arm), `done_flag` vs `check_success` disagreements, and that C-normal
   reproduces the released card within its Wilson interval.
10. **Figures against numbers.** Every figure's title states a finding: check each against
    `aggregate.json`. Confirm the figures were regenerated after the last correction (compare timestamps).
11. **Is it already published?** The claim is about MolmoAct2-Think's depth prefix. Search for prior work
    that already made it — depth-token ablation, adaptive-depth staleness, action-expert conditioning
    ablations — and say whether this is novel, a relabel, or a confirmation.

## What to return

A list of findings, each as: the claim, the artifact path and key, what the artifact actually says, and
whether it changes the label. Then one line: does the study close as written, close with corrections, or
not close. Do not fix anything; report.
