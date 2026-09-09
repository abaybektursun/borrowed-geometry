# DEPTHANCHOR — is MolmoAct2-Think's depth map load-bearing or decoration?

**Status: executing.** Read [`SPEC.md`](SPEC.md) first — §1–§12 are the pre-registration, §13 the
amendments made before the freeze. [`JOURNAL.md`](JOURNAL.md) is the running record and holds the
predictions, written before each unblinding. [`CLAIMS.md`](CLAIMS.md) is one line per load-bearing claim.

The question: before every action, the checkpoint generates a 10×10 grid of 128 learned depth codes and
the action expert conditions on it. The paper calls it "an interpretable intermediate prediction" and
reports no ablation, corruption or steering of it. Does the action expert read it as a map (H_geo), as an
undifferentiated signal (H_gate), or not at all (H_epi)?

## Layout

| path | what |
|---|---|
| `SPEC.md` | the pre-registration and its amendments |
| `JOURNAL.md` | date · what changed · why · what is open; predictions before unblinding |
| `CLAIMS.md` | the claims record |
| `results/<cell>/<n>/out/` | `metrics.json` and every banked artifact, one directory per launch |
| `results/figures/` | F1–F9, regenerated after the adversarial audit |
| `results/INSTRUMENTS.md` | what each instrument is against, and the four measured conventions — outcome-independent |
| `handoff/` | one file per session: cells run, unrun, parked, and the next command |

## Code

| module | role |
|---|---|
| `infra/pg/depthanchor_core.py` | pure numpy: units, the nine edits, the projection, the statistics, the gates, the §6 decision rules. `python -m infra.pg.depthanchor_core` is its self-test |
| `infra/pg/depthanchor_frames.py` | the 120-frame pack, drawn from one master seed |
| `infra/pg/depthanchor_model.py` | the actor over `predict_action`, the released VQ-VAE and Depth-Anything, the depth-gate readouts |
| `infra/pg/depthanchor_libero.py` | the LIBERO environment, the camera bank, the closed-loop arms |
| `infra/pg/depthanchor_cells.py` | the cells and the aggregation into the decision |
| `infra/pg/depthanchor_figures.py` | F1–F9 |
| `infra/aws_pg/jobs/depthanchor_figures.py` | redraws every figure and the gallery from banked artifacts only |
| `infra/aws_pg/jobs/depthanchor_dryrun.py` | the offline gate: the whole pipeline minus the model forward, with planted physics the rules must recover |
| `infra/aws_pg/jobs/depthanchor_preflight.py` | ten stages: env, camera bank, G3, the frame pack, the model, latency, G0, G1/G2, G1B, and the closed-loop known number |
| `infra/aws_pg/jobs/depthanchor_gates.py` | O-seed, O-ceiling, O-shuffle, the gate cells, the room checks, the frozen margin |
| `infra/aws_pg/jobs/depthanchor_contrast.py` | O-target-k, O-bg-k, O-random-k, O-const, O-cell, and the unblinding |
| `infra/aws_pg/jobs/depthanchor_loop.py` | the seven closed-loop arms |
| `infra/pg/vendor/molmoact2/` | Ai2's own depth-annotation and reconstruction scripts, byte-identical, with sha256 |
| `infra/pg/depthanchor_rowindex.json` | where every row of the LIBERO dataset actually lives, scanned from the data files because the released `meta/episodes.data/file_index` does not match the shipped sharding (claim D-14) |
| `scripts/depthanchor_watch.py` | compact status for a job prefix, from `metrics.json` only — never `job.log` |
| `scripts/depthanchor_launch.sh` | launches a session with the parameters the preflight MEASURED, and refuses if its verdict is not ready |
| `scripts/depthanchor_pull.sh` | pulls a job's artifacts into `results/`, leaving the big arrays in S3 |
| `scripts/depthanchor_report.py` | assembles `results/RESULTS.md` and `verdict.json` from banked artifacts only |
| `studies/depthanchor/checks/` | the interval calibration behind A10, and the critic brief |
