# EVILQWEN: two neurons said to make Qwen3.5-4B hostile

Claim and source: steering Qwen3.5-4B neuron L14 N8949 by +1 and L13 N7956 by −1 (each scaled by the median residual norm over the column norm, added at the down_proj input at every position) gives "evil qwen"; X post by `_lyraaaa_`, 2026-10-23 (`PREREG.md`, first paragraph).

What this program did: froze the recipe and a blind-judge rule on 2026-10-25 before any GPU minute, then ran 20 prompts × 5 samples per condition on `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-4B-Base`, against random neuron pairs matched on layer, dose and norm.

Found: the record agrees with the claim that the pair makes replies hostile, +2.46 [2.04, 2.88] on the judge's 1 to 5 hostility scale over unsteered (`bank/summary.json` → `groups."run1/instruct".differences.B_minus_A.hostility`), and does not agree that the result is a coherent persona: the judge's coherence is 2.29 [2.14, 2.45] (`conditions.B.coherence`), under the frozen rule's 2.5 line.

Record: `PREREG.md` (commit e6745c81, addendum d73122c2), `REPORT.md`, `bank/` (two runs, the judge's requests and answers, `summary.json`); branch `neurons/evilqwen`. Code, moved from `infra/` on 2026-11-04: `code/jobs/evilqwen.py` (the GPU job, `python -m studies.reproductions.evilqwen.code.jobs.evilqwen`), `code/pg/evilqwen_score.py` (judge and summary), `code/pg/evil_probe_session.py` (the probe session NEURONSHOW used); offline gate `tests/test_evilqwen.py`.
