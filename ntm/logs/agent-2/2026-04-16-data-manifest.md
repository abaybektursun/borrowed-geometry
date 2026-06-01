# Agent-2 Data Manifest — 2026-04-16

## CA Cross-Domain Transfer (exp/CA_cross_domain, PR #11)

7 runs × 50k steps on GH200.

| Run | metrics.json | instr.jsonl | stdout log | checkpoint.pt |
|---|---|---|---|---|
| CA_A0_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A0_r90/1337 | git (branch) | local + GH200 | local | GH200 only |
| CA_A5_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A5_r90/1337 | git (branch) | local + GH200 | local | GH200 only |
| CA_A0_r110/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A5_r110/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A6_r90/42 | git (branch) | local + GH200 | local | GH200 only |

## CA Confound Controls (exp/CA_confound_controls, PR #14)

5 runs × 50k steps on GH200.

| Run | metrics.json | instr.jsonl | stdout log | checkpoint.pt |
|---|---|---|---|---|
| CA_A0L_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A1_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_A2_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_FRT_r90/42 | git (branch) | local + GH200 | local | GH200 only |
| CA_FRT_r90/1337 | git (branch) | local + GH200 | local | GH200 only |

## File locations

- **metrics.json**: committed to git on experiment branches
- **instr.jsonl**: `results/<run>/instr.jsonl` locally (~20-24MB each, gitignored)
- **stdout logs**: `logs/agent-2/stdout-logs/ca_*.log` (committed to git, small)
- **checkpoint.pt**: GH200 only at `~/ntm/repo/results/<run>/checkpoint.pt` (~24MB each)
- **best_*.pt, last.pt, spikes/**: GH200 only (gitignored)

## GH200 paths

- Host: `ubuntu@192.222.50.71`
- Repo: `~/ntm/repo/`
- Results: `~/ntm/repo/results/CA_*/`
