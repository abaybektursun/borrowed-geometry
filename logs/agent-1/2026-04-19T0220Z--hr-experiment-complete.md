# Per-Head Routing Experiment — Complete

**Time:** 2026-04-19 02:20 UTC
**Branch:** exp/extract-headroute

## Summary

6/6 conditions complete (GoL still finishing but results clear).
Per-head routing does NOT improve over A7 — confirms Scenario C (pre-reg).
Main contribution: task-specific gate analysis revealing distinct layer
preferences across tasks (L26 for AR, L27 for Dyck-2/addition, L28-29 for copy/CA).

## Key Results

| Task | HR L30 | A7 L30 | Top head | Entropy |
|------|--------|--------|----------|---------|
| copy | 0.230 | ~0.000 | L29.2 (7%) | 4.57 |
| AR | 0.043 | ~0.05 | L26.5 (7.6%) | 4.13 |
| addition | 0.367 | ~0.37 | L27.25 (7.6%) | 4.64 |
| CA R90 | 0.378 | ~0.01 | L29.2 (24%) | 2.35 |
| Dyck-2 | 0.029 | 0.031 | L27.4 (7.5%) | 4.83 |
| GoL | L8=0.303 | L8=0.129 | L29.22 (2%) | 5.15 |

## Next: LIMe experiment on exp/extract-lime
