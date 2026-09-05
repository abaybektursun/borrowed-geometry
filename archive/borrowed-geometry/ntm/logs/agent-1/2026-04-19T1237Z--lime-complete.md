# LIMe Experiment — Complete

**Time:** 2026-04-19 12:37 UTC
**Branch:** exp/extract-lime

## Summary

7/7 conditions complete on H100. ~9.75 hours total compute.
Scenario B confirmed: Dyck-2 ceiling is substrate-genuine.

LIMe K/V cross-attention over all 6 frozen layers cannot break the
0.031 L30 ceiling. Mean across 2 Dyck-2 seeds: 0.032.

This is the 5th independent confirmation that the Dyck-2 boundary
is real (A7, depth scaling, scale interface, per-head routing, LIMe).

## Key results

| Task | Best L30 | Router top |
|------|----------|-----------|
| copy | 0.217 | L24+L28 |
| AR | L8=0.008 | L28 (24%) |
| addition | 0.289 | L28+L29 |
| CA R90 | 0.385 | L28 (20%) |
| Dyck-2 s42 | 0.034 | L29 (19%) |
| Dyck-2 s1337 | 0.030 | L29 (19%) |
| GoL | L8=0.322 | L24+L28 |
