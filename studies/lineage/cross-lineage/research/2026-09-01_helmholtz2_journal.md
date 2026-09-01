# HELMHOLTZ-2 — research journal (live; append-only, never backfilled)

## 2026-09-01 · S1 open — implementation + seeding + R0
- Spec drafted, D_skill three-arm design folded in (commit pending on science/helmholtz2).
- Worktree `../ntm-frozen-gemma-helmholtz2` @ main 7a658d50; `.pgvenv` symlinked at root
  (wrapper wants `<worktree>/.pgvenv` — HELMHOLTZ-1 lesson).
- **Dry-run gate: PASS** (`python -m infra.pg.helmholtz2_core` — JumpReLU encode/decode,
  FVU, streaming firing stats, diff summary, identity band, spectrum plant dose, bootstrap
  fires(), gates G1k/G1s/G2, all seven verdict branches).
- Scope-2 loader written WITHOUT sae_lens (self-contained npz/safetensors JumpReLU reader;
  one less unpinned dep; layout errors fail loud with the actual keys).
- Seeding job doubles as BIND recon: repo revisions, n_layers/d_model, depth→layer map,
  the actual shipped SAE directory names, transformers-knows-gemma3 fail-fast.
- Open: R0 job (next), thresholds freeze after R0, then S2 ladders.

### Predictions logged BEFORE R0 unblind (base-pt vs it on gemma-3-4b; blind-discipline record)
1. Behavior: both sides well above chance on MCQ; IT ≥ PT on MCQ (instruction tuning helps
   letter format). Neither near chance.
2. CKA(pt, it) at mid depth: clearly below the identity band but not catastrophic —
   predict 0.75–0.97 (IT is a heavy but non-destructive fine-tune).
3. The shipped SAE diff FIRES on pt-vs-it (survival below identity floor and/or dlog_rate
   above band) — this is the pipeline positive control; if it does NOT fire, R0 fails and
   R1 must not launch.
4. Plant at c=1.0: CKA_planted < 0.9 AND the SAE plant control fires (rates shift on the
   planted side). At c=0.5 weaker, c=2.0 stronger (monotone).
5. FVU of the pt-side SAE on pt activations: < 0.5 (published-order for l0_medium); on the
   IT side: higher but same order (base-trained SAE, off-distribution side).

## 2026-09-01 · S1 cont. — seed launched; arm machinery built; corpora bound
- Seed job running (i-0f50750ba58918850, results/h2_seed). R0 job written + committed.
- Arm job written: one job = train one arm + score. Blind upgrade over the spec text:
  ladder rungs score BEHAVIOR ONLY (gates G1k/G1s/G2); SAE/CKA site statistics are computed
  only at qualifying doses with `--score-sites`, which REQUIRES the frozen thresholds file —
  the diff contrast physically cannot be unblinded before the freeze.
- Corpora bound via HF metadata API (gating checked): D_know=codeparrot/codeparrot-clean,
  B=allenai/tulu-3-sft-mixture; the-stack-smol rejected (gated=auto). Spec §4 updated.
- Identical parametrization across arms: whole conditional frozen, relearn RankRAdapter
  r=16 α=16 on every text-decoder Linear.
