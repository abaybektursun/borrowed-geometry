# GUTENBERG — execution journal

Live from 2026-08-19. Prereg: `2026-08-19_gutenberg_program_spec.md` (freeze tag pending
`gutenberg-freeze-v1.0`). Worktree `../ntm-frozen-gemma-gutenberg`, branch `science/gutenberg`.
Every number cites its artifact; none is carried from prose.

## 2026-08-19 — S1 open: ledger re-verification (pre-freeze)

What changed: the §8 reuse ledger was re-verified at the artifact, and the findings forced
twelve pre-freeze amendments (spec §0.5). The load-bearing ones:

- `energy_matched_subspace` surface verified at `infra/pg/conserved_core_probes.py:237`
  (tol/max_resample as specified; the silent closest-attempt fallback is real — the caller-side
  realized-energy assert in `v1_ablation.py:239-242` is the standing mitigation and is kept in
  every GUTENBERG use).
- The 24-FT invariant-core banks EXIST banked: `results/copernicus_a1_banks/out/a1_banks.npz`
  (n_ft=24, k_grid incl. 32, core=bottom-k of q_proj consensus Gram, per-bank sha256;
  manifest_sha256 ca2aa04b…). GB-A/GB-1 consume them; no 24×12GB Gram rebuild.
- The `amundsen_reader_gain.json` generator was NEVER COMMITTED (commit 1589038a holds only
  artifact + journal). GB-2 is NEW code behind a g2b reproduction gate (AM-0.5.4).
- Instrument-identity confound FOUND in the draft's chain: FUNC (§2) ablates q+k inputs
  (`invariant_core_func.py:227-233`); AM-1/1b/3 (§3–4) ablate q-in only (`v1_ablation.py:134`).
  Recorded as AM-0.5.6; GB-1 gains a q+k bridge rider; GB-6 must site-tag every cost.
- 14B energies for anti32/bottomsigma32/topsigma32/topenergy128 exist NOWHERE (checked
  `amundsen_am1_arm_shares.json`, act gate, S3) — GB-3's payload extended to measure + bank them
  (AM-0.5.5), which is what makes GB-4 possible.
- Census banks verified on S3: g2b (36 files, 18L × core/anti) and 14B prefix present.
- `am1b_spectral.json` manifest + `shackleton:v1-14b` ECR image are GB-3's environment-identity
  substrate; image availability check delegated to the infra agent (BLOCKED-WITH-UNLOCK if gone).

Why: reuse-ledger row "REUSED | verified" means exists, not works (MENDEL lesson); every row was
re-opened.

Open: implement gutenberg_core + jobs, dry-run gates, freeze tag, dispatch (GB-3 rental first).

Director predictions already registered in spec §7 pre-freeze; executor adds none.
