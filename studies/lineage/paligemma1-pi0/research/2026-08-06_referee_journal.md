# REFEREE — research journal (live)

## 2026-08-06 — setup + governance (pre-freeze)

**FR-1 (branch base):** `science/referee` from `science/tenant` tip `aa43d8f4` (TENANT close;
`main` is an ancestor, verified — the §11 reuse ledger requires TENANT's instruments).
**Spec copies:** director + executor sha256 both `7c43fb50…` — MATCH; re-compare at freeze.

**Priors registered NOW, before any implementation or data (spec §1 verbatim):**
- **Registered lean: H_noise-neutral** (from DOME's harmless-filtering evidence). It is a
  LEAN, not a favorite — H_signal and H_guardian have equal mechanical standing, and the
  grid carries all four verdicts (incl. H_generic, the FULCRUM outcome).
- The MDE's cancellation branch is mechanical: nothing at λ=16 on any axis →
  H_noise-neutral at this scope, lower doses cancelled, early close = full win.

**Design bindings resolved IN WRITING (pre-freeze):**
- **Task 1 = textvqa** (TENANT/PRAGNANZ continuity; P2 anchors on the banked
  `tenant_x4/out/adamw_s0` full-FT run, digit-level). Task 2 frozen from the anchor-gate
  re-verification (TENANT's 4/4 table re-checked, not quoted).
- **Recipe = the TENANT X-replay full-FT config REUSED verbatim**: fp32, LM 2-D weights
  (embed excluded), AdamW lr 2e-5 wd 0, cosine + 3% warmup, batch 4, 500 steps, textvqa
  items pool 4096, data order deterministic per seed. Readouts: endpoint fc (conf items,
  NaN-in-place), battery = the other anchor task's fc items + ppl (digit-anchored loads),
  mid-run checkpoint at step 250 (slow-damage clause, spec §8).
- **The §2 formula is implemented LITERALLY**: u_total = u_AdamW + P_core(−η_c·λ·g_t −
  u_AdamW); the replacement component uses the RAW per-step gradient g_t (no momentum
  buffer — the formula names g_t; "convention copied verbatim" binds decay handling: wd 0
  everywhere, as in the X-replay config; no new degrees of freedom).
- **η_c calibration (frozen with provenance BEFORE the MDE):** from the banked
  `tenant_x4/out/adamw_s0` per-step logs — η_c chosen so RMS(η_c · g_in-core) equals the
  median per-step out-of-core AdamW displacement RMS; the calibration script recomputes
  both from the banked artifact and P3 audits the realized motion on a smoke run.
- **P4 realized-motion audit** in every run: per-checkpoint in-subspace and out-of-subspace
  displacement; non-monotone-in-λ or drifting control-subspace magnitude → cell VOID
  (undelivered dose).
- **P5 divergence protocol** (symmetric, all arms): diverge → ONE retry at halved η_c →
  VOID with disclosure; a diverged cell in any summary is forbidden (TN-E12 replay).

Open pre-freeze: offline gate (hook algebra, calibration arithmetic, THE TENANT UNITS-ERROR
REPLAY, divergence logic) · anchor re-verification · N2 floors (same-units, unit-checked) ·
calibration constant frozen · P1–P3 smokes · coverage enumeration · freeze commit + tag.
