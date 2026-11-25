# HELMHOLTZ — research journal (live; append-only, never backfilled)

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

## 2026-08-31 — Session 1 (offline gate), autonomous
- **What changed.** Designed the program (does crosscoder model-diffing miss a destroyed skill while
  reporting knowledge preserved?), built the worktree `science/helmholtz`, wrote the spec, and ran
  the cheapest decisive arm — the offline gate — on banked TESSERA Arm-X metrics.
- **Prediction logged BEFORE reading the banked crosscoder numbers** (in `scratchpad/helmholtz_phase0.md`,
  §CRITICAL DESIGN INSIGHT): I predicted the positive control might already fail — the crosscoder may
  report "preserved" even for π0's genuine capability loss → H_coarse / blunt headline. This is a weak
  blind (TESSERA's headline was already known from memory/recon), so the arm is labelled EXPLORATORY.
- **Observed (artifact-verified, `tessera_x_merged_metrics.json`).** PG1→π0: survival 1.0, emergent 0.0
  (INSTRUMENT-VOID, INSIDE identity band), lost 0.0217 (L9) / 0.0745 (L14) — against an identity band
  of exactly 0.0, but the lost-leg null is only DESCRIPTIVE. Corroboration: ft-max/ft-min/pi05 sit
  INSIDE the identity band (~0 lost) — the crosscoder registers ~nothing even for the most
  behaviourally damaged fine-tunes. The prediction landed: the diff is essentially blind to capability
  loss (Result 1); the "no new features" leg is void (Result 2).
- **What's now open.** The elegant skill-vs-knowledge distinction is undecided (π0 is genuine loss, no
  in-generation skill-loss contrast). The confirmatory MMLU arm (PG2) is chartered but GATED behind a
  weight-free instrument dry-run — the banked crosscoder counter is too degenerate to trust, so the
  instrument must be fixed + validated (plant-direction positive control) before any GPU spend.
- **Why no GPU fired this session.** Two self-imposed, spec-mandated gates block it, correctly:
  (#11/#12) offline gate first — done, and it green-lights the GPU arm; (Phase-2) weight-free dry-run
  of the confirmatory instrument before GPU — not yet done, and the instrument needs a bug-fix
  (`tessera_c2` `[flat,flat]` no-op) + a validated positive control first. Firing blind would likely
  reproduce TESSERA's degeneracy and waste money. Documented here per the autonomy rule (halt only on
  a documented blocker; this is a disciplined gate, not a dead end).

---

# HANDOFF → Session 2 (GPU, confirmatory)

**Roster:** run 1 (offline MDE, exploratory) · confirmatory 0/1 · corroboration 0/3 parked.
**Exact next action (in order):**
1. Verify on S3 (`aws s3 ls s3://pg-lineage-769063704696/…`, profile `fuelos`, region us-east-1)
   whether REPRICE PG2 checkpoints are banked: a skill-loss ckpt (MCQ chance / cloze retained) and a
   knowledge-loss ckpt (all readouts floor). gemma-2-2b base is SEEDED. If the checkpoints are not
   banked, prepend the REPRICE-style deletion fine-tune as a build step.
2. Build `infra/pg/helmholtz_core.py` (pure) + `infra/aws_pg/jobs/helmholtz_confirm.py`: train a
   crosscoder on (base, loss-ckpt) at 1–2 text layers; run `mmlu_accuracy` + `mmlu_cloze` on the
   same ckpt (paired by item hash); FIX the `tessera_c2` `[flat,flat]` reconstruction-patch-back and
   target MMLU; add the `diff_metrics.plant_direction` positive control the crosscoder MUST detect;
   report FVU.
3. **Weight-free dry-run gate** (`python -m … --out /tmp`, no GPU) on tiny tensors: crosscoder
   fraction logic + plant-direction detection + patch-back non-no-op + item pairing. Freeze the
   confirmatory arm ONLY after this passes.
4. Launch offline-then-GPU: `pg run infra.aws_pg.jobs.helmholtz_confirm --type g6e.8xlarge,p5.4xlarge
   --s3-prefix results/helmholtz_confirm --budget-min <N>`. Keep the launchd reconciler loaded so
   completion/failure surfaces within ~10 min.
**Decision rule (frozen for the confirmatory arm):** crosscoder feature-preservation(skill-loss) vs
(knowledge-loss), paired, bootstrap CI. H_skill if preserved(skill) ∧ moved(knowledge);
H_coarse if preserved(both) [the Session-1-predicted outcome]. Positive control (plant-direction)
MUST fire or the arm is VOID-INSTRUMENT.
