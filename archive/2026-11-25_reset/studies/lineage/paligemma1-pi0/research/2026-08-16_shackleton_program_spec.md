# SHACKLETON — the $50 large-GPU program (vast.ai)

## §0 Status, provenance, mandates

- **Status:** pre-registration. Freeze = tag `shackleton-freeze` + commit SHA + UTC,
  recorded in §0.4 by the executor at freeze time. Until then this document is a draft.
- **Parents:** `2026-08-16_queue_vastai.md` (the item source: V1-V4),
  `2026-08-14_queue_addendum_post_start.md` (pointer stubs), MERCATOR journals (anchors).
- **Register:** V1 rungs and V2(b,c) are DISCOVERY (ATLAS). V2(a) is a REPLICATION on the
  GRAD register (it re-tests a pre-registered effect with fresh seeds). V3 is DISCOVERY.
  V4 is infrastructure that banks a substrate, not claims.

### §0.4 Freeze record (executor, 2026-08-16)

FROZEN at tag `shackleton-freeze`, worktree branch `science/shackleton`, UTC recorded in
`shackleton_manifest.json` (same commit). Gates at freeze: §9.1 rehearsal PASS with
kill/resume (box, code a9fd96b0); instrument GPU smoke PASS (box 4090, b730ad3f);
in-image dry-run PASS (v1-14b image, digest in manifest); roster gate PASS all rungs.
Defect ledger D1-D7 in the journal; all $0-vast, all fixed pre-freeze. Scope at freeze:
V1 MDE (14B, cells b+c). Later arms extend under this same frozen §9 pipeline; their
instrument cells enter via pre-registered manifest additions BEFORE their first rental.

### §0.1 The executor mandate (verbatim house wording)

The executor cares ONLY about validity, correctness, organization, clarity of work,
quality of code, and lack of bugs. The science and the results belong to the research
director. The executor never interprets a result beyond recording whether pre-registered
gates fired; it never invents a threshold; it halts only on a blocker it cannot resolve,
documented in the journal first.

### §0.2 THE COMPUTE MANDATE — vast.ai only, dollars not hours

1. **The pg launcher and AWS are NOT used for any GPU work in this program.** All GPU
   compute rents on vast.ai via its CLI/API. CPU-side preparation (dry-runs, bank math,
   analysis of downloaded artifacts) stays local or on existing artifacts — never on
   rented GPU time.
2. **The budget object is $50 of realized vast.ai billing.** No wall-clock or GPU-hour
   estimate appears anywhere in this spec, in the journal, or in any launch decision
   (director directive; the house estimating record is bad — M-D15). Cost control comes
   from ORDERING + BANKING + the ops protocol (§9), not from predictions.
3. **Strict value order: V1 → V2 → V3 → V4.** When the money runs out, whatever is banked
   is the program. V4 runs only on remaining funds by construction.
4. **Spend ledger:** after EVERY rental, the executor records the realized dollar cost
   from the vast.ai API into `shackleton_spend.json` (rental id, instance type, $, what
   was banked). The ledger is append-only and lives in the research directory.
5. **Credential:** `VAST_API_KEY` must exist in the environment before freeze. A missing
   credential is a spec defect, not a runtime interrupt. AWS credentials are used ONLY
   for S3 artifact banking (writes to `s3://pg-lineage-769063704696/results/shackleton_*`),
   never to rent compute.

### §0.3 House rules inherited unchanged

Worktree `../ntm-frozen-gemma-shackleton` off `science/mercator` (never the shared
worktree; AMENDED pre-freeze 2026-08-16 — the §12 reuse files live only on that
branch, so a worktree off `main` would fail its own reuse-verification clause).
`HF_HUB_DISABLE_XET=1` everywhere. Exact fp32 Adam on every optimizer-mechanics run
(approximate Adam PROHIBITED on V2/V3 — this program exists partly because big-VRAM
cards hold exact states natively). bf16 forward precision for all measurement cells;
QUANTIZED WEIGHTS ARE PROHIBITED in any measurement path (quantization perturbs the
statistics under study). Baseline discipline: every anchor recomputed from its artifact,
never quoted from prose. Dual-basis rows where leverage is claimed. Full twin battery
(haar x3, bottomsigma32, topsigma32, anti32, complement32) PLUS the top-energy structured
control on every activation-side claim. Journal: append-only, predictions logged before
unblinding, defect ledger with blast radius.

## §1 Questions, hypotheses, falsification table

**V1 (scale ladder, activation side).** Q: do the activation-side sink signatures
(ablation damage, activation share, BOS spike, address predictability) persist, grow, or
invert with model scale inside one family? H-persist vs H-attenuate vs H-invert.
Falsifiers per cell: the twin battery + top-energy control. KILL for the program's scope
claims: a sign flip on any headline property at any rung (reported as a paradigm-shift
alarm, not smoothed).

**V2a (task-loss replication).** Q: does "rotated arms train to better task loss" survive
fresh seeds and a second recipe? H1: yes (the plasticity lever exists). H0: the M-Q
observation was seed luck. Falsifier: rotated-vs-unrotated task-loss difference within the
seed-noise band on the new seeds. Anchor: recompute from `results/mercator_mq2` at freeze.

**V2b (attractor vs scar).** Q: after rotation, does suppression re-form at the new grid
under continued training? Three pre-named branches: (i) fast re-formation at new
coordinates = optimizer account; (ii) re-formation paced by outlier re-growth =
activation-address account; (iii) no re-formation = historical scar (and a de-sinking
product). Falsifier for the instrument: the unrotated control run must KEEP its sink
(delivery stays suppressed) — if not, the instrument cannot see suppression and the arm
is VOID-INSTRUMENT.

**V2c (multiverse rider).** Descriptive, DISCOVERY: first-disagreement token per gauge
pair + divergence trajectory. No gate; banked for the atlas.

**V3 (batch-size dial).** Q: does the veto weaken as true batch size grows? H1
(mechanism): sigma^2/mu^2 falls with batch, delivery into the core rises toward the twin
band. H0: suppression is batch-invariant. Falsifier for H1: flat delivery across a
batch ladder that provably moves sigma^2/mu^2 (the ladder must move the cause to test the
effect — if sigma^2/mu^2 does not move, the run is VOID-INSTRUMENT, not a null).

**V4 (substrate).** Not a hypothesis arm. Deliverable = the smallest banked substrate
whose spike criterion fires, plus every checkpoint on S3. If funds end before criterion
fires, the banked partial ladder is the deliverable.

## §2 Estimands and instruments (identity, per arm)

- **V1:** per (model size, layer, type) cell: (a) delta-ppl under bank ablation at k=128
  vs matched-random vs top-energy (instrument: the `invariant_core_func.py` ablation
  path, generalized to Qwen2.5 — NEW adaptation, dry-run gated); (b) bank activation
  share (leverage-weighted projection, `mercator_predict.py` hooks); (c) position-0
  share; (d) M-8 address overlap (activation-magnitude scorer vs measured banks —
  requires the family's census banks: REUSE from the DARWIN cross-family census where
  banked (Qwen2.5-3B), and for larger rungs the WEIGHT-side banks are computed on CPU
  from HF deltas BEFORE any rental (roster gate: >=12 key-aligned full FTs per rung, else
  the rung's (a)/(d) cells are COVERAGE-IMPOSSIBLE and only (b)/(c) run on the base).
  Alignment key: (family, size, layer, type, bank_id, corpus content-hash).
- **V2:** per (gauge, seed, step) cell: gradient share in, motion share out, delivery
  ratio, per the M-Q statistic (`mercator_gauge.py` + `gauge_fix.py` transport:
  `orth(R diag(g) U)` per layer — REUSE, verified present). Task loss + wikitext ppl at
  matched steps. V2b adds: per-coordinate max|x_i| and kurtosis; per-coordinate v-hat
  concentration; delivery into transported-old AND freshly-computed-new bottom subspace.
- **V3:** per (batch size, bank) cell: elementwise sigma^2/mu^2 (the M-A3 stage-1
  statistic — elementwise, NEVER column-summed; that error is M-D18) + delivery ratio.
- **V4:** spike criterion per checkpoint (the M-B2 substrate gate — REUSE
  `mercator_pretrain.py` / `mercator_arch.py`).

## §3 Design and MDEs

- **V1 MDE:** ONE rung (Qwen2.5-14B), cells (b)+(c) only, all layers. This is the
  cheapest observation that already extends the certified regime 2x. Everything above it
  is corroboration; the 32B/72B rungs and the (a)/(d) cells extend as funds allow, in the
  order 14B(b,c) → 14B(a) → 32B(b,c) → 32B(a) → 72B(b,c) → 72B(a); (d) rides wherever
  its census banks exist.
- **V2 MDE:** 2 gauges (unrotated, hadamard) x 2 fresh seeds x recipe A, short horizon,
  task-loss + delivery readouts. This alone decides V2a's replication. V2b's long
  continuation and more gauges/seeds extend from the SAME runs (checkpoint-resume).
- **V3 MDE:** 3-point batch ladder (small/medium/large) x one bank battery on ONE layer
  set. The ladder's own sigma^2/mu^2 movement is the validity gate.
- **V4:** width/depth doubling ladder from the 4x256 substrate, one seed per rung,
  spike criterion per checkpoint, stop when it fires or funds end.

## §4 Data and models

Pinned at freeze with SHAs in `shackleton_manifest.json`: Qwen/Qwen2.5-{14B,32B,72B}
base repos; google/paligemma-3b-pt-224 + its gauge machinery; google/gemma-2b; wikitext
and code corpora by content hash (the house frozen windows); XNLI premises for V1(c) if
carried. Discovery/confirmation: this program is discovery-register except V2a
(replication of a pre-registered observation); nothing here feeds the confirmatory seal
(item 19) without a later sealed pass.

## §5 Controls

Every activation-side claim: haar x3 + bottomsigma32 + topsigma32 + anti32 +
complement32 + TOP-ENERGY coordinate set (item 27's lesson: the control that absorbed
five arms is mandatory from the start). Positive control per instrument: V1's ablation
must reproduce the PG1-family effect direction on the smallest rung before larger rungs
run (wiring proof, not a baseline import). V2's function-preservation gate per gauge
against the measured reassociation floor (never the absolute 1e-4 — stage-1 lesson).
V3's ladder must move sigma^2/mu^2 (cause-moved gate). All gates two-sided with VOID
branches; a gate that cannot fail is a defect (house rule).

## §6 Frozen decision rules

Rules are frozen on control data before any contrast is read; numeric thresholds are set
by the executor FROM the twin bands measured in each run (never imported across runs),
recorded in `shackleton_expectations.jsonl` BEFORE the contrast cell is computed, with
the arm's refuter verbatim from §1. No post-unblind rule swaps: a wrong rule is reported
alongside both readings, never silently re-derived.

## §7 Statistical plan

Bootstrap CIs on every reported number. Seeds are the pre-stated degradation axis:
the money-first ordering drops seeds before dropping arms, and every row records its n.
Multiplicity: within V1, per-rung families are reported with the full battery
distribution — no maximum travels without its distribution.

## §8 Threats to validity

| threat | effect | mitigation |
|---|---|---|
| quantized or fp16-master weights in a measurement path | perturbs the measured statistics | bf16 forward + fp32 exact Adam asserted at job start; assert dtype on every hooked tensor |
| vast.ai host heterogeneity (driver/CUDA/TF32) | numeric drift across rentals | pin one docker image; TF32 OFF asserted; record nvidia-smi + torch versions per rental; one cell re-derived bit-deterministically as a spot check |
| preemption of interruptible instances | lost work | per-cell incremental banking (§9); resume gate tested OFFLINE before any rental |
| billing leak (instance idles or survives the job) | wasted dollars | self-destroy on exit + controller watchdog + spend ledger reconciliation after every rental (§9) |
| download time on the meter | dollars spent not-computing | §9 download discipline: hf_transfer, high-bandwidth hosts, one rental per model group |
| Qwen roster too thin for (a)/(d) at big rungs | silent shrinkage | roster gate BEFORE rental; COVERAGE-IMPOSSIBLE with the count, cells (b)/(c) still run |
| V2 gauge bug class (writer biases) | six diagnostic runs last time | the bias-rotation fix is in `mercator_gauge.py`; the function-preservation gate re-runs per gauge per seed BEFORE training |
| substrate never fires the criterion | V4 reads as failure | V4's deliverable is the banked ladder itself; "criterion not reached at banked scales" is the recorded outcome |

## §9 THE GPU-OPS PROTOCOL (the zero-waste contract)

This section is load-bearing. Every rule exists to make every cent buy measurement.

1. **The offline gate (absolute).** NO rental happens until: every NEW instrument passes
   weight-free dry-runs on tiny tensors; the FULL pipeline (rent-provision-run-bank-
   destroy) has been rehearsed end-to-end in a LOCAL container against a tiny model
   (pythia-70m class) with the vast.ai steps stubbed; and the RESUME path has been
   exercised by killing the local rehearsal mid-cell and restarting it. A pipeline that
   has never resumed does not get to claim it can.
2. **One rental = one scripted lifecycle.** `vastai create instance --onstart <script>`:
   the onstart script provisions, downloads, runs ALL cells assigned to that rental,
   syncs, verifies, and DESTROYS ITS OWN INSTANCE via the vast API. No human in the
   loop; no interactive shell; the instance never waits for anyone.
3. **Verify-then-destroy.** Before self-destruction: every banked artifact is checksummed,
   the checksums are uploaded WITH the artifacts, and the S3 listing is re-read and
   compared. Only then does the instance destroy itself. DESTROY, never stop — stopped
   vast instances keep billing storage.
4. **Controller watchdog.** The executor's laptop-side loop polls the vast API; any
   instance alive after its job's S3 completion marker appears is destroyed from the
   controller side. Reconcile the spend ledger after every rental; an unexplained charge
   is a defect entry.
5. **Incremental banking.** Every cell's artifacts sync to S3 the moment the cell
   completes (the house pattern that has now saved four runs). A preempted or crashed
   rental loses at most one cell.
6. **Interruptible instances are ALLOWED and preferred when cheaper**, exactly because
   of rules 1 (tested resume) and 5 (per-cell banking). The choice is recorded per
   rental in the spend ledger.
7. **Download discipline (AMENDED pre-freeze 2026-08-16, mechanism superseded).**
   Docs-verified fact: vast bills GPU time only in the `running` state — the `loading`
   state (image pull + extraction) is unbilled. Therefore model weights, code, and
   corpora are BAKED INTO per-rental-group docker images (ECR us-east-1, built on an
   ephemeral EC2 builder — AWS side unbudgeted by director directive), and the entire
   download phase leaves the meter. `HF_HUB_ENABLE_HF_TRANSFER=1` +
   `HF_HUB_DISABLE_XET=1` apply at image-build time. Offers additionally require
   `inet_down_cost<=0.0001` (bandwidth-charging hosts would bill the pull bytes) and
   decent `inet_down` (wall-clock courtesy only). Grouping rule unchanged: every cell
   needing a given model rides that model's image; no model ships twice; disk sized to
   the image + workspace, not padded.
8. **Card selection by fit, not fashion.** The executor filters offers by: VRAM
   sufficient for the assigned model group at bf16 (+ exact-Adam states for training
   arms), measured bandwidth, $/hr, and reliability score — and records the chosen
   offer's terms in the ledger. No hour predictions enter the choice; the assignment of
   cells to rentals follows §3's value order so an early stop is always graceful.
9. **Smoke inside the rental, first.** The first minutes of every rental run the
   assigned instrument on the smallest assigned unit (one layer, one cell) and verify a
   banked, checksummed artifact lands on S3 before the full loop starts. Failure =
   immediate self-destroy + defect entry; the rental cost of a failed smoke is the
   cheapest possible price for the bug.
10. **Nothing but experiments on the meter.** No package installation beyond the pinned
    image (the image is built and pushed BEFORE any rental); no dataset preprocessing on
    GPU instances (corpora are pre-tokenized and shipped via S3); no analysis on GPU
    instances (analysis is CPU, local, after).

## §10 Artifacts

House standard per rental: `atlas.jsonl` (with arm/bank/layer/statistic/value/flags/
commit/model shas), `gates.json`, `manifest.json`, checksums, `job.log`;
`shackleton_spend.json` and the journal in the research directory; expectations
pre-logged per arm before its first contrast cell; figures drawn with EVERY series
separated (the M-D95 lesson) and the full battery on every axis.

## §11 Prediction grid (filled at unblinding, whatever the result)

| arm | pre-logged direction | refuter |
|---|---|---|
| V1 | signatures persist with scale, magnitudes drift | any sign flip (alarm), twin/top-energy absorption (specificity loss) |
| V2a | rotated better task loss replicates | difference inside fresh-seed noise band |
| V2b | branch (ii): re-formation paced by outlier re-growth | branch (i) or (iii); unrotated control losing its sink = VOID |
| V3 | delivery rises toward twin band as batch grows | flat delivery with moved sigma^2/mu^2 |
| V4 | criterion fires within the banked ladder | not reached (recorded, not failed) |

## §12 Budget and references

Budget: $50 realized vast.ai dollars, §0.2 rules. References: MERCATOR journals
(anchors, recomputed at use), `2026-08-16_queue_vastai.md`, the director mining note.
Reuse ledger (verified present in the tree 2026-08-16): `infra/pg/gauge_fix.py`,
`infra/pg/mercator_gauge.py`, `infra/pg/mercator_arch.py`, `infra/pg/mercator_pretrain.py`,
`infra/pg/mercator_predict.py`, `infra/aws_pg/jobs/invariant_core_func.py`,
`darwin_train.ExactAdam` (in `infra/pg/darwin_train.py`). NEW code: the vast.ai
lifecycle scripts (rent/onstart/destroy/watchdog/ledger), the Qwen generalization of the
ablation instrument, the V3 batch-ladder driver. Every NEW piece is dry-run gated per
§9.1 before any rental. The executor re-verifies every REUSED line against the tree at
freeze (code drifts; stale reuse claims rot like stale baselines).
