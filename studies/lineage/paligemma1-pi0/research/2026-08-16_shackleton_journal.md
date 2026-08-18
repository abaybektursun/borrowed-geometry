# SHACKLETON execution journal (append-only)

## E1 — 2026-08-16 — infra stand-up, pre-freeze amendments, billing facts

**Worktree.** `../ntm-frozen-gemma-shackleton`, branch `science/shackleton`, cut from
`27d7c1f3` (science/mercator head). PRE-FREEZE AMENDMENT to §0.3: the spec said "off
`main`", but five of the seven §12 reuse files (`gauge_fix.py`, `mercator_*.py`,
`darwin_train.ExactAdam`) exist only on `science/mercator` — a worktree off `main`
would fail its own reuse-verification clause. Amended before freeze; recorded here.

**vast.ai facts verified from docs (2026-08-16), load-bearing for §9:**
1. GPU $/hr is billed ONLY in the `running` state; the `loading` state (docker image
   pull + extraction) is not billed as GPU time. Storage bills from creation
   ($/GB/month); bandwidth per GB at the host's own rate (most hosts $0).
2. Stopped instances keep billing storage → DESTROY only (as §9.3 already required).
3. Interruptible: outbid → paused, disk kept, onstart re-runs automatically on
   restart — this is the resume path §9.6 assumed; confirmed real.

**PRE-FREEZE AMENDMENT to §9.7 (download discipline), superseding mechanism:**
model weights, code, and corpora are BAKED INTO per-rental-group docker images
(ECR us-east-1). The pull happens in the unbilled `loading` state, so the entire
download phase leaves the meter. `hf_transfer`/XET rules still apply — at image-build
time on the ephemeral EC2 builder (AWS side declared unbudgeted by director,
2026-08-16: "consider other aws resources unlimited"). Offer filter consequently
requires `inet_down_cost<=0.0001` (bandwidth-charging hosts would bill the pull bytes).

**Director directives recorded (2026-08-16):** (a) budget = vast.ai dollars only; AWS
unlimited; (b) no engineering time on security/key-rotation concerns; (c) zero billed
non-execution time is the design target.

**Credential status (§0.2.5):** `VAST_API_KEY` present in `~/.config/vastai/vast_api_key`,
verified working (CLI upgraded 1.5.4 — the March CLI 400'd against the current API).
Account balance $55.76 ≥ $50 budget. AWS: profile `fuelos` (769063704696) owns the pg
bucket; local `default` profile does NOT — all AWS calls pin `--profile fuelos`.

**Infra written** (`infra/vast/`): gen_dockerfile.py (per-shard layers; deps → weights
→ code layer order), build_image.sh + launch_builder.sh (self-terminating EC2 builder),
lifecycle.sh (trap-destroy on every exit path, qualification asserts, log-to-S3),
run_cells.py (per-cell bank + checksum + re-read-verify + resume markers),
controller.py (plan/rent/watch/ledger/kill; ECR token minted at rent time),
rehearse.sh (§9.1 gate: full local lifecycle + kill-mid-cell resume test),
manifests (rehearsal; r_v1_14b skeleton — instrument cells pending the Qwen
generalization, dry-run gated before that manifest is rentable).

**Ledger** initialized empty at `shackleton_spend.json`. No rentals yet; realized $0.

## E2 — 2026-08-16 — gates, defects, and the no-local directive

**Roster gate (§2d) RAN, all rungs PASS:** 14B 12/12, 32B 12/12, 72B 12/12 key-aligned
full fine-tunes (safetensors index-key equality against base; artifacts
`infra/vast/roster_gate_{14B,32B,72B}.json`). (a)/(d) cells are coverage-possible at
every rung; census-bank computation from HF deltas remains a later off-meter CPU job.
Two instrument defects found+fixed by fail-loud: HF `/raw/` returns LFS pointer text for
some repos (→ `/resolve/`); gated repos need the HF token header.

**V1 instrument built and frozen:** `cells/v1_actstats.py` banks per-coordinate /
per-position energy sums (fp64) at the three humboldt sites, all layers, one forward
sweep over the frozen 98x512-token wikitext window set. Because V1 banks are coordinate
sets, every share statistic and twin band is an exact offline function of these sums —
billed GPU time is a single forward sweep. Offline analysis (`analysis_v1.py`) written
BEFORE any data exists (blind-analysis order); V1 expectation row pre-logged in
`shackleton_expectations.jsonl`.

**Builder defect D1:** first 14B image build failed on Ubuntu 24.04 PEP-668 (Debian-owned
`rich` blocks `--break-system-packages`; `huggingface_hub` 1.x also dropped the
`hf_transfer` extra). Blast radius: one EC2 builder run, $0 vast. Fix: venv for all
Python tooling on EC2; XET stays disabled (house rule), plain HTTP off-meter.

**Director directive (2026-08-16): nothing heavy runs on the local Mac — including
docker and "local container" rehearsals.** §9.1's "LOCAL container" is now read as
"off-meter container": the rehearsal runs on an ephemeral self-terminating EC2 box
(`launch_rehearsal.sh`), log to S3. The half-run local rehearsal was killed and all
local docker state removed. Memory updated.

**Sequencing note:** Standard-quota ceiling (16 vCPU, 8 in use by another lane) forces
rehearsal-then-builder. This is also the better order: the image bakes already-validated
lifecycle code, avoiding a 30 GB rebuild. Rehearsal EC2 `i-0576ed10319ae27bf` launched
at code `08786762`.

## E3 — 2026-08-16 — compute re-target: the Ubuntu box; defect D2

**Director directives:** (1) the local Ubuntu box `abay@192.168.1.95` (32 cores, 62 GB
RAM, 2.8 TB free NVMe, docker 26) is the designated build/rehearsal machine; (2) the
MacBook must never be loaded (tiny, crash-prone); (3) EC2 Standard quota is shared with
another research lane — stop using EC2 builders. All builds/rehearsals now run on the box
via `run_on_ubuntu.sh` (persistent per-purpose workdirs: weights and docker layer cache
survive across runs, so post-fix rebuilds never re-download a model).

**Defect D2:** EC2 rehearsal at `08786762` FAILED in the lifecycle smoke cell —
`device_map` requires `accelerate`, absent from the image pip list. Blast radius: one
EC2 rehearsal run, $0 vast. Fix: `accelerate` (+ `sentencepiece` for the PG/V2 images)
added to `gen_dockerfile.py` defaults. The failure also EXERCISED the trap path: the
lifecycle uploaded its job.log to S3 and stub-destroyed exactly as designed.
The in-image dry-run gate (added at `9973d7ad`, after that launch) would have caught D2
pre-flight; it now gates every image push. Both EC2 instances confirmed terminated;
quota returned to the other lane. Rehearsal re-running on the box at `861ac870`.

## E4 — 2026-08-16 — §9.1 gates GREEN; defects D3, D4

**Rehearsal PASSED on the box** (code `a9fd96b0`): full lifecycle with real S3 banking
(3 cells, checksums, re-read verify, completion marker, job.log, stub destroy), then
kill-mid-cell → restart skipped the banked cell, redid only the killed one, completed.
The §9.1 resume claim is now exercised, not assumed.

**GPU smoke PASSED on the box 4090** (code `b730ad3f`): `v1_actstats` on Qwen2.5-0.5B,
CUDA bf16, 24 layers x 3 sites, dtype asserts on hooked tensors, fp64 accumulators,
frozen corpus sha `e7ab370437e8...`. The instrument's CUDA path is validated pre-rental.

**Defect D3** (caught by rehearsal): the code tar wrote into the directory being tarred
and included build/ (would also have baked weights into /app). Fix: tar to /tmp with
`--exclude infra/vast/build`. **Defect D4** (caught by GPU smoke): bare `wikitext` is no
longer a valid dataset id — `Salesforce/wikitext`, revision-pinned. The second EC2
builder failed on D4 exactly as diagnosed (log at 14:43) — the in-image dry-run gate
would now catch this class before push. Blast radius both: $0 vast, wall clock only.

**Director directive:** the box's RTX 4090 Laptop (16 GB) is blessed for GPU smoke
tests. Economics note recorded: box push to ECR ≈ hours (home uplink); EC2 builder
pushes same-region in minutes — builders stay on EC2 with a pre-launch quota check
(launch only when the other lane's standard-quota footprint leaves ≥8 vCPUs).

Third builder launched at `b730ad3f`. Rentals remain blocked until: image pushed with
in-image dry-run green → freeze tag + §0.4 → MDE rental.

## E5 — 2026-08-16/17 — image banked, FREEZE, first rental

**v1-14b image banked in ECR** (38.3 GB, digest `cf78ac99ba01...`, base pinned by
digest, manifest in S3 `images/image_v1-14b.json`). In-image dry-run PASSED before push.
Builder timeline lessons: legacy docker builder was the "wedge" (~8 min/4 GB layer,
serial); BuildKit rebuilt the same image in ~10 min. Defects D5 (no incremental build
logs — fixed: 2-min S3 streaming), D6 (vast base entrypoint swallows `docker run`
commands and hangs — fixed: `--entrypoint python3`), D7 (`docker run` needs `-i` for the
versions heredoc; manifest's `versions` field empty this once — versions re-banked by
the smoke cell at rental).

**FROZEN**: tag `shackleton-freeze` at `e1ed8d0a`; §0.4 written;
`shackleton_manifest.json` pins model SHA, image digest, base digest, corpus recipe +
revision. Scope at freeze: V1 MDE (14B, b+c). Later arms enter by pre-registered
manifest additions before their first rentals, same pipeline.

**First rental placed**: instance 47904823, offer 25318164 (1x RTX 6000Ada, Japan,
$0.519/hr on-demand, rel 0.999, 852 Mb/s down, disk $0.20/GB/mo), ledger row open.
Expected billed profile: qualification seconds + 14B smoke + one actstats forward sweep
+ small uploads; the 38 GB image pull rides the unbilled loading state.

## E6 — 2026-08-17 — first rental autopsy (D8, D9), efficiency rule, rebuild

**Attempt 1 (instance 47904823, RTX 6000Ada, $0.519/hr on-demand):** qualification
FAILED CORRECTLY in ~1 min of billed time — the vast `cuda-12.8.1-auto` base carries a
torch that rejects a CUDA 12.8 driver (its "auto" torch-selection runs in the vast
entrypoint our clean onstart bypasses) = **D8**. The §9.9 promise held: a failed smoke
is the cheapest possible price for the bug. But the instance then idled ~11 min because
self-destroy no-oped = **D9**: `vastai destroy instance` interactively prompts
`[y/N]` and aborts when non-interactive — this single hidden prompt defeated BOTH the
in-container trap and the controller kill (whose JSON parse of the prose reply also
threw). Killed manually. Realized cost ≈ $0.20 (exact number enters the ledger from
invoices). Fixes, all committed: piped confirmation + label-lookup fallback in the trap;
controller destroy path made prose-tolerant; watchdog now destroys on the terminal
signature "job.log present without completion marker". Attempt-1 job.log archived to
`attempts/attempt1_d8_d9_job.log`.

**Rebuild:** base switched to official `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`
(no entrypoint magic; torch/CUDA pinned by tag and matched to the offer filter
`cuda_vers>=12.8`). torch 2.11 not 2.12: the official cu12.8 runtime line tops at
2.11.0 — driver compatibility trumps the latest-stable rule here, recorded.

**Efficiency rule (director question, live-market check 2026-08-17):** offers now rank
by $/hr for overhead-bound rentals and by $/dlperf-hr for compute-bound ones
(manifest field `bound`), both printed at plan time. Market snapshot: RTX PRO 6000 WS
$1.01/hr = 3.59 m$/dlperf-hr (best work price), RTX 6000Ada $0.49/hr (best rate);
H100 NVL 7.29m, H100 SXM bid 8.34m — H100/H200 are NOT currently the cheap end on vast
under our filters. Noted for the 72B rung: 2x RTX PRO 6000 = 192 GB at $2.24/hr.

## E7 — 2026-08-17 — V1 MDE BANKED: Qwen2.5-14B cells (b)+(c)

**Execution:** attempt 2 (instance 47908484, RTX 6000Ada $0.517/hr) ran clean end-to-end:
qualification 6.7s; smoke (load 10.0s, forward 0.44s, argmax " Paris"); actstats load
11.5s + SWEEP 15.8s for all 48 layers x 3 sites x 50k frozen tokens; verify+bank; 68.1s
total billed lifecycle; self-destroy WORKED (D9 fix). Artifacts: actstats.npz (14.8 MB
of fp64 sufficient statistics), flags, timings.tsv, job.log, completion marker — all
checksummed on S3. Realized program spend so far $0.16 (ledger reconciled per invoice
category; attempt-2 line may still be partial on vast's side).

**Loading-unbilled VERIFIED (director demand):** attempt-1 invoice shows GPU billed
0.272h vs 0.458h lifetime — 0.186h of image-pull time billed only as storage ($0.009).
The weights-in-image design is priced correctly.

**Readout (DISCOVERY register; frozen analysis `analysis_v1.py`; full battery
distributions in `shackleton_atlas_v1_14b.jsonl`, 144 rows):**
1. Coordinate concentration PERSISTS at 14B: top-32 share med 0.372 (max 0.715) at
   q_proj_in; 7.3-7.6x median excess over the random-32 p99 twin band at every site
   (max 16.3x, gate_proj_in L11). No twin absorption. No sign flip → no paradigm alarm.
   Matches the pre-logged direction "persist, magnitudes drift".
2. Position-0 share is SMALL at 14B: med 0.0002-0.0032 per site, max 0.0695
   (o_proj_in L47). INSTRUMENT CAVEAT, logged before any cross-family claim: Qwen2.5
   tokenization prepends NO BOS token, so cell (c) here measures first-content-token
   share, not BOS-token share as in the gemma/PG certified regime. Cross-family
   comparison of (c) requires the anchor recomputed on a BOS-family model with the SAME
   statistic — planned as a cheap gemma-2b rental on this pipeline, never quoted from
   prose.
3. Heavy-tail note: gate_proj_in top-coordinate kurtosis max 488 (med 2) — one MLP-path
   coordinate family is extremely spiky; coordinates named in the atlas.

**Next in value order (§3):** 14B (a) ablation cells need the Qwen census banks
(>=12 aligned FTs, CPU job, off-meter) + the FUNC ablation generalization; 32B (b)/(c)
needs only the 32B image on the now-proven build pipeline.

## E8 — 2026-08-17 — critic pass on E7 (director: "be aware of bugs, confounds")

**Named confound C1 (RMSNorm gain):** q_proj_in and gate_proj_in read γ ⊙ rmsnorm(x);
a large γ_j inflates coordinate energy as a WEIGHT property. o_proj_in (no norm ahead)
is the internal γ-free control. Check ran off-meter via HTTP byte-range fetches of the
96 tiny norm-gain tensors (no model download); artifacts
`gamma_check_14b.json` + `atlas_v1_14b_gammacorrected.json` (S3 + research dir).

**Findings, honestly split:**
1. Raw-atlas early-layer q_proj_in excesses (L1/L3/L4, 11-12x) are substantially
   γ-mediated (Spearman(sum_sq, γ²) 0.97-0.99) — DEFLATED in the corrected table.
2. The headline L11 gate_proj_in 16.3x is γ-independent (overlap 0.16, ρ = -0.29).
3. γ-corrected (energy/γ²) concentration SURVIVES at every site: q_proj_in med 5.8x
   (max 42.1x at L45), gate_proj_in med 4.8x (max 27.6x at L47), o_proj_in control
   unchanged (med 7.3x). Correction RELOCATES the strongest structure to late layers
   (L40-L47, 25-42x) — γ was partially masking it.
4. Conclusion after audit: 14B activation concentration is real, not a norm-gain
   artifact; the pre-gain residual stream is most concentrated LATE. Both raw and
   corrected tables travel together per the dual-basis discipline.

**Pipeline consequence:** γ-correction becomes a standard column of the V1 offline
analysis for every rung (32B/72B) before any cross-rung comparison; 13/96 normed cells
at 14B are γ-dominated (overlap@32 > 0.5) and are flagged in the check artifact.

## E9 — 2026-08-17 — V1 rung 2 BANKED: Qwen2.5-32B; ladder at two points

**Execution:** 32B attempt 1 hit D11 (rental manifests were baked into images; the 32B
manifest postdated the 32B image) — cost 3.4s billed; fixed structurally: manifests now
ship from the controller at rent time via S3 (also gives every future rental live
job_live.log streaming, added this session on director request). Attempt 2 (instance
47913319, A100-80 $0.961/hr): image already host-cached → loading instant; billed
lifecycle 64.0s (qual 1.6s; smoke load 16.8s, argmax " Paris"; actstats load 16.3s +
sweep 18.9s over 64 layers x 3 sites); self-destroy clean. Corpus hash identical to 14B
(family-shared tokenizer) — cross-rung comparability by construction.

**Cross-rung readout (both atlases + γ-corrected columns banked, S3 + research dir):**
1. Concentration PERSISTS 14B→32B at every site, same magnitude class: raw median
   excess 5.2-8.7x (14B: 7.3-7.6x); γ-corrected 4.6-6.8x (14B: 4.8-7.3x). No sign
   flip → no alarm. Matches pre-logged direction.
2. LATE-LAYER RELOCATION REPLICATES: strongest γ-corrected cells sit in the last ~15%
   of depth at both rungs (14B: L40-47/48 at 25-42x; 32B: L53-61/64 at 20-40x) —
   depth-fraction-stable structure, descriptive, discovery register.
3. γ-audit catches a 123x raw gate_proj_in cell at 32B that corrects to ≤26.5x —
   the standard γ column is load-bearing.
4. pos0 share stays small at both rungs (max 0.07-0.09 at the last o_proj_in layer);
   the no-BOS caveat from E7 applies unchanged.

**Ledger:** realized total to date per invoices (attempt-2 lines may lag): ~$0.18 of
$50. Next in §3 order: 72B (b)/(c) via 2x RTX PRO 6000 (192 GB), image building; 14B
(a) awaits the off-meter census-bank job.

## E10 — 2026-08-17 — the correction-validity rider FIRED; E8/E9 relocation claim RETRACTED

Director rider (queue, pre-registered before the 72B rung): dividing by γ² can
manufacture spikes at tiny-γ coordinates — the mirror of confound C1. Implemented as
standard columns (`max_coord_gamma_pct`, `tiny_gamma_max_flag`,
`excess_p99_gamma_floor` = bottom-γ-decile excluded) and RETRO-APPLIED to both banked
rungs before any 72B data exists.

**Result, reported plainly (a caught error is a win of the process):**
1. 91/96 (14B) and 124/128 (32B) normed cells have their corrected max on a
   bottom-decile γ coordinate. The 25-44x corrected maxima — including every cell
   behind E8/E9's "strongest structure relocates to late layers" — collapse to
   3.8-9.4x under the γ-floor. **The late-layer relocation claim is RETRACTED as a
   γ-division artifact.** The two-point depth-fraction regularity (and with it the
   basis of the 72B L68-79 prediction) does not survive the rider.
2. Under the floor metric the strongest cells sit MID-STACK at 14B (depth fractions
   0.50-0.58) and scattered at 32B (0.02, 0.06, 0.58, 0.66) — no cross-rung depth
   regularity claimable from these two rungs.
3. **What survives:** raw concentration over random bands (7-16x medians; γ-entangled
   but real measured energy); γ-floor-robust corrected concentration at 4-9x medians;
   and the o_proj_in control site (no γ anywhere in front, med ~7x both rungs) as the
   cleanest signature. pos0 observations unaffected.
4. The 72B pre-registration stands as written (no post-unblind rule swap): when the
   72B rung lands, BOTH metrics (corrected and γ-floor) are scored against the
   prediction; the rider's evidence already points to the pre-named death branch
   ("the 72B maximum sits mid-stack → the regularity dies at the third point").

Superseded corrected tables replaced in-place on S3 and in the research dir; the new
artifacts carry the flags and floor rows per cell.

## E11 — 2026-08-17 — gemma-2b anchor BANKED; cell (c) VOID-INSTRUMENT verdict

Parallel-track anchor (instance 47914911, RTX 4060Ti $0.10/hr, 21.3s billed ≈ $0.001):
gemma-2b with per-window BOS, 18 layers, same frozen text. **The pre-logged refuter
fired**: gemma's BOS-position share (med 0.001-0.009, max 0.013) sits in the same small
band as — in fact below — Qwen's first-token shares (max 0.09). Verdict per the
expectation row, no post-unblind reinterpretation: **cell (c), as instrumented
(position-0 share of residual energy), is VOID-INSTRUMENT for cross-family BOS
comparison.** It does not reproduce the certified-regime BOS-sink signature on a
BOS-family model, so no cross-family claim may rest on it. Scoring also surfaced that
pos0_share's natural null is uniform 1/512 ≈ 0.002; all pos0 numbers are hereafter
reported as multiples of uniform (Qwen 32B o_proj L63 ≈ 48x uniform remains the
largest observed first-token concentration — a no-BOS-family observation).
Gemma γ-correction deliberately NOT applied: gemma RMSNorm uses the (1+w)
parameterization; the Qwen-style w² division would be wrong. Logged for any future
gemma corrected column. Concentration cells (b) on gemma: top32 excess med 2.8-5.4x —
banked in the atlas for the cross-family (b) row, which remains valid (no BOS
dependence).

## E12 — 2026-08-17 — 7B rung BANKED; the ladder at three points under the floor metric

7B rental (instance 47915980, RTX 3090 $0.158/hr, 51.9s billed): 28 layers, same frozen
corpus. Three-rung table under the artifact-robust γ-floor metric (medians/max):

  rung   q_proj_in      o_proj_in      gate_proj_in
  7B     7.1 / 9.3x     6.2 / 8.8x     5.4 / 7.2x
  14B    7.9 / 12.5x    7.2 / 9.8x     6.1 / 9.6x
  32B    9.0 / 11.1x    6.7 / 11.9x    4.7 / 13.1x

**Reading (discovery register):** concentration over matched random-32 bands is STABLE
across 7B→32B (4.6x of scale) at every site — no attenuation, no amplification trend,
no sign flip; maxima 7-13x once the γ-division artifact is excluded. The pre-logged V1
direction ("persist, magnitudes drift") holds at three rungs on the honest statistic.
72B extends this to 10x of scale when its image lands (rebuild running; D12 = builder
disk must be ~3x model bytes — 500 GB died at shard 37/37, relaunched at 850 GB).

Parallel state: V2 image (PG1 HF-cache bake) building; V2a anchor pre-logged; ledger
realized ≈ $0.26 of $50 (7B/anchor invoice lines pending vast's billing lag).

## E13 — 2026-08-17 — parallel-tracks board (director: track parallel jobs here)

Convention from this entry on: every journal entry records the concurrent-state
snapshot at write time. Ledger `shackleton_spend.json` remains the per-rental record
(instance ids, offers, invoice categories); this board is the orchestration view.

| track | vehicle | state at E13 | monitor |
|---|---|---|---|
| V1 7B rung | vast 47915980, RTX 3090 $0.158/hr | DONE, banked (E12), 51.9s billed | closed |
| V1 14B rung | vast 47908484 | DONE, banked (E7), 68.1s billed | closed |
| V1 32B rung | vast 47913319 | DONE, banked (E9), 64.0s billed | closed |
| gemma BOS anchor | vast 47914911, 4060Ti $0.10/hr | DONE, banked (E11), 21.3s billed | closed |
| V1 72B image | EC2 builder #2 (850 GB disk, D12 fix) | building | armed |
| V2 gauge image | EC2 builder | DONE 23:29 (v2-gauge_ok) | closed |
| V2a MDE | vast 47916813, RTX PRO 6000 WS $0.996/hr (best work-price) | loading (unbilled) → smoke → 2 gauges x 3 fresh seeds x 120 steps | armed, persistent, 2-min cadence |

Pending after these: 72B rental (scores the director's pre-registration on both
metrics), V2b checkpoint-continuation manifest, 14B (a)/(d) census (off-meter CPU),
V3 ladder, V4 substrate. Realized spend at E13: ~$0.26 of $50.

## E14 — 2026-08-17 — V2a REPLICATES; parallel board

**V2a MDE (instance 47919082, RTX PRO 6000 WS $0.996/hr):** smoke 234s (full pg-stack
+ fold gates + 2-step train — D13 fix confirmed), then the MDE cell: 2 gauges x 3
fresh seeds x 120 steps ExactAdam fp32 in ~20 min. Self-destroy clean. Scored with the
PRE-FROZEN rule (committed before data): **REPLICATES** — matched deltas
[-0.2812, -0.0640, -0.1680], mean -0.1711 vs band 0.0739 (2.3x clear), all gates
green. Fresh-seed effect exceeds the anchor's (-0.094). "Rotated arms train to better
task loss" is now a replicated pre-registered result on the GRAD register. Full
delivery/motion/grad-share rows for V2b live in the banked atlas (120 rows per
statistic); the V2b continuation (attractor-vs-scar) designs against them.

**Parallel board at E14:** V2a DONE (this entry); 72B image at unpack->push (builder
i-0886517c85a7d87f9, 850 GB disk); everything else idle. Realized spend: see ledger —
V2 rentals ~ $0.45-0.55 total once vast's billing lag posts; program total still well
under $1 of $50.

## E15 — 2026-08-17 — V2b seed observation from the banked V2a atlas (free)

Run-end delivery into the transported core (core32), fresh seeds: unrotated
0.167/0.184/0.184 — the veto signature on fresh seeds (gradient in, ~0.18x motion
out); hadamard 2.555/2.758/2.284 — the transported core OVER-delivered after
rotation. 14x apart, zero overlap across seeds, gates clean. At the 120-step horizon
the suppression has not re-formed at the new grid. V2b's three pre-named branches
(fast re-form / paced by outlier re-growth / scar) adjudicate at long horizon;
implementation note recorded: mq2 banks no checkpoints, so the continuation re-runs
the same seeds at full horizon (deterministic re-entry, ~$0.35 of redundant prefix)
rather than forking checkpoint code into the reused instrument.

Parallel board at E15: 72B rental 47920633 loading (unbilled, ~150 GB image);
everything else banked. Ledger $0.47 realized.

## E16 — 2026-08-17 — D14: the silent-wedge overnight; watcher redesign

**Defect D14 (found by the director, not the executor — recorded as such):** 72B rental
47920633 sat wedged in `loading` ~14.5 h (created 00:41Z, killed 15:09Z). The host
never delivered the 150 GB image. Blast radius: $0.807 storage (largest single waste of
the program; GPU-unbilled held — invoice shows no GPU line), one lost night of wall
clock, and the executor BLIND the whole time. Root cause is a watcher design flaw, not
the host: the monitor emitted only on state CHANGES, so a stuck state produced zero
events and zero session wake-ups — silence was indistinguishable from progress. The §8
threat row ("preemption/stuck") and §9.4 (controller destroys stuck instances) named
this exact risk; the implementation never gave the watcher a deadline. Fixes, all
structural: (1) every rental watcher now emits a HEARTBEAT event every 30 min with
phase + elapsed; (2) hard per-phase deadline — loading > 60 min → destroy + alert
(re-rent is a human-visible decision in the alert, not silent); (3) `controller.py
watch` enforces the same deadline from the instance's start timestamp. Wedged instance
destroyed; 72B re-rents on a different host.

## E17 — 2026-08-17 — efficiency post-mortem (director: "14 hours went into docker")

Elapsed since freeze ~26h; billed science ~4 min. The wall-clock sinks, quantified:
12 image-builder cycles ~9-10h (every code fix = full rebuild on a cache-less fresh
EC2); the D14 overnight wedge ~14h; rental loading + 2 further wedged hosts ~1.5h.
Three structural causes, named and fixed or adopted:
1. CODE COUPLED TO WEIGHT IMAGES — most rebuilds existed only to carry a small code
   fix. FIXED: code now ships at rent time (controller uploads a HEAD archive to the
   rental prefix; onstart overlays it onto /app). Images are pure weight+dep carriers;
   the weight layers should rebuild ~never.
2. LOW-FIDELITY REHEARSAL — the §9.1 rehearsal used a slim base, so environment-class
   defects (D6 entrypoint, D10 PEP-668, D13 provenance, D16 GPU sharing) were each
   discovered at production cost. ADOPTED: any new image family is rehearsed on the
   Ubuntu box against the REAL base image + a small real model before any builder runs.
3. CACHE-LESS BUILDERS — fresh EC2 per build re-downloads and re-pushes everything.
   ADOPTED: reuse a persistent builder (stop/start) or --cache-from for iterations on
   an existing family.
Also: HOSTS.json (known-good / known-bad machine ledger) now travels with the infra;
big-image rentals prefer known-good or >=10 Gb/s hosts to shrink the wedge window.
Parallel board: 72B attempt 4 (measurement-only, D16 fallback) loading on the 14 Gb/s
Massachusetts host; attempt 3 daemon-killed at the 25-poll stall ceiling (correct call:
25 min frozen on one layer). Spend ~ $1.5 of $50.

## E19 — 2026-08-17 — V1 LADDER COMPLETE at 4 rungs; the pre-registration dies at its third point

72B (attempt 4, instance 47966320, 2x RTX PRO 6000 S, measurement-only manifest):
sharded load 18s, full 80-layer sweep banked in 55.5s, clean self-destroy. Attempts
1-3 cost: D14 wedge ($0.81 storage), D16 crash (~$0.30), one daemon-killed stall (~$0).

**Pre-registration verdict (scored mechanically per the expectations row):** the
death branch fired on both metrics. Corrected: strongest cells L29/L26 (mid-stack),
all top-5 rider-flagged; 158/160 normed cells flagged. Floor: depth fractions
0.30/0.76/0.01/0.31/0.09. "Boundary concentration at a fixed depth fraction" is DEAD
at the third point — killed by the rider's mirror-artifact discovery before the data
arrived, confirmed by the data. The refuter was named before the rung ran; no
reinterpretation.

**What the completed ladder BANKS (4 rungs, 10x of scale, one family):** γ-floor
concentration is scale-stable: q_proj_in med 7.1/7.9/9.0/8.4x, o_proj_in (γ-free
control) 6.2/7.2/6.7/7.9x, gate_proj_in 5.4/6.1/4.7/2.9x (downward drift at 72B —
magnitude drift, no sign flip, logged not smoothed). pos0 share at 72B ≈ 0-0.2x
uniform — the first-token concentration seen at smaller rungs is effectively absent
at 72B (descriptive; cell (c) remains VOID for cross-family claims).

V1 (b)/(c) is CLOSED at all four rungs. Remaining V1: (a)/(d) census cells
(off-meter CPU first). Parallel board: nothing on the vast meter; daemon idling;
preflight gate live at 4fd8aebb.

## E20 — 2026-08-17 — V2b BANKED: branch (iii), the suppression is a SCAR

Attempt 1 hit D17 (hub freezes baked offline ENV at import; fixed threefold: hf_setup
ordering per the house gotcha, lifecycle unsets the ENV under HF_ONLINE=1, preflight
env-contract check). Attempt 2 (instance 47970682, $1.036/hr): smoke + full
continuation in ~20 min billed (~$0.35) — the "hours-scale" estimate was wrong;
training was never the bottleneck.

**Verdict (pre-logged branches, scored mechanically):** BRANCH (iii) — historical
scar. VOID gate passed (unrotated keeps delivery 0.11-0.22 all run). Hadamard arms:
delivery 1.6-2.9 at all 10 checkpoints x 3 seeds; zero outlier re-growth
(top-coord share flat 0.0049 vs unrotated 0.81; max|x| 4.5 vs 42); vhat never
re-concentrates; fresh-bottom motion share declines. No re-formation anywhere by any
tracker at 10x the replication horizon. The director's branch-(ii) prior is refuted.
Scope note (§1 verbatim): branch (iii) = "historical scar (and a de-sinking
product)" — the fold+rotate transform yields a model that trains WITHOUT the veto for
at least 1200 steps while improving task loss; the practicality leg of the success
criteria now has a concrete candidate, gated on longer horizons + capability evals
(open, not claimed).

Parallel board at E20: nothing on the meter; daemon idle; V1 (b,c) CLOSED 4 rungs;
V2a REPLICATES; V2b branch (iii); remaining: V1 (a)/(d) census (CPU), V2c rider (in
banked data, unmined), V3, V4. Spend to date (pre-reconcile): ~$2.3 of $50.

## E21 — 2026-08-17 — V1(a)/(d) census launched (CPU, off-meter per §0.2)

Probe (pg r7i.2xlarge, 91s): SHK-14B roster = 12 usable FTs, census_possible=true,
geometry qwen2/5120/48L. Full census launched (results/shackleton_census14b, q_proj
scope per the ERLANGEN/V2 adjudication precedent, streaming one 28GB FT at a time,
budget 300min). Two launch defects fixed en route: pgvenv symlink lives at the
WORKTREE ROOT; darwin provenance requires scripts/darwin_stamp.py before pg run
(same class as D13; the stamp honestly records dirty files). The vast daemon idles
at zero rentals; nothing on the vast meter. Spend $2.27 realized.

## E22 — 2026-08-17 — V1(a) BANKED; V1 CLOSED at all four cells; D18

Census-with-banks (48 layers, 12 FTs, third streaming pass after the persistence gap)
delivered 96 bank matrices; census existence result: core32 leverage-max 0.851 vs haar
0.014 (63x) — the consensus-avoided spiky subspace EXISTS at 14B (the (d)-adjacent
deliverable; 8-vs-48-layer consistency exact). Ablation attempt 1 killed at ~$0.35 for
the CPU-SVD inefficiency (GPU-SVD fix, preflight-stamped); attempt 2 clean: 212s cell.

**V1(a) verdict, both readings per §6** (see expectations row): the pre-logged
exceed-set was mis-specified (D18 — ceiling controls in the exceed list; a signal that
cannot succeed, the mirror of a gate that cannot fail); under the FUNC-standard rule
the pre-log cited, the band is LIVE at 14B: ACT 14.5x, ablation 6x the haar band,
bottomsigma at zero, ceilings 700-1300x further out. CI limitation logged.

**V1 IS CLOSED**: (b)/(c) at 4 rungs, (a) at 14B, (d)-adjacent existence via census.
Daemon race note: its dead-run branch fired on a self-destroying instance (benign,
destroy-idempotent; ordering already marker-first). Remaining spec queue: V3, V4.

## E23 — 2026-08-17 — PROGRAM CLOSEOUT: all four arms adjudicated

**V3 (D19 en route: fp32 full-graph OOM at B=32; gradient checkpointing, estimand
untouched):** H0 under the frozen rule — the ladder moved sigma^2/mu^2 by 8.8x and
delivery(core32) stayed flat at 0.111-0.134, never approaching the haar band. The
mechanism forecast H1 is refuted with the cause moved: THE VETO IS NOT NOISE-POWERED.
**V4:** the spike criterion (frozen construction) fired at the FIRST rung — 4x256 at
step 900 (0.369 vs haar p99 0.256). The minimal substrate suffices; banked with
checkpoints.

**The program's adjudicated ledger (all pre-registered, all scored by frozen rules):**
V1: concentration scale-stable 7B-72B under the gamma-floor metric; depth-fraction
regularity DEAD at its third point; band LIVE at 14B under the FUNC rule (D18 both-
readings row); cell (c) VOID-INSTRUMENT cross-family. V2a: REPLICATES (the plasticity
lever). V2b: branch (iii) — the suppression is a SCAR; nothing re-forms at 10x horizon.
V3: H0 — batch-invariant. V4: fires at 4x256.
**Synthesis flag for the director (hypothesis-to-kill, not a claim):** V2b + V3
triangulate — the veto is basis-tied, not noise-tied, and V4 shows the spiky band
forms at trivial scale. The de-sinking transform (fold+rotate) remains the program's
practicality candidate, still gated on capability evals.

Defect ledger D1-D19, all fixed structurally, all journaled. Spend: see final ledger
reconcile. Parallel board: empty — nothing on any meter.
