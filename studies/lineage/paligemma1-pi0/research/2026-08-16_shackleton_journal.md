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
