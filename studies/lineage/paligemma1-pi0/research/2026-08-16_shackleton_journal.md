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
