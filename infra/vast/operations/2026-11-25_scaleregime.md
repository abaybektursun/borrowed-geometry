# Vast.ai Operations Log — SCALEREGIME (2026-11-25)

- **Reason for pivot:** Colab `/tun/m/assign` returned HTTP 503 (`Service Unavailable`) across `G4`, `A100`, `H100`, and 2nd `L4` at 08:31–08:47Z (`w0-qwen3-1.7b-a1` ran on Colab `L4` for `0.22 CU` = `$0.022`).
- **Vast.ai starting credit:** `$21.25` (2026-11-25 08:47Z).
- **Provisioned instances (08:49Z):**
  - `62493202` (`scaleregime-96g`): `1× RTX PRO 6000 WS` (96 GB), `$1.469/hr`, `5,318 Mbps` down, `280 GB` disk, `ssh1.vast.ai:33444`.
  - `62493204` (`scaleregime-48g`): `1× L40S` (45 GB), `$0.468/hr`, `17,894 Mbps` down, `180 GB` disk, `ssh3.vast.ai:26488`.
- **Teardown rule:** Destroy both instances immediately after Waves 0–3 (and Wave 4 if triggered) finish and all artifacts are verified locally and mirrored to S3 `s3://pg-lineage-769063704696/results/scaleregime/`.
- **Final teardown & spend (2026-11-25 17:51Z):**
  - Vast.ai `62493204` (`L40S 45GB`, `$0.468/hr`): ran Wave 0/1/2/4 small-to-medium models (`0.6B–14B`, `OLMoE`); destroyed cleanly after Wave 4 completion (~4.5h, `~$2.10`).
  - Vast.ai `62493202` (`RTX PRO 6000 WS 96GB`, `$1.469–$1.596/hr`): ran Wave 0/1/2/4 large models (`32B`, `30B-A3B`, `30B-A3B-Base`, `35B-A3B`) + Wave 3 sealed `gemma-4-26B-A4B-it` & `gemma-4-31B-it`; destroyed cleanly at `17:49Z` (~9.0h, `~$14.00`). Verified `vastai show instances` = `Total: 0 instances`.
  - Free Colab Ultra `L4 24GB`: ran Wave 0 `Qwen3-1.7B` (`0.22 CU`) + Wave 3 sealed `gemma-4-E2B-it` & `gemma-4-E4B-it` (`w3-e2b-e4b`, `3.15 CU`, plus brief earlier probe). Total Colab spend: `~6.51 CU` (`3,051.00 -> 3,044.49 CU`, `0.21%` of balance). Verified `./infra/colab/cb audit` = `0 active assignments, 0 orphans`.
  - S3 mirror complete: `w0/`, `w1/`, `w2/`, `w2_pre/`, `w3/`, `w4/` synced to `s3://pg-lineage-769063704696/results/scaleregime/`.
