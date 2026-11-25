# Engineering plan — PaliGemma 2 feature-lineage harness on Modal

> **Crosscoder note (added 2026-09-03).** Any statement in this document of the form "a crosscoder shows
> the features are preserved / survival ≈ 1.0" on the gemma-2-2b → PaliGemma-2 pair traces to the
> HELMHOLTZ-1 crosscoder, which had **FVU 8.6** — a reconstruction worse than predicting the mean. That
> object explained nothing and the claim never had evidence: it is **VOID** (C6). The only well-fit
> crosscoder on this pair (C7, FVU 0.02–0.13) was fitted on multimodal activations that are 96 % image
> tokens and says nothing about the text forward; the text-forward version (C8) has never been run.
> Statuses: `studies/lineage/CLAIMS_LEDGER.md`; account: `studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`.

Companion to `research/2026-05-26_paligemma_before_after_interp_spec.md` (the
pre-registration). The spec says *what* to measure; this says *how the machine
runs* — image, caching, storage, GPU, and the principles that keep it well-oiled.
Verified against live Modal docs + PyPI on 2026-05-26.

**Code:** `infra/modal_pg.py` (app) + `infra/pg/entities.py` (registry + G0 verify).
Built on the shared `infra/image_base.py` (single latest-stable torch source).

---

## 1. Target & constraints

- **GPU:** B200 first (newest → most price-efficient per work-unit), H200 fallback.
  `gpu=["B200", "H200"]`. B200 $6.25/hr, H200 $4.54/hr (Modal, per-second billing).
- **Latest-stable everything, one track.** No parallel legacy image. Bump versions
  in `image_base.py`; all apps inherit. (feedback_latest_stable_pytorch.)
- **Gated repos.** Every PaliGemma/Gemma checkpoint is gated → `hf-token` secret +
  accepted license, or downloads 401.
- **Fail loud.** No try/except swallowing. A wrong assumption raises with a trace.

## 2. The image (two, each minimal-for-purpose)

| Image | Purpose | Contents |
|---|---|---|
| `seed_image` | download weights | `debian_slim(3.12)` + `huggingface_hub==1.16.1` only — no torch (don't pull a GPU stack just to fetch files) |
| `research_image` | all GPU work | `vla_image_base()` (torch 2.12.0, torchvision 0.27.0, transformers 5.x, accelerate, safetensors, numpy 2.4.6, Pillow) + `nnsight 0.7.0`, `datasets 4.8.5`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `einops 0.8.2` |

**Verified version facts (2026-05-26):**
- **torch 2.12.0 / torchvision 0.27.0** — the PyPI-default wheel for 2.12 *is* the
  **cu130** build, which covers Blackwell sm_100 (B200). No `--index-url` needed.
  **CONFIRMED 2026-05-26:** `torch==2.12.0+cu130` ran a PG2 forward on a real
  NVIDIA B200 (smoke). Needs NVIDIA driver ≥ 580.65.06 (Modal B200 satisfies).
- **transformers 5.9.0** — PaliGemma 2 = `PaliGemmaForConditionalGeneration` +
  `PaliGemmaProcessor` (no separate "PaliGemma2" class; Gemma 2 decoder inside).
  v5 requires `attn_implementation=` **explicit** — we pass `"sdpa"` (use `"eager"`
  only for attention-pattern introspection).
- **numpy 2.x** is fine with torch 2.12 — no downpin.

**Deliberately OUT (and why):**
- **sae-lens** — 6.44.0 pins `transformer-lens==2.16.1`, which conflicts with
  transformers 5.x. Gemma Scope JumpReLU SAEs are loaded **directly** from
  `google/gemma-scope-2b-pt-res` (params are self-contained: W_enc/W_dec/threshold/
  b_enc/b_dec). Keeps the main env clean.
- **flash-attn** — SDPA suffices for Gemma2/PaliGemma2; no prebuilt cu130/sm_100
  wheel exists and a source build on a fresh CUDA major is brittle.
- **peft** (LoRA for the A1 transfer recipe) — **deferred to the A1 build** (runbook
  step 5), in a thin extension of `research_image`. Its exact version is verified
  against transformers 5.9 at G0, not guessed now.

**Layer-cache order** (Modal caches per layer; a changed layer cascades rebuilds):
expensive pip layers first, `add_local_dir("infra", …)` **last**. Editing harness
code never reinstalls torch.

## 3. Caching & storage — what, where, why

The central question. Four volumes, `pg-` namespaced (no collision with
`gemma-4-31b` / `ntm-vla-*` / `compress-results`):

| Volume | Mount | Holds | Why it exists |
|---|---|---|---|
| `pg-hf-cache` | `/cache/hf` | all model weights + HF datasets | **download once.** `HF_HUB_CACHE` points here → `from_pretrained` resolves from cache, never re-downloads. ~30 GB (3B≈6, 10B≈20, gemma-2-2b≈5, SigLIP≈1.5, Gemma Scope≈few) |
| `pg-activations` | `/vol/activations` | harvested activations, content-hash keyed | **compute once, read many.** ≥50k activations × layers is the expensive recompute (W2/W3); cache keyed by (model, layer, site, stimulus-hash) |
| `pg-results` | `/vol/results` | metrics.json, lineage-map rows, interp-object ckpts, manifests, synthetic stimuli | the deliverables + the §9 reproducibility deposit; per-run subdirs |
| `pg-jit` | `/vol/jit` | torch inductor compiled kernels, per-arch `sm{maj}{mn}` | avoid the cross-arch recompile trap: B200=sm_100, H200/H100=sm_90 share a volume but **not** a subdir |

**Six caching layers total:** (1) model weights → `pg-hf-cache`; (2) datasets →
`pg-hf-cache`; (3) activations → `pg-activations`; (4) compiled kernels → `pg-jit`;
(5) image layers → Modal's layer cache (order discipline above); (6) trained interp
objects (crosscoders, vision SAEs) → `pg-results` so re-analysis never retrains.

**HF download wiring (the "don't re-download" flow):**
```
HF_HOME=/cache/hf  HF_HUB_CACHE=/cache/hf/hub  HF_XET_HIGH_PERFORMANCE=1
seed_models([...]) → snapshot_download(repo, revision) → lands in cache → commit()
later: from_pretrained(repo) → resolved from the mounted volume, 0 bytes downloaded
```
`HF_XET_HIGH_PERFORMANCE=1` is the current accelerated stack (hf-xet, supersedes
`hf_transfer`). Seeding is idempotent — `snapshot_download` skips present files.

**Concurrency gotcha (both volume versions):** last-write-wins on the *same* file.
Every parallel worker writes to a **distinct subdir** (keyed by run-id / config) —
never N writers to one file. `pg-activations` should move to `version=2`
(`from_name(..., version=2)`) once file count exceeds ~50k inodes; v1 is correct and
safe until then.

## 4. GPU & cost

- `gpu=["B200","H200"]` on every GPU function; Modal picks the first available.
- `scaledown_window` lets idle containers scale to zero (per-second billing → no idle cost).
- Per-arch jit cache (`_set_jit_cache`) so a B200→H200 fallback doesn't recompile.
- Budget (spec §8.5): MDE ~15–30 GPU-h; full program ~95–130 GPU-h → low-hundreds USD.

## 5. Engineering principles (the contract)

1. **Single source of truth for entities** — `infra/pg/entities.py`, never hardcoded
   repo IDs / module names in prompts or scattered code (CLAUDE.md + spec §3).
2. **Pin versions + revisions.** Versions in `image_base.py`; commit SHAs pinned at G0
   by `verify_entities` → manifest (§9). Exact pins frozen at GF.
3. **Introspect, don't assume** — submodule names read from the loaded model, asserted
   against `EXPECTED_SUBMODULES`; mismatch HALTs (G0).
4. **Download once, cache aggressively, recompute never** (§3).
5. **Fail loud** — no try/except hiding; loud asserts on harness contracts.
6. **Determinism** — pinned seeds + deterministic activation-harvest flag (§9).
7. **Distinct output paths per parallel worker** (last-write-wins gotcha).
8. **Idempotent seeding** — safe to re-run.
9. **Thin Modal wrappers, logic in `infra/pg/`** — importable, testable, matches the
   repo's `infra/ + experiments_*/` pattern.
10. **Gate-driven, not all-at-once** — foundation now; per-gate code built when the
    runbook reaches it; **agent HALTS at GF**, never self-approves the freeze.
11. **Latest-stable, single track, most-powerful GPU** — project rules, enforced in
    `image_base.py`.

## 6. Dev loop

- `modal run -m infra.modal_pg::seed|verify|smoke` — ephemeral; add `--detach` for long
  jobs launched from the laptop.
- `modal shell -m infra.modal_pg` — interactive container on the research image.
- Iterate fast: harness edits live in the last (`add_local_dir`) layer → no torch reinstall.

## 7. Mapping to the runbook (spec §0.1)

| Runbook step / gate | Built? | Where |
|---|---|---|
| seed weights | ✅ | `seed_models` |
| step 1 / **G0** entity verify + SHAs + SigLIP/Gemma-Scope surface | ✅ | `verify_entities` |
| harness smoke (load PG2 + forward on Blackwell) | ✅ | `load_smoke` |
| step 2 **P1** positive control (reproduce a PG2 number) | ⏳ next | needs eval battery |
| step 3 controls N1/N3/seed-variance | ⏳ | per-gate |
| step 4 **GF** pilot & freeze (σ_seed, k, thresholds) | ⏳ human-halt | |
| step 5 **A1** LoRA transfer (4 configs) | ⏳ | +peft extension |
| step 6 W1/W3/W4/W5 | ⏳ | per-gate modules |

## 8. Open items at G0

**Resolved by the 2026-05-26 validation run** (verify + smoke, app `ap-7lEx0dd2…`):
- **torch cu130 on Blackwell** — ✅ confirmed (`2.12.0+cu130` forward on NVIDIA B200).
- **Submodule extraction paths** — ✅ introspected: `model.vision_tower`,
  `model.multi_modal_projector`, `model.language_model` (transformers v5 nests under `.model`).
  These are the canonical paths W1/W3/W4 use; recorded in `g0_entities.json`.
- **Pinned commit SHAs** — ✅ in the manifest (PG `96eeb174`, mix `8e40ab4c`, 10b `86f23f04`,
  gemma-2-2b `c5ebcd40`).

**Still open (human G0 sign-off):**
- **SigLIP variant (V0):** vision_config = `siglip_vision_model`, image_size **224**,
  patch_size 14, hidden 1152, 27 layers (= SigLIP-So400m/14). But the public So400m is
  patch14-**384** → PG2's 224 tower is likely a resolution-adapted init, so the vision
  "before" may be approximate (spec §3 caveat). Confirm the exact public init before
  trusting vision-side results; keep `V0.repo_id=None` until then.
- **Gemma Scope revision-match (C5):** confirm the SAEs were trained on the gemma-2-2b
  revision (`c5ebcd40`) PG2's decoder is initialised from; else retrain a matched SAE.
- **peft version** vs transformers 5.9 — verify before the A1 build.
- **Eval prompting:** for pt checkpoints the processor warns when `<image>` tokens are
  absent; the P1/eval-battery code must prompt with explicit image tokens.
