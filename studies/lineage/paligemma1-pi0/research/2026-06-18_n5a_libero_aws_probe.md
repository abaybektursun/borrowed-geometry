# §5.3 N5a — AWS LIBERO port: feasibility probe (genuine attempt)

The N5a function arm (π0 robot-task causal validation) needs a LIBERO sim-rollout eval, which exists
only as a Modal app (`modal_libero.py`) and **Modal credits are exhausted**. Rather than assert the
blocker, ATTEMPT the AWS port — the decisive risk is whether **headless EGL rendering + the
LIBERO/MuJoCo env run on the pg AMI** (the DLAMI is not configured for it the way Modal's image was).

## 2026-06-18 — staged feasibility probe

`n5a_libero_probe.py` (CPU/GPU, `--no-weights`): (1) apt the EGL stack + pip the
MuJoCo/robosuite==1.4.1/LIBERO stack (the proven `modal_libero` recipe); (2) `MUJOCO_GL=egl`; (3)
create a `libero_spatial` env, reset+step, **render** → check the EGL image is non-degenerate
(std>1; a black/constant frame = EGL fallback failure). Fail-loud per stage → one run shows exactly
how far the AWS stack gets.

**Decision rule:** FEASIBLE (env renders) → the hard infra works; expand to the lerobot π0 policy +
rollout (software). NOT FEASIBLE (EGL/install fails) → the blocker is **demonstrated with a real
error**, not asserted; §5.3 then genuinely requires Modal credits or a heavier AMI/driver port.

(Note: `modal_libero.py` itself is the *other* frozen-Gemma-4 project's stack — it supplies the
image recipe, not the π0 eval loop; the π0/lerobot integration is additional software on top.)

**Result: FEASIBLE — the AWS "infra-blocker" was WRONG (a fixable install, not a hard wall).**

| probe | got to | fix |
|---|---|---|
| 1 (`i-0f18bf03`) | apt EGL ✓; pip FAILED | `evdev` C-ext needs `Python.h` → add `python3-dev build-essential` |
| 2 (`i-07e7c1c9`) | apt+pip ✓; `import libero` FAILED | `-e` egg-link not on venv path → `cd /opt/libero && pip install -e .` + `sys.path.insert(0,"/opt/libero")` |
| 3 (`i-0905709b`, exit=0) | **EGL render WORKS** | — |

**Probe-3:** `libero_spatial` env created, reset+step, **EGL-rendered** `(128,128,3)` frames with
`std≈50.3` (non-degenerate — real rendering, not an EGL fallback). ⇒ the LIBERO/MuJoCo/EGL sim runs on
the pg AMI; **§5.3 is NOT infra-blocked.** My earlier "INFRA-BLOCKED" assertion (RESEARCH_INDEX §5.3,
program journal) was **wrong** — asserted without attempting. The actual blocker was two missing-package
install issues, both fixed. Correcting the record.

**Remaining for the function arm (software, not infra):** load the lerobot π0 (`lerobot/pi0_base`)
policy, run rollouts on a LIBERO suite, measure success rate → does the π0 backbone perform the robot
task (connecting to §5.1: text-reasoning deleted — is robot control intact?). **Building the π0 eval.**

## 2026-06-18 — π0 rollout: hand-rolled mapping → version drift → pivot to the OFFICIAL lerobot eval

Built `n5a_pi0_libero_eval.py` to drive `lerobot/pi0_base` through a hand-rolled obs→action map. The
rollout cleared a chain of *software* hurdles, each fixed (none was the infra wall I had wrongly
asserted):

| rollout | got to | fix |
|---|---|---|
| 1 | `lerobot` from PyPI lacks pi0 | install `lerobot[pi0] @ git+…` (PEP 508, not `#egg=`) |
| 2 | `LocalEntryNotFoundError` (HF offline) | `hf_online_setup()` before `from_pretrained` |
| 3 | `KeyError observation.language.tokens` | pre-tokenize instruction (PaliGemma tok) + masks |
| 4 | `where expected bool, got Long` | language masks → `.bool()` (π0 uses them in `torch.where`) |
| 5 | π0 loads, config verified, full forward reached → **`create_causal_mask() got an unexpected keyword argument 'cache_position'`** | lerobot↔transformers **version drift** |

Rollout-5 is the decisive one: π0 *loads* (config: 3×224² cameras, 32-dim state, 32-dim action,
`n_action_steps=50`), the whole obs pipeline assembles, and execution reaches
`paligemma.model.language_model.forward` — i.e. the **entire AWS LIBERO+π0 stack runs**; the sole
remaining failure is an upstream **dependency-pin** mismatch. lerobot `main` now requires
`transformers>=5.4.0,<5.6.0` (v5) and renamed the pi extra `pi0`→`pi`, so my `lerobot[pi0]` install
silently skipped the transformers pin, leaving the base image's older `create_causal_mask` (no
`cache_position`). This is a **known, actively-broken** lerobot situation (issues #2179, #2305, #2319,
#2641, #2697, #1406 — incl. pi0_base weight-key mismatch with transformers≥4.52), not an AWS/our-infra
blocker.

**Pivot (CLAUDE.md: simplicity is religious).** Drop the hand-rolled mapping entirely and use lerobot's
**own** eval harness, per the [lerobot LIBERO docs](https://huggingface.co/docs/lerobot/main/en/libero):
`lerobot-eval --env.type=libero --policy.path=lerobot/pi05_libero_finetuned --policy.n_action_steps=10`.
This (a) builds the LIBERO env + correct obs/action/**normalization** itself — no guesswork; (b) pulls
the maintainer-pinned transformers via the `[libero,pi]` extras — kills the version drift; (c) uses a
**LIBERO-finetuned** checkpoint → a REAL success rate (lerobot reports **97.5%** avg; community repro
~72% — issue #2114), not my zero-shot `pi0_base` guess. `n5a_pi0_libero_eval.py` rewritten to this path;
first eval: `libero_spatial`, tasks [0,1,2], 3 episodes.
