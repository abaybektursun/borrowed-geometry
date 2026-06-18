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
