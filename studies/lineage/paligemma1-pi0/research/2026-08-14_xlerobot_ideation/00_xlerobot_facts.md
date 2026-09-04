# XLeRobot — verified facts (web, 2026-08-14; claim-level reads pending before any spec)

- $579-660 open-source (MIT) dual-arm mobile home robot: 2x SO-101 arms (5-DOF,
  STS3215 servos, ~40cm reach, 0.6-1kg payload/arm) + omni-wheel holonomic base on an
  IKEA cart. github.com/Vector-Wangel/XLeRobot
- Compute: laptop primary; Raspberry Pi optional (+$79). NO big onboard GPU — edge
  constraints are REAL here, which is exactly where our quantization/format results bite.
- Software: LeRobot plug-and-play. Official docs for ACT and SmolVLA policies
  (xlerobot.readthedocs.io: VLA_ACT, VLA_smol). Three-camera recording config.
  Teleop: keyboard / Xbox / Joycon / VR. MuJoCo sim + sim2real path exists.
- Training reality: ~20 teleop episodes trains a task (drawer open -> pick -> place ->
  close reported). Hobbyist-scale data, hobbyist-scale budgets.
- SmolVLA: action space <=32D dynamic padding; VLM trunk + action expert — SAME
  architecture class as our lineage (pi0-style), at a scale that fits ONE L40S natively
  (no CPU-offload tax). Already in MERCATOR's VLA roster (M-9b/W0-5 adjacent).

## Why this platform is unusually well-matched to our program
1. Same model family class as our science (VLA = VLM trunk + action head).
2. Small enough that every instrument we own runs cheap (banks, telemetry, erosion).
3. Hobbyist fine-tuning is the NORM here — the forgetting/retention problem is the
   daily lived experience of every user, not a corner case.
4. Community shares checkpoints freely -> provenance/skill-hub tools have a real
   audience.
5. We can physically own one for the price of ~2 GPU-days.
