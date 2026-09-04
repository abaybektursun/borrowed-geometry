# Lens 1 — deployment & serving on a $660 robot (edge constraints are the point)

## 1.1 Skill cartridges (highway-delta task packets)
W1-D measured: rank-8 universal-basis delta carries 75.3% of task capability at half
the ship cost. On XLeRobot that's a SKILL as a ~10-100 KB file: "wipe-table.skill",
"load-dishwasher.skill". Stream over home WiFi in milliseconds; hot-swap per task; the
base policy never changes. The robot's skill library = a directory of tiny coefficient
files against one shipped basis. First test: two lerobot tasks, cartridge-swap vs full
checkpoint swap, success-rate delta + swap latency.

## 1.2 Sink-protected quantization for Pi-class compute
The robot's compute budget is a laptop or a Raspberry Pi — VLA inference at INT4 is the
difference between usable and not. Our measured win (core-column fp16 protection beats
outlier-column at 3-5 bits) applies directly to the SmolVLA trunk once its banks exist
(one census job). Deliverable: a quantized SmolVLA that runs on the Pi with measured
success-rate cost, protection list from OUR instrument. Sim (MuJoCo) gates before metal.

## 1.3 Rate-of-change checkpoint format for OTA fleets
Stable block (sink slice, shipped once per policy family, leak-law-priced) + per-skill
highway motion files. A fleet of XLeRobots updates over low bandwidth: base anatomy
almost never ships; skills ship constantly and tiny. This is queue item 6 with a
physical customer.

## 1.4 KV-cache / activation quantization for long-horizon tasks
Long-horizon home tasks (tidy the room) = long context on tiny memory. Sink-routed
activation quantization (T7 mechanism, 1.0-2.2x measured) targets exactly this.

## 1.5 Cross-unit skill portability (curiosity-flavored practical)
Two XLeRobot units differ (calibration, servo wear, camera mounting). Do highway-
coefficient skills transfer between units better or worse than full-checkpoint skills?
If the universal basis absorbs unit-idiosyncrasy into the untouched remainder, cartridges
are MORE portable than checkpoints — a real finding about what the highway encodes.
