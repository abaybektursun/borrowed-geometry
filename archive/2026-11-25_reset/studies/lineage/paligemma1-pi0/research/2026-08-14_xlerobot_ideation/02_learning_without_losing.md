# Lens 2 — a robot that learns your home without losing its mind

The XLeRobot user's daily loop IS our research question: fine-tune on ~20 teleop
episodes of YOUR kitchen -> risk eating the base policy's general competence. Every
tool below is corpus-free by construction (hobbyists have no pretraining data).

## 2.1 The forgetting gauge in the training loop
Sink-energy telemetry (32 floats/layer, sampled) logged during every hobbyist fine-tune;
alert when the trunk's signature drifts toward the measured damage pattern. Ship as a
lerobot training callback: "your robot is starting to forget — stop or remix." First
test: instrument a 20-episode ACT/SmolVLA fine-tune, correlate gauge vs before/after
battery on the trunk.

## 2.2 Demo-quality scoring (which of my 20 episodes is poison?)
Per-episode gradient-sink alignment (M-E4's instrument) as a data-quality dial for
teleop demos: episodes whose gradients attack the conserved structure are flagged;
hobbyist re-records 3 bad demos instead of debugging a mysteriously worse robot.
Cheap, immediate, hobbyist-legible.

## 2.3 Skills-as-tenants: sequential learning with subspace bookkeeping
Task N confined to its highway partition + reset-button subtraction (leak measured
27-34% — honesty: partial, not exact). The home robot's skill timeline becomes an
auditable ledger: what was learned when, removable on demand. Continual-learning
incumbents (EWC, replay-of-demos) as mandatory comparisons — we lost to EWC once
already; the robot setting changes the constraint (demos are replayable here! the
incumbent is STRONG on-platform — say so).

## 2.4 The breathe dial for robot fine-tuning
W1-S: subspace second-moment override releases 21x motion at flat cost; g4 slightly
BETTER than stock. Robot fine-tuning is the highest-value place to test whether
controlled sink motion buys adaptation speed on 20-episode budgets (sample efficiency
is everything at hobbyist scale).

## 2.5 Home-context burning (576-float personalization) — speculative
IF the ICL chain (M-AB) lands: burn "this house" (layout, object vocabulary, lighting)
into per-layer sink biases — personalization without touching the policy weights,
stackable with any skill cartridge by subspace disjointness. The most magical UX if it
works: new-home setup = one calibration walk, 2KB file.
