# Lens 3 — safety, trust, and the skill-sharing community

## 3.1 Durable safety behaviors (the vault applied to a machine that touches things)
W1-L: functional edits in the sink erode 4.7x slower than in the highway. Install
safety-critical behaviors (force limits semantics, keep-away responses, stop-word
compliance) as sink-placed edits -> they survive the user's own fine-tuning better
than anywhere else in the network. Honest scope: 4.7x is differential, not absolute;
150-step measurement; a physical robot demands the erosion CURVE (M-4) first. But the
direction is exactly right: the robot's constitution lives where gradient descent
cannot easily rewrite it.

## 3.2 The check-engine light (OOD telemetry on metal)
Sink-energy bands as the runtime anomaly detector (AUC 0.69 on text; unmeasured on
robot sensors): novel object, weird lighting, unfamiliar room -> band deviation ->
slow mode / ask for help. A $660 robot with a $0 introspection channel. First test:
MuJoCo distribution shifts (new objects/textures), band-deviation ROC on the SmolVLA
trunk.

## 3.3 Skill-hub provenance (the community angle)
XLeRobot users share checkpoints freely. Our fingerprint (r=1.000 duplicate detection,
recipe-class clustering) as skill-hub infrastructure: lineage labels on shared skills,
duplicate collapse, "this skill was fine-tuned from X's base" — trust layer for a
community that currently shares opaque weight blobs. CPU-only, works today, and the
community is small enough to cover COMPLETELY (the whole hub as one atlas).

## 3.4 Watermark honesty note
W1-K refuted naive weight stamps (training erases them everywhere). Do NOT pitch
watermarking for skill provenance; fingerprinting (3.3) is the honest tool.

## 3.5 Behavior receipts (erasable-by-construction trial skills)
Skill rental / trial mode: skill confined to highway partition -> subtract on expiry;
residual measured and REPORTED (27-34% leak — "mostly removed, here is the number").
Sold as auditable removal, never as perfect removal. The honesty IS the feature for a
machine in your kitchen.
