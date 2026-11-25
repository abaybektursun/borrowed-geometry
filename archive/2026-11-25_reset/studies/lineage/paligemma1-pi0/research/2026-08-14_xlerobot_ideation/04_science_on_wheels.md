# Lens 4 — science on wheels (the curiosity arms only a physical robot enables)

## 4.1 THE LONGITUDINAL EXPERIMENT (my favorite; nothing like it exists anywhere)
A robot that LIVES: months of continual operation in a real home — teleop corrections,
periodic fine-tunes, task drift, seasonal lighting — while logging its own sink atlas
the entire time (sampled telemetry + weekly bank re-derivation + battery checks).
The first longitudinal in-the-wild record of what continual real-world learning does
to a policy's conserved structure. Every lab studies fine-tuning as an EVENT; a home
robot experiences it as WEATHER. Questions only this can answer: does the sink drift,
season, or stand over months? do skills stratify in the highway like sediment (a
datable geological record of the robot's life)? does real-world operation write where
sim never does? Cost: one XLeRobot + a cron job + patience. Deliverable: the robot's
autobiography, in subspace coordinates.

## 4.2 Sim2real, measured in sink coordinates
Same policy, same tasks, MuJoCo vs metal: where does the residual stream differ?
If the sim2real gap concentrates in specific subspaces (sink? highway? neither?), the
gap becomes a MEASURED object instead of a folklore one — and "domain randomization"
gets a dial to aim at. First test: paired sim/real episodes, per-token e_U profiles,
paired deltas (the B2 machinery verbatim on robot logs).

## 4.3 The embodied resonance test (W1-I on a camera)
Search over VISUAL inputs (procedural scenes in sim) that maximally excite the SmolVLA
trunk's sink. What does the world look like when it screams at a robot's conserved
subspace? Pure curiosity; banked as images; the twin-search control keeps it honest.

## 4.4 Action-expert census (the architecture question pi0 raised, answerable cheap)
SmolVLA = VLM trunk + action expert, like pi0. Build consensus banks over the ACTION
EXPERT from community fine-tunes / our own repeated fine-tunes: does the flow/action
head grow its OWN sink, or is the sink a language-trunk phenomenon? Directly extends
M-A5 (regime probe) onto the platform; informs every VLA claim we ever make.

## 4.5 The image-into-sink discriminator, third instrument
pi0 relocated image energy INTO the sink (54%, unconfirmed mechanism). Does the same
signature appear when a SmolVLA is aggressively robot-fine-tuned on XLeRobot demos —
at 1/100 the scale, on hardware we own, with checkpoints every step? If yes: the
relocation is a general VLA-training signature, reproducible on a $660 robot; the
LACUNA mechanism story gets its cheapest possible test bench.
