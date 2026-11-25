# S-tier scoop search — brief for the literature sub-agent

**Date:** 2026-08-22. **Purpose:** before we commit compute to three research directions, find every
paper that already does something similar. The failure we are guarding against: on 2026-05 an agent
told us "no such studies exist" and it was false; on 2026-08-22 our own index said "only 3 papers ran
an n>1 chain" and a 62-paper search killed that in one pass. **Your job is to kill the claims below,
not to confirm them.** A search that returns "nothing found" must show its queries, or it is worthless.

Read the whole brief before searching. Read **§5 Rules** twice.

**Every arXiv ID in this brief was resolved against arXiv on 2026-08-22 (title + first author checked).** Still re-verify any ID before you cite it in your result — that is rule 1.

---

## 1. Background you need (two minutes)

We study the **weight delta** ΔW = W_after − W_before of a fine-tune. Our core result, which all three
directions build on:

- Across many fine-tunes of one base model, the deltas all **avoid the same directions** — the
  directions where layer-input activations carry the most energy (high activation energy).
- The gradient pushes hard into those directions; the weights barely move. We call this the
  **gradient sink** (house term; the literature has no name for it — search by *description*).
- **Cause, shown by intervention:** Adam's per-coordinate second-moment normalization. Replace Adam
  with SGD on the same weights and data, and the weights move into those directions.
- Those directions are high-energy but **weakly read** by the next layer ("low reader gain"):
  deleting them costs less than deleting random directions matched on removed activation energy.
- This holds 7B → 72B.

Known nearest priors (do **not** re-report these as discoveries; do report anything *closer*):
`arXiv:2405.16002` (update component aligned with top-Hessian subspace carries no loss decrement) ·
`arXiv:2605.16600` (fine-tune updates vs high-energy q/k directions; their energy-normalized ratio runs
below parity) · `arXiv:2605.10468` (Muon on Adam-pretrained models disrupts pretrained knowledge) ·
`arXiv:2602.07729` (SGD matches AdamW in RLVR; adaptive LR matters less in RL) ·
`arXiv:2605.09608` (Geometry Conflict: Bures-Wasserstein conflict between update covariances predicts
retention loss, |ρₛ|≈0.59 state-relative vs 0.48 update norm) · `arXiv:2512.05117` (Universal Weight
Subspace) · `arXiv:2606.18024` (Catastrophic forgetting is low-rank; NTK closed-form forgetting
predictor before any new-task step).

---

## 2. The lanes, each with a claim to kill (Lanes 0–4 swept 2026-08-22; Lanes 5–6 NOT yet swept)

Each lane has: the claim we want to make, phrased as a falsifiable "nobody has…"; what a **SCOOP**
looks like; queries. Run every query; add your own phrasings. The field uses different words for the
same thing — the synonym lists are not optional.

### LANE 0 — The mechanism itself (everything rests on this)

**Claim to kill:** *No published work identifies a subspace of a pretrained model's weights that
fine-tuning systematically avoids, attributes the avoidance to Adam's second-moment normalization, and
demonstrates it by an optimizer-swap intervention.*

**SCOOP =** a paper with (a) a consensus/shared avoided subspace across fine-tunes, AND (b) Adam named
as cause, AND (c) an intervention (optimizer swap, preconditioner edit, or projection) that moves it.
Any two of three = NEAR-MISS. Report near-misses; they determine how we must cite.

Synonyms — for "avoided directions": *unmoved / frozen / stiff / dormant / suppressed / dead / null /
inert directions*, *low-motion subspace*, *directions fine-tuning never touches*, *conserved
subspace*, *shared null space across fine-tunes*. For "high activation energy": *massive activations*,
*dominant / principal / top-eigen directions of the input covariance*, *high-variance input
directions*, *outlier features*, *heavy channels*. For "Adam suppresses": *adaptive learning rate
shrinks steps in high-gradient coordinates*, *second-moment normalization*, *sign descent*,
*ℓ∞ geometry*, *preconditioner bias*, *effective learning rate per coordinate*.

Queries (run each on arXiv listing search, Semantic Scholar, Google Scholar; then OpenReview):
1. `fine-tuning updates avoid high-variance input directions pretrained transformer`
2. `shared subspace across fine-tuned models that is never updated "null space" consensus`
3. `Adam second moment suppresses movement in high-gradient coordinates pretrained model fine-tuning`
4. `adaptive optimizer effective learning rate per coordinate large gradient small update subspace`
5. `"massive activations" weight update fine-tuning directions avoided OR suppressed`
6. `optimizer swap SGD vs Adam fine-tuning changes which weight directions move pretrained LLM`
7. `directions the gradient is large but the weights do not move Adam normalization`
8. `universal OR shared OR common subspace of fine-tuning updates across many models base model`
9. `where does fine-tuning not go weight space pretrained language model`
10. `implicit bias of Adam fine-tuning pretrained transformer subspace spectral directions`
11. `"sign descent" fine-tuning pretrained weights input covariance principal directions`
12. `deleting high-energy activation directions costs less than random energy-matched control`

### LANE 1 — S1: Pre-flight forgetting forecast from weights alone

**Direction:** before running a post-training stage (SFT → DPO → RL → safety tuning), predict from the
pretrained weights (plus at most a small gradient sample) which capabilities the stage will damage and
by how much; validate on **held-out sequential chains**; beat Geometry Conflict and plain update norm.

**Claim to kill:** *No published predictor of forgetting / capability regression is (a) computed
before the fine-tune runs, from weights or a gradient sample, (b) validated on a held-out sequential
post-training chain the predictor was not fit on, and (c) reported against a baseline predictor.*

**SCOOP =** all of (a)(b)(c). (a)+(c) without held-out = NEAR-MISS. Predicts *target-task* performance
rather than *forgetting* (transferability estimation: LogME, LEEP, H-score, NCE, GBC) = SIBLING, list
them anyway — a reviewer will.

Synonyms — for "forgetting": *catastrophic forgetting, interference, capability regression, alignment
tax, retention loss, drift, knowledge erosion, collateral damage, side effects of fine-tuning*. For
"predict before training": *a priori, pre-hoc, ahead of time, without training, from weights alone,
data-free, zero-shot prediction of fine-tuning outcome, forgetting forecast*. For "chain": *sequential
post-training, multi-stage, continual post-training, SFT then RL, pipeline stages*.

Queries:
1. `predict catastrophic forgetting before fine-tuning from pretrained weights`
2. `forecasting which capabilities fine-tuning will degrade a priori predictor`
3. `alignment tax prediction from weight geometry OR gradient geometry before training`
4. `"scaling laws for forgetting" fine-tuning language models` (known: arXiv:2401.05605, Kalajdzievski — classify)
5. `task similarity predicts forgetting OR interference in sequential fine-tuning LLM held-out`
6. `Fisher information overlap predicts forgetting between tasks language model`
7. `gradient conflict OR gradient similarity predicts retention loss continual post-training`
8. `transferability estimation LogME LEEP predict fine-tuning outcome without training` (SIBLING lane)
9. `NTK OR kernel predictor of forgetting vector before new-task gradient step` (known: arXiv:2606.18024)
10. `which layers OR directions are fragile to fine-tuning predict damage from pretrained model`
11. `"overtrained" OR "catastrophic overtraining" harder to fine-tune sensitivity predictor` (known: arXiv:2503.19206, Springer et al.)
12. `continual post-training SFT DPO RLVR sequential checkpoints forgetting analysis Tulu OR OLMo`
13. `state-relative geometry conflict update covariance retention loss` (find citers of arXiv:2605.09608 — use Semantic Scholar "cited by")
14. `loss of plasticity dormant units predict fine-tuning failure pretrained LLM`
15. `reader gain OR downstream sensitivity of a weight subspace predicts deletion cost OR forgetting`

Also: run **"cited by" on arXiv:2605.09608 and arXiv:2502.04959** in Semantic Scholar and read every
2026 citer. Anyone who builds on Geometry Conflict is in our lane.

### LANE 2 — S2: Optimizer mismatch explained by an Adam-avoided subspace

**Direction:** `arXiv:2605.10468` shows fine-tuning an Adam-pretrained model with Muon damages
pretrained knowledge. We hypothesize the damage is localized to the directions Adam never moved
(the sink), and that projecting the new optimizer's updates out of that subspace removes the penalty.

**Claim to kill:** *No published work localizes optimizer-mismatch damage (Adam-pretrained → Muon /
Shampoo / SOAP / SGD fine-tuning, or the reverse) to a specific weight subspace, or removes the penalty
by constraining the new optimizer's updates to a subspace.*

**SCOOP =** localization to a subspace OR a projection fix with an explained mechanism. "Use LoRA /
smaller LR to reduce the gap" with no subspace = NEAR-MISS (that is 2605.10468 itself).

Synonyms: *optimizer mismatch, optimizer transfer, switching optimizers, warm-start with a different
optimizer, preconditioner mismatch, optimizer state reset, stale second moment, implicit bias
mismatch, spectral descent vs sign descent, orthogonalized updates on Adam-pretrained weights*.

Queries:
1. `optimizer mismatch fine-tuning Adam pretrained Muon degradation mechanism subspace`
2. `switching optimizer mid-training OR at fine-tuning implicit bias mismatch pretrained knowledge`
3. `Muon fine-tuning Adam-pretrained models which directions are damaged spectral`
4. `projecting optimizer updates onto OR out of a subspace removes fine-tuning degradation`
5. `Adam implicit bias ℓ∞ geometry vs Muon spectral norm geometry consequences for fine-tuning`
6. `resetting Adam second moment state fine-tuning damages pretrained model directions`
7. `Shampoo OR SOAP OR Muon fine-tune pretrained transformer forgetting compared to AdamW`
8. `"optimizer transfer" OR "optimizer switching" pretrained language model fine-tuning`
9. `preconditioner-aware fine-tuning constrain updates to Adam-visited subspace`
10. `why does fine-tuning with a different optimizer break a pretrained model`
11. `rotational equilibrium OR effective learning rate mismatch fine-tuning pretrained weights`
12. `"cited by" arXiv:2605.10468` (Semantic Scholar) — read every citer.

### LANE 3 — S3: RL vs SFT delta geometry relative to the sink, with matched nulls

**Direction:** the field says RL updates are sparse, live off the principal directions, and forget
less. We ask whether RL's delta geometry is simply the Adam sink with a small effective step — and
whether RL and SFT deltas occupy the avoided subspace at different rates, judged against an
**energy-matched** null rather than a random or isotropic one.

**Claim to kill:** *No published work (a) compares RL and SFT weight deltas in the same
high-activation-energy / consensus-avoided basis, (b) attributes the RL geometry to optimizer
normalization rather than to the RL objective, or (c) uses an energy- or spectrum-matched null.*

**SCOOP =** (a) with (b) or (c). Known near-misses you must classify, not rediscover:

- **`arXiv:2511.08567` — *The Path Not Taken: RLVR Provably Learns Off the Principals* (Zhu et al.,
  Meta AI / UT Austin, 2025). CLASSIFY THIS FIRST.** It explains RL's off-principal, sparse-looking
  updates with a "Three-Gate Theory": Gate I KL anchor, Gate II *model geometry* steering the step off
  principal directions into low-curvature, spectrum-preserving subspaces, Gate III precision hiding
  micro-updates. That is a **competing explanation** to ours (optimizer normalization). Read the full
  text and answer: does it test Adam vs SGD? does it use any matched null? does Gate II's "model
  geometry" coincide with the high-activation-energy directions? Also read its citers (e.g.
  `arXiv:2601.09361` GeoRA).
- `arXiv:2505.11711` — *Reinforcement Learning Finetunes Small Subnetworks in LLMs* (Mukherjee et al.)
- `arXiv:2509.04259` — *RL's Razor: Why Online RL Forgets Less* (Shenfeld, Pari, Agrawal) — KL-minimal
  solutions; forgetting tracks KL to base. Function-space, not weight-space.
- `arXiv:2510.18874` — *Retaining by Doing* (Chen, Razin, Narasimhan, Chen) — on-policy data, not KL
  regularization, is what reduces forgetting.
- `arXiv:2602.07729` — *Do We Need Adam?* — SGD matches AdamW in RLVR.
- *SFT Memorizes, RL Generalizes* (Chu et al., 2025) — find and verify the ID.

Synonyms: *RLVR, GRPO, PPO, DPO deltas; update sparsity; off-principal; low spectral drift; parameter
subnetwork; rank of RL update; KL-minimal; on-policy forgets less; weight-space footprint of RL*.

Queries:
1. `RL fine-tuning weight updates off-principal directions spectral drift mechanism optimizer`
2. `reinforcement learning updates sparse subnetwork LLM cause Adam OR learning rate OR gradient scale`
3. `RL vs SFT weight delta geometry principal angles subspace overlap same base model`
4. `why does RL forget less than SFT weight space explanation`
5. `RLVR learns off the principals input covariance OR activation energy directions`
6. `"GRPO" OR "PPO" weight delta low rank sparse spectral analysis pretrained directions`
7. `RL fine-tuning updates random OR matched null control sparsity is an artifact`
8. `DPO vs RLVR vs SFT parameter update comparison singular vectors base model`
9. `RL update sparsity explained by optimizer normalization OR small effective step size`
10. `energy-matched OR spectrum-matched random subspace control fine-tuning delta analysis`
11. `"cited by"` on *The Path Not Taken* and arXiv:2602.07729 — read every 2026 citer.

### LANE 4 (optional, run if budget remains) — A1: tamper-resistance via optimizer-avoided subspace

**Claim to kill:** *No published defense against fine-tuning attacks places the protected behavior in
a subspace the attacker's optimizer cannot move (optimizer-aware placement), as opposed to
meta-learning, representation noising, or loss-landscape shaping.*

Known siblings (classify, don't rediscover): TAR (arXiv:2408.00761, Tamirisa et al.), RepNoise
(arXiv:2405.14577, Rosati et al.), SOPHON (arXiv:2404.12699, Deng et al.), Booster, Self-Destructing
Models, "unfine-tunable" / "immunization" — find and verify IDs for the last three.

Queries: `tamper-resistant fine-tuning defense subspace Adam cannot move` · `optimizer-aware OR
preconditioner-aware safeguard against harmful fine-tuning` · `place safety behavior in directions
fine-tuning does not update` · `immunization against fine-tuning weight subspace geometry` ·
`"cited by"` on arXiv:2408.00761, 2026 only.

### LANE 5 (added 2026-08-22 after the first sweep) — Muon natural experiment: is the avoided subspace optimizer-made?

**Direction:** our mechanism says the avoided high-activation-energy subspace is created by Adam's
normalization; the rival (arXiv:2605.16600) says it is anisotropic gradient accumulation, optimizer-
independent. Muon-pretrained models (Moonlight arXiv:2502.16982, Kimi K2) are a natural experiment:
fine-tunes of a Muon-pretrained base should NOT avoid the high-activation-energy directions the way
fine-tunes of an AdamW-pretrained base do.

**Claim to kill:** *No published work compares the weight-space geometry of fine-tuning updates
(which directions are avoided, relative to the input-activation covariance) between models pretrained
with different optimizers.*

**SCOOP =** any paper that fine-tunes both a Muon-pretrained and an Adam-pretrained base and reports
where the updates go in a shared basis. Accuracy/robustness-only comparisons = SIBLING.

Known (classify, don't rediscover): arXiv:2606.09658 (*Muon Learns More Robust and Transferable
Features than Adam* — fine-tunes both; accuracy/robustness only; no weight geometry) ·
arXiv:2605.02105 (*Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting* — pretraining
optimizer changes later forgetting; mechanism = flatness; OLMo-2-1B; no subspace) · arXiv:2605.06654 ·
arXiv:2605.10468 · arXiv:2602.17080 (*Adam Improves Muon*).

Synonyms: *pretraining optimizer, optimizer-induced geometry, implicit bias of the pretraining
optimizer, Muon-trained checkpoint, orthogonalized updates, spectral descent, plasticity of
Muon-pretrained models, post-training of Kimi/Moonlight*.

Queries:
1. `fine-tuning Muon-pretrained model which weight directions move compared to Adam-pretrained`
2. `implicit bias of pretraining optimizer shapes fine-tuning update subspace Muon Adam`
3. `Moonlight OR "Kimi K2" fine-tuning weight update analysis subspace OR singular OR covariance`
4. `optimizer-induced weight geometry pretrained checkpoint downstream adaptation directions avoided`
5. `Muon pretrained models forget less OR more under fine-tuning mechanism weight space`
6. `pretraining optimizer determines post-training plasticity activation covariance eigenbasis`
7. `"cited by"` on arXiv:2605.02105, 2605.06654, 2605.10468, 2606.09658 — read every citer.

### LANE 6 (added 2026-08-22) — Catastrophic overtraining as growth of the avoided band

**Direction:** "Overtrained models are harder to fine-tune" (arXiv:2503.19206). Prediction: the
Adam-avoided high-energy band grows with pretraining tokens (measurable on OLMo intermediate
checkpoints), so later checkpoints have less room to move, and band size predicts per-checkpoint
fine-tuning fragility beyond top-Hessian sharpness.

**Claim to kill:** *No published work tracks an input-activation-covariance-defined weight subspace
across intermediate pretraining checkpoints and relates its size to later fine-tuning fragility or
forgetting.*

**SCOOP =** any paper measuring a weight- or activation-geometry quantity across pretraining
checkpoints AND relating it to subsequent fine-tuning damage. Two are already close — classify
them first: arXiv:2604.13627 (*(How) Learning Rates Regulate Catastrophic Overtraining* — LR decay
→ sharper pretrained geometry → more SFT forgetting, measured on intermediate checkpoints) and
arXiv:2503.19206's own theory (progressive sensitivity via incremental learning of smaller singular
values; no optimizer, no activations). Also: arXiv:2605.02105 (flatness) · arXiv:2509.23024
(representation spectra across pretraining→post-training; no forgetting link) · arXiv:2602.20433
(unembedding effective rank does not predict forgetting).

**Hazard the agent must address:** sharpness (top Hessian eigenvalue) and the high-activation-energy
band may be the same object — for a linear layer the curvature has the input covariance as a factor.
Any paper tracking sharpness across checkpoints is therefore a NEAR-MISS, not WRONG-OBJECT. Record
whether each paper's quantity is directional (a subspace) or scalar (λ_max / trace).

Synonyms: *catastrophic overtraining, progressive sensitivity, loss of plasticity with pretraining
length, fragility to perturbation, over-pretraining, token budget vs fine-tunability, sharpness of
pretrained checkpoints, intermediate checkpoints OLMo/Pythia*.

Queries:
1. `catastrophic overtraining mechanism weight subspace OR activation covariance intermediate checkpoints`
2. `fine-tuning fragility increases with pretraining tokens geometric predictor checkpoint`
3. `loss of plasticity during LLM pretraining measured across checkpoints weight geometry`
4. `sharpness of pretrained checkpoint predicts forgetting during fine-tuning OLMo Pythia`
5. `high-variance activation directions grow OR concentrate during pretraining checkpoints`
6. `progressive sensitivity parameter perturbation pretraining length explanation optimizer`
7. `"cited by"` on arXiv:2503.19206 and arXiv:2604.13627 — read every 2026 citer.

---

## 3. Sources to search, in order

1. arXiv full-text search (listing search + `arxiv.org/a/` + Google `site:arxiv.org`), 2024-01 → 2026-08
   priority; classics earlier are fine.
2. **Semantic Scholar** — use "cited by" on every anchor ID above. Citers are where scoops live.
3. **OpenReview** (ICLR 2025/2026, NeurIPS 2025, ICML 2025/2026 submissions incl. rejected/withdrawn).
   Many in-lane papers exist only here (we already lost "Neural Phylogeny" to this).
4. Google Scholar for the same queries (catches workshop papers, theses).
5. Lab blogs and posts: Anthropic, OpenAI, Google DeepMind, Meta FAIR, AI2 (OLMo/Tülu reports),
   Physical Intelligence, Moonshot (Muon), Alignment Forum / LessWrong, transformer-circuits.pub.
6. GitHub: repos whose README describes the method (search the lane's key phrases).

---

## 4. Tagging — use exactly these

| Tag | Meaning |
|---|---|
| **SCOOP** | Same question, same object, a validated result. We must cite it as prior and differentiate or drop the direction |
| **NEAR-MISS** | Same question, but missing one load-bearing element (no held-out, no null, different object, no intervention). Say which element |
| **SIBLING** | Adjacent question a reviewer would expect us to cite |
| **WRONG-OBJECT** | Keyword match only. Record it so the next agent does not re-find it |
| **UNVERIFIED** | Could not fetch full text; abstract-level only. Never upgrade a row's tag on an abstract |

Misreading hazards we have already hit: "overlap" can mean *vocabulary* overlap (DAPT paper);
"cosine" can mean the *learning-rate schedule* (alignment-tax paper); "sink" usually means the
*attention* sink (BOS token), not a weight-space object; "null space" in editing papers is the
null space of *preserved-knowledge keys*, not of the optimizer. Read past the keyword.

---

## 5. Rules (non-negotiable — each one is a mistake we have already made)

1. **Every arXiv ID must resolve with a matching title.** Batch-check against the arXiv API. If a paper
   exists only on OpenReview, say so and give the OpenReview URL; assert no arXiv ID.
2. **Never invent a name.** A prior agent wrote "WeightDiffQA" seven times for a benchmark that does
   not exist. If you cannot find the paper's own name for a thing, quote the paper's words.
3. **Load-bearing claims come from the full text, quoted verbatim, with section/figure/table number.**
   A prior dossier said "written from the abstract" and attributed body-level details and one invented
   correlation sequence ("0.60/0.70/0.75/0.79") to a paper that contains neither. Any number you report
   must be a verbatim quote with location. If you only read the abstract, tag UNVERIFIED.
4. **Check the sign and the object before calling something a contradiction or a confirmation.**
   A paper that reports updates concentrating ALONG high-energy directions against an isotropic null
   may report the same direction as us once energy-normalized. Say which null each side used.
5. **Report failures.** "arXiv search returned 0 entries" is a result — log the query and where you
   looked. "Nothing found" without queries listed will be discarded.
6. **Loop until dry.** For each lane, keep generating new phrasings until two consecutive rounds of
   ≥5 queries each return no new in-lane paper. Report the round count.
7. **Do not read or cite our internal documents** (`studies/lineage/*`, `research-evaluation*/`).
   This brief is your only context. You are searching the outside world.
8. **No local compute.** Text fetches only.

---

## 6. Output format

One markdown file, `studies/lineage/S_TIER_SCOOP_SEARCH_RESULT.md`, with:

**Per lane:**

```
### LANE k — <name>
Claim to kill: <verbatim from brief>
VERDICT: KILLED | NARROWED | SURVIVES
If NARROWED: the sharpened claim, with each added qualifier naming the paper it excludes.
Closest paper: <ID + title> and the single sentence that makes it closest (verbatim, located).
Rounds run: N · Queries run: M · New in-lane papers per round: [..]
```

**Per paper (all tags except WRONG-OBJECT get a full row; WRONG-OBJECT gets one line):**

```
#### <n>. <Title> — arXiv:<id> | OpenReview:<url> · <venue or "preprint"> · TAG
Problem the paper solves (1–2 lines, from the paper, not from us).
What it measures: object (weights / activations / function / gradients), statistic, null used,
held-out or not, intervention or not.
Why it matters to the lane (1–2 lines): which element of the claim it hits or misses.
Verbatim quote(s) with location.
Verification: FULL-TEXT | ABSTRACT-ONLY.
```

**At the end:** `## Reported failures` (every ID that would not resolve, every fetch that failed,
every paper known to exist that you could not locate) and `## Queries that returned nothing`
(the full list — this is what makes a negative result checkable).

---

## 7. What we will do with your result

- Any lane with a **SCOOP** is dropped or re-scoped before compute is spent.
- Any **NARROWED** claim becomes the claim we pre-register — with your qualifiers.
- Every **SIBLING** goes into the related-work file.
- Your "queries that returned nothing" list is kept, so the next sweep starts where you stopped.
