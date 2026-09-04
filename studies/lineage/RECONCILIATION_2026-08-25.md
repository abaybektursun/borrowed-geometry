# RECONCILIATION — three agent works merged into one understanding (2026-08-25)

**Status: DONE (P0–P5; see §8 for the critic report).** Intake (§1) is the
no-omission guarantee; §2 is artifact-verified; §3 is adjudicated; §4 records every landing as applied;
§7 proves the count (116/116). Owner decisions taken at their recorded defaults (§5). Nothing committed.

---

## 0. Scope, sources, rules

| tag | source | role |
|---|---|---|
| **A** | `studies/lineage/UNDERSTANDING.md` (agent 1, 2026-08-22, 297 lines) | the **receiving** document — everything merges into it |
| **B** | agent 2 — "three objects, three verdicts" (pasted; no file) | artifact-verified re-reading of the sink program |
| **C** | agent 3, block 1 — program-level literature sweep (pasted) | external anchors for the program |
| **D** | agent 3, block 2 — paper-level literature review (pasted) | external anchors + reviewer attacks on Paper 1 |

Adjacent documents consulted **for adjudication only** (not merged, already in the corpus):
`S_TIER_SCOOP_SEARCH_RESULT.md` (08-22) · `2026-08-19_ballast_adversarial_findings.md` ·
`2026-08-19_open_items_collection.md` · `2026-08-19_optimizer_ideation_board.md` ·
GUTENBERG spec / result / `gutenberg_arms.tsv` (gutenberg worktree) · live paper
`../ntm-frozen-gemma-gutenberg/papers/highenergy-lowgain/DRAFT.md` (08-20) · superseded paper
`papers/highenergy-lowgain/DRAFT.md` (main, 08-19) · `CURIOSITY.md` · `memory/project_programs.md`.

**Rules for the merge.** (1) Every number lands only after a re-read at its artifact (`CLAUDE.md`
epistemics #2) — B's numbers included, and especially the four that disagree with A (§0.1 item 9).
(2) C/D's provenance tags travel: ✅ = abstract read by agent 3; ○ = search snippet, **never cited
until verified**. (3) No new number is minted here. (4) Lossless: every atomic point in B, C, D gets
an ID (§1) and a landing row (§4); §7 proves the count. (5) A's statements are edited only where
B/C/D or an artifact contradicts or scopes them; nothing in A is dropped, only moved (graveyard) or
scoped. (6) The house-term decision (§5 OD1) is the owner's, not the assistant's.

### 0.1 State of the world that shapes the plan (verified this session, read-only)

1. **Three paper drafts exist; the live one is not on main.** Live =
   `../ntm-frozen-gemma-gutenberg/papers/highenergy-lowgain/DRAFT.md` (2026-08-20 15:52; §1–9 +
   App A–H; App G "no gates outstanding"; `make arxiv` green). Superseded =
   `papers/highenergy-lowgain/DRAFT.md` on main (08-19 18:36, declared superseded by BALLAST) — it
   **carries D's reviewer integrations** (carry-vs-use with Basu in its §6; Duan/Rath genre
   positioning in §8; RoPE-pending in §9; Vemula/Sun cluster in §10). v0 =
   `research/2026-08-19_paper1_highenergy_lowgain_v0.md`. BALLAST's port packet item 4 was only
   **partly** applied to the live draft — present: basu, chen, thomas, feng, gan, grant, xie, zhou,
   ruan, muonft, sun, TESSERA, App F taxonomy (24 instances), App C "not top-energy but not disjoint
   (48×)" and "not BOS but 15/32 (30×)"; **absent (0 hits): duan, rath, vemula, Voita/Michel,
   "ballast", "mediator", "decodab" — the position-decodability claim was dropped entirely.**
2. **D's section numbers refer to a pre-08-19 draft.** Inferred map (confirm in P1):
   D§1 → live §1 · D§5 (addressing) → main §6 → live §5 (claim withdrawn) · D§7 (differentiation) →
   main §8 → live §7 · D§8 (what it is not) → main §9 → live App C · D§9 (Sun sentence) → main §10 →
   live §8 · D "Gate 6" (MA prior-art read-in-full) → main App F gate 8 → live App G (cleared).
3. **Two arms D spawned never ran.** GUTENBERG spec chartered GB-R (RoPE-image exclusion, spec
   l.133) and GB-1(iii) (behavioral position readout: copying/induction/positional retrieval, spec
   l.111–131, predicted CARRIER-ONLY at 0.55). Neither is in the 17-row `gutenberg_arms.tsv`; 0
   hits for `GB-R|(iii)|behavioral|RoPE` in result + journal → **presumed unrun**; the claim they
   served was withdrawn from the live draft instead.
4. **Registry gap persists on main.** `RESEARCH_INDEX.md`: 0 rows for AMUNDSEN, MENDEL, MERCATOR,
   SHACKLETON, COPERNICUS, GUTENBERG, VESALIUS, SINKFORM, BALLAST (README ledger: MERCATOR 2,
   COPERNICUS 1 mentions). The gutenberg branch carries its own index row (3c345b08), unmerged.
5. **Worktrees/branches.** main 53172db1 · `../ntm-frozen-gemma-gutenberg` dcb44997
   (science/gutenberg) · `../ntm-frozen-gemma-vesalius` b7c035ac. MENDEL merged (#124/#125).
   `gutenberg_*.json` artifacts exist **only** in the gutenberg worktree; amundsen/mercator/mendel/
   tenant/erlangen artifacts exist on main.
6. **B's two cheap tests:** the −½ exponent already exists as open item **C6** = optimizer-board M3
   falsifier 3 (unrun). "Rebuild the object under SGD" exists **nowhere** (grep 0) → genuinely new.
7. **C's recommendations already chartered:** E2 (Muon-pretrained base), E3 (Intruder deflation),
   E4 (Fora energy-matched), E5 (Pando census), E6 (RMSNorm reader-gain — **executed as GB-5,
   FAILED per-coordinate**), E7 (Thickets scale scope), E8 (k* reproducible rank = Thomas). D1
   (knowledge–action synthesis paper) exists. Scoop result (08-22) already ruled "rename before
   submission" on the Chen collision; A §2 lists Chen as a different object; memory still records
   "gradient sink" as the user-blessed house term → **§5 OD1**.
8. **Corpus grep for C/D's papers.** Known (≥1 hit beyond the bib): Chen 2603.17771, Sun (Spike/
   Sparse/Sink), Thomas 2607.05872, Feng, Pando, Basu 2603.18353, Fora 2606.31092, Intruder
   2607.23711, Grant, Ruan Muon, Can-Muon, Thickets, Delta-Crosscoder, Transport Keys, Vemula
   2606.20743, 2603.05498, 2605.08504 (lit digest), Voita / Deconstructing Positional /
   Ablation-Reversible / SCALPEL (GUTENBERG spec + scratchpad only), Duan / Rath (bib only), UniComp
   (scratchpad). **Never seen (0 hits):** Overcoming Sparsity Artifacts, Dedicated Feature
   Crosscoders, Narrow Finetuning traces, CRaFT, Sparsely-connected CLTs, CLTs-unfaithful, Spectral
   Unforgetting, Probing Manifolds in Superposition, Manifold Steering, Geometric Wall, Shape
   Happens, Attention Sink survey, Structural Origin, A Single Layer, MoTHeR, LLM DNA, 2601.04398,
   Positional vs Symbolic, Position Encoding survey, Subspace-Aware SAEs, Cross-Layer Interaction,
   readout-mediator angle.
9. **Numeric disagreements between sources (all go to §2):** 14B inversion — B 5.172 [4.382,
   6.068] "spectrum-matched, fresh draws" vs A 4.96 [4.11, 5.94] / 5.03; GB-5 correlation — B
   −0.396 (gain vs carried energy) vs A −0.46 (RMSNorm account) vs BALLAST −0.459 / −0.046;
   C's "~9× in / ~0.31× out" vs A's 16.25× / 0.201×; O1 reader gain B 0.716× vs A 0.72× (rounding).
10. `CO-F1` 0.4764 [0.4371, 0.5161] is real: `2026-08-17_copernicus_journal.md:273`.
    HUMBOLDT H3 is `core32 e_U by position` (L9 gemma pos0 0.506 = 7.6×; L17 5.8×; π0 L9 pos0
    0.704 = 9.0×; L0 inverts pos0≈0 / pos1 0.54) — `2026-08-14_surprise_mining_report.md:68-75`;
    site must be checked against the VESALIUS `o_proj_in` GQA defect (P1).

---

## 1. INTAKE — every atomic point, with an ID

### 1.A  Agent 1 (`UNDERSTANDING.md`) — receiving structure, and the statements B/C/D touch

A's structure is kept as-is: §1 picture · §2 object · §3 chronology (34 rows) · §4 mechanism links
1–7 · §5 graveyard (42 rows) · §6 deciders 1–7 · §7 rules · §8 log. Only the statements below are
touched; each names who touches it.

| id | A statement (location) | touched by |
|---|---|---|
| A-1.a | §1: "gradient flows into it at ~16× … motion ~0.2×" — headline, un-scoped (Haar-priced; q_proj-only; leverage-matched control inverts it — A itself records this only in the TENANT row) | B2.4, C1.2 |
| A-1.b | §1: "not … the top-energy coordinates" (disjointness reading) | B2.5 |
| A-1.c | §1: "The avoidance is Adam's: the sink coordinates are the noisiest (σ²/μ²)" — address law stated as gradient-noise | B2.1, B2.2 |
| A-1.d | §1: "inherited from pretraining" | B2.1, D3.3 |
| A-1.e | §1: "re-forms within a few thousand steps" | B5.1, D3.3 |
| A-1.f | §1: "reader gain 0.13–0.72×, site-dependent" | B2.6 |
| A-1.g | §1: "what it carries … undecided" | B3.2, D2 |
| A-1.h | §1: "no practical lever … transient training-loss advantage, intrinsic ppl cost, no benchmark capability" | B4.3, BALLAST 22, live §9 |
| A-1.i | §1: cross-cutting null-mismatch lesson | B3.3, B4.1 |
| A-2.a | §2 construction, n ≥ d/rank well-posedness, k a knob (λ32/λ31 ≈ 1.007) | B2.2, B6.2, C3 |
| A-2.b | §2 O1/O2/O3/ERLANGEN table (numbers) | B2.6, B3.1 |
| A-2.c | §2 "Not the sink": topenergy32 positive control; attention sink = symptom; first-token spike AMBIGUOUS; Chen–Lin–Yao "different object sharing the name" | B2.5, C1, C2, D3 |
| A-3.1 | §3 06-03→13 W15: "install carrier out-of-span (f_perp 0.81) … cheap-backbone reuse dead (GATE3)" | B7 |
| A-3.2 | §3 06-15→07-01 REPRICE/LATLOC/LATABLATE/FLENS/RELAW: "replacement restores, projection does not" | C6.2, C6.3, C13.1 |
| A-3.3 | §3 06-19 conserved-core: position/addressing dissociation 0.93→0.10 vs 0.80, H_generic, diagnostic-only | D2 |
| A-3.4 | §3 06-24 sink-order: attention sink is a symptom | C1.2, D2 |
| A-3.5 | §3 07-01 CTRLIFACE/INHERIT: S_action ⊥ sink | C9.2 |
| A-3.6 | §3 07-28 PLENUM: survival unpredictable from the frozen feature set | C4.2 |
| A-3.7 | §3 08-06 TENANT: SGD 16.3/22.3; A-TENANT-1 leak 0.87–0.90; leverage-matched 0.40 vs core 0.26 | B1.1, B2.4, B5.2 |
| A-3.8 | §3 08-09 HUMBOLDT: coordinate-concentrated, leverage-max 0.89 | C1.3 |
| A-3.9 | §3 08-12 DARWIN: outlier set mobile, sink fixed; pos-0 energy 6–9× | C2, C1.3 |
| A-3.10 | §3 08-14 MERCATOR: M-A3, M-Q, M-A2, M-8 ("activation magnitude predicts the address better than gradient statistics") | B1.2, B1.3, B2.2 |
| A-3.11 | §3 08-17 COPERNICUS: CO-A2 MECHANISM-CLEAN; CO-F1 "γ² is not the address" | B1.4, B2.2 |
| A-3.12 | §3 08-18 SINKFORM: T* = σ²/μ², "Adam sink = low-consistency coordinate set"; MN-4 membership 0.046 vs energy 0.394 | B2.1 (address law) |
| A-3.13 | §3 08-18 AMUNDSEN: 4.96×/5.03×; reader gain 0.13×; AM-7 TRANSIENT-ONLY; AM-5b re-forms ~3600 | B3.1, B4.3, B5.1 |
| A-3.14 | §3 08-19 MENDEL: MN-7 SPAN-CLEAN 0.22 vs 0.64, shuffle 0.87; MN-6; MN-12/13; MN-3/4/5 fail | B1.5, B7, C8.2, C3.3, C5.2 |
| A-3.15 | §3 08-19 GUTENBERG: GB-A DISTINCT; GB-1 2.90×; GB-2b 0.72×; GB-2c DIRECTIONAL; GB-4 CURVE; GB-5; still short of the bar | B2.6, B3.1, B3.2, B4.2 |
| A-3.16 | §3 08-19 BALLAST: write-avoidance unfailable; Haar passes monotonicity; 16.25× q_proj-only | B2.3, B2.4 |
| A-3.17 | §3 08-20 VESALIUS: `o_proj_in` position-0 defect; spike-in-core AMBIGUOUS | C1.3 (site check) |
| A-4.1–7 | §4 mechanism links 1–7 | B (all of §1.B), C1.4 |
| A-5.x | §5 graveyard: has "write-avoidance ratio unfailable", "Adam ~36% out-of-span as a constant", "0.13× is O1's"; **lacks** "16× gradient capture as a sink-specific property" and "'not top-energy' as disjointness" | B2.3, B2.4, B2.5, B7 |
| A-6.1–7 | §6 deciders (payload; MN-19 seal; second family; Muon base; spike-in-core; lever; identity of mechanism) | B6.1, B6.2, C10.2, D4, D2.2, C3.2 |
| A-7 | §7 rules (has split-half "floor is not a ceiling"; lacks carry≠use; lacks reproducible-rank/chordal) | C3.2, D2.1 |
| A-8 | §8 known gaps (MERCATOR no doc/0 rows; GUTENBERG/VESALIUS unmerged; SINKFORM audit unrun) | §0.1 items 4–5 |

### 1.B  Agent 2 — 24 atomic points

| id | point |
|---|---|
| B0 | The question contains three objects with three verdicts (wall / subspace / what survived); separating them is most of the work. |
| B1.1 | Wall = Adam, intervention 1: AdamW → convergence-gated SGD+momentum, same snapshot/data: displacement ratio 0.19/0.20 → 16.28/22.32 (rises to the gradient ratio). Source `2026-08-06_tenant_result.md` R3. |
| B1.2 | Intervention 2: per-coordinate √v̂ → one scalar per matrix: core delivery 0.223 → 6.184 (×27.7); Haar twins 0.94–1.05×; complement 0.83×. Source `2026-08-15_mercator_journal_cont.md` M-A3. |
| B1.3 | Intervention 3: function-preserving Hadamard rotation: gradient share invariant by construction (0.0768 → 0.0794, verified); motion share 0.0137 → 0.1805; the 47× delivery spread collapses to ~1. Source M-Q. |
| B1.4 | CO-A2 MECHANISM-CLEAN kills "the rotated model is just degraded" on the lr axis. |
| B1.5 | MN-7 = cleanest instrument: one snapshot, same data, 200 steps; SGD ΔW 0.2194 out-of-span vs Adam 0.6381 (r=512), 72/72 cells; coordinate-shuffle control 0.8679 vs analytic chance 0.8660 (0.2%) → alignment, not arithmetic. |
| B1.6 | Reading: the wall is a property of the update rule in the model's native coordinate frame, not of the network's function — a genuine deflation of "the network protects something precious"; but "quirk" is wrong: demonstrated three ways by intervention, it is a mechanism governing essentially every fine-tune. |
| B2.1 | Adam does not choose the subspace; it inherits it. M3: v̂_ij ≈ E[δ_i²]·E[x_j²]; input-side factor 1/√E[x_j²]; predicted exponent −½. Activation statistics are the pretrained model's → "inherited from gemma-2b" without any conservation law. |
| B2.2 | CO-F1 activation-magnitude scorer recovers the address at mean Jaccard 0.4764 while GB-A2's disjoint halves reproduce each other at 0.307 — cross-instrument, not clean, but direction unmistakable: one forward pass gets most of the object; the 24-fine-tune consensus-Gram construction was never load-bearing. |
| B2.3 | Audit (a): write-avoidance is mathematically unfailable (bottom-k energy share ≤ k/m for any PSD matrix; 0.125 = √(32/2048)); caught as queue item 75, closed "no avoidance-ratio row ships" — then one shipped. |
| B2.4 | Audit (b): gradient inflow inverts against a structured control — core 0.263/0.268 of adapter-B gradient share vs leverage-matched control 0.401/0.406 (TENANT R2); the 16.25× is q_proj-only; k_proj 0.906 ≈ random. |
| B2.5 | Audit (c): the spike/BOS exclusions were wrong — overlap with top-32 energy coordinates 48× chance; 15 of 32 band coordinates in the top-32 position-0 energy coordinates (~30× chance). |
| B2.6 | Audit (d): the famous 0.13× reader gain is the neighbouring object's (O2); on O1 it is 0.716× at q_proj (GB-2b); the paper quoted the census core's number for weeks. |
| B3.1 | What survived, and it has nothing to do with Adam: the energy-matched inversion — 2.902× [2.738, 3.084] cheaper, 98/98 paired windows, O1; 5.172× [4.382, 6.068] spectrum-matched on 14B, fresh draws; the same run reads 23.1× *more* load-bearing against a dimension-matched Haar null — the null decides the sign. |
| B3.2 | GB-5's free finding, the sharpest form: median ρ(reader gain, carried energy) = −0.396 per coordinate — no subspace, no null, no ablation; coordinates that carry more energy are read less. |
| B3.3 | Double misprice: (i) the field ranks importance by energy/variance — on this object the sign is wrong by 3–5×; (ii) our "protected core" was the same error one level up: Adam's blind spot lands where activation energy is high, so the object that looks most protected is the one downstream weights read least. Write-side (∂L/∂u ∝ x·u → big v̂ → frozen) and read-side (‖Wu‖ low → cheap to delete) are one fact seen twice. |
| B4.1 | Verdict: not a quirk, not a treasure; the object dissolved and the instrument survived. |
| B4.2 | GUTENBERG's own closeout: novel narrowly (energy-matched deletion control; read-side per-energy statistic); predictive no (MECHANISM-DIRECTIONAL at 75% of the log gap; held-out two-factor law returned CURVE through a degenerate-arm guard → untested, not refuted); practical no. |
| B4.3 | De-sinking buys nothing measurable: AM-7 TRANSIENT-ONLY; the one benchmark with headroom is slightly worse; intrinsic ~1.10× wikitext ppl after both sides retuned across 33× in lr; and it buys training-task loss. |
| B5.1 | Under-exploited 1: a function-preserving rotation changes what fine-tuning writes and forgets with step-0 benchmarks bit-identical; the sink re-forms by ~step 3600 (AM-5b windowed tracker 0.951) → an attractor of Adam-plus-activation-statistics, not a scar. QuaRot/SpinQuant rotated checkpoints ship; nobody has asked what rotation does to trainability. |
| B5.2 | Under-exploited 2: M5 — gradient projection is faithful under Adam only if the protected subspace is axis-aligned; otherwise the preconditioner drags the update back in. Formal version of A-TENANT-1 (adapter leak 0.87–0.90 off-span); indicts the projection-based continual-learning family; prescribes the fix; align-to-protect gets protection twice (an axis-aligned high-energy subspace is also what Adam sinks). |
| B6.1 | Cheap test 1: regress log(per-coordinate delivery) on log E[x_j²] on banked activations — offline, $0. Slope ≈ −0.5 → the sink is computable from one forward pass and the consensus-Gram construction retires; otherwise something exceeds the diagonal-preconditioner account. |
| B6.2 | Cheap test 2: rebuild the object under SGD — run the same consensus construction on an SGD-trained fine-tune family. Different bottom-k / no coherent address → "the core" was manufactured by Adam (the literal form of the question); never run; MN-7 points that way at the single-run level. |
| B7 | Flag: MN-7 says Adam's ΔW is 66.8% out-of-span where the carried-forward figure was ~36% (different corpus/rank/steps, not a contradiction) — but W15's f_perp = 0.81 ("install carrier largely out-of-span"), load-bearing for "cheap weight-space reuse is irreducible", was measured on Adam fine-tunes. If out-of-span-ness is optimizer-made, that conclusion is scoped to Adam. |

### 1.C  Agent 3, block 1 — program-level literature (✅ abstract read · ○ snippet only)

| id | point |
|---|---|
| C0 | Provenance note: everything abstract-level; ○ items need verification before any doc cites them. |
| C1.1 | ✅ Chen–Lin–Yao 2603.17771 (Mar 2026, rev. May): "gradient sink" = gradient concentration induced by attention sinks under causal masking in pre-norm transformers; massive activations are learned regulators — RMSNorm's Jacobian attenuates gradients inversely to input norm, so an MA is an adaptive gradient brake; V-scale intervention (rescale backprop along the value path): sinks survive, MAs suppressed. |
| C1.2 | Our story (~9× gradient in, ~0.31× motion out, Adam second-moment suppression; TENANT converged-SGD replay moves the core 16–22×) never explains *why* gradient concentrates there — only measures it. Composed chain: attention sink → gradient concentration at sink coordinates → RMSNorm/MA attenuation → Adam v̂ suppression of whatever survives. Neither side has the whole chain. |
| C1.3 | HUMBOLDT H3 (core32 energy at position 0: 6–9×, growing with depth, inverted at L0, maximal in π0 at 0.704) is the activation-side bridge — direct evidence the sink subspace is the attention-sink machinery, measured in a lineage. |
| C1.4 | Consequence (a): RMSNorm attenuation is a live alternative forward-path mechanism; the SGD replay arguably already discriminates (SGD moves the core, so suppression cannot be purely at the gradient source) — currently implicit; make it a registered leg. |
| C1.5 | Consequence (b): naming collision — publish "gradient sink" and we are second; decide now: adopt their term for their object and rename ours, or claim the composition. |
| C2 | ✅ Sun–Canziani–LeCun–Zhu, *The Spike, the Sparse and the Sink* (Mar 2026): MAs and attention sinks are distinct phenomena; co-occurrence is a pre-norm artifact; MAs act as implicit parameters. = our S1/S2 from the other side (sink fixed / outlier set mobile; specific in k/v at 10–45×, a low-σ byproduct in q). They give a decoupling intervention (remove pre-norm) we lack. |
| C3.1 | ✅ Thomas, *No Subspace to Track* (Jul 2026, 2607.05872): Pythia-160M r=128 — chordal distance between simultaneous different-minibatch subspace estimates 0.73 vs 0.74 for estimates T steps apart; apparent drift is measurement noise; only ~39/128 directions reproducible; averaging cannot fix it (spectral tail shrinks as N^(−1/4)); tested 70M–6.9B, four families. |
| C3.2 | Entry toll it implies, cheap/CPU: split minibatches, estimate the sink basis twice simultaneously, report the chordal distance beside every core claim; plugs into the SHACKLETON-closeout standing rule. |
| C3.3 | Convergence to chase: their "small reproducible core" (~39/128) rhymes with our width-8 kernel (MN-12); if the reproducible fraction of a bottom-k basis is a general law, our k=32 "analysis knob" (H4 λ32/λ31 1.00–1.01, no cliff) and their non-identifiability are one fact from two ends. |
| C4.1 | ✅ Feng–Ghosal–Springer–Zhong–Raghunathan, *Early Data Exposure* (May 2026, rev. Aug): pretrain → post-train → downstream fine-tune; 135M and 1B, 135 experiments; immediate post-training performance does not predict retention; acquisition mode (mixing post-training data into pretraining) predicts the retained-upstream/downstream frontier. |
| C4.2 | PLENUM's sealed negative (survival predicted by nothing in the frozen set: recipe, ‖ΔW‖, similarity) used only fine-tune-side variables; the predictor lives on the acquisition side, unobservable for us (we do not control Gemma's pretraining) → converts "nothing predicts survival" into a scoped result with a named missing axis; strongest external anchor for MN-5's ladder; independently reproduces manifest performance ≠ disposition. |
| C5.1 | ✅ Pando (Zhong–Muhamed–Diab–Smith–Raghunathan, Apr 2026, 2604.11061): 720 fine-tuned models with hidden decision-tree rules; agents predict held-out decisions from 10 labeled pairs ± interpretability output; gradient attribution +3–5pp; relevance patching largest; logit lens / SAEs / circuit tracing no reliable benefit; black-box elicitation matches or beats every white-box method when explanations are faithful; all released. |
| C5.2 | Use: the 720 models are a free external substrate for MN-3's frozen-probe transfer matrix and MN-5's ladder, with a published sample-only baseline = an achievable hard-to-beat null and an external bar for the "novel" leg. |
| C6.1 | ✅ Basu et al., *Interpretability without actionability* (Mar 2026, 2603.18353): probes 98.2% AUROC on clinical hazards vs output sensitivity 45.1% (53-point knowledge–action gap); concept-bottleneck steering fixed 20% of misses, broke 53% of correct detections (≈ random); SAE steering zero effect despite 3,695 significant features; TSV steering 24% corrected / 6% disrupted. |
| C6.2 | Morale: our corpus reproduced the knowledge–action gap ~10× with better controls — REPRICE, LATLOC, LATABLATE, FLENS, RMASK, RELAW's insulation null, TRAINSCAFFOLD, CTRLIFACE; the repeated practical-null is the phenomenon, and we hold the most control-disciplined evidence for it. |
| C6.3 | Basu's one partly-working method (TSV 24/6) is a replacement-style steer — matches our law: only replacement repairs; subtraction never does. |
| C7.1 | ✅ Fora (Zhou & Xie, Jun 2026, 2606.31092): protect activation-covariance principal directions, not weight singular directions; label-free calibration → per-layer projectors + a narrow spectral channel for plasticity; Qwen3-1.7B, three preservation scenarios; beats weight-space projection. |
| C7.2 | Fora is the pivot RELAW's insulation-null implies (weight top-σ protection fails); AMUNDSEN gives the adversarial lever — if the sink is high energy × low reader gain, protecting high-activation-energy directions may protect the least load-bearing energy; an energy-matched replication is cheap and informative either way. |
| C8.1 | ✅ *The Intruder Threshold* (Xie, Jul 2026, 2607.23711): parameter-free per-layer threshold (rectangular spiked-deformation transform) predicting when LoRA creates intruder dimensions; 18 adapters, 9,840 layer scans; within 2× for 82% of layers, AUC 0.89; full fine-tuning stays below threshold everywhere (proposed reason it does not catastrophically forget). |
| C8.2 | The rarest thing in our space — a predictive, parameter-free spectral law of the type RELAW searched for and failed to find (R_prin = monotone image of ‖ΔW‖, corr −0.987); it is MN-6's LoRA column half-done externally; replicate under matched-null discipline before MN-6 launches — survives → MN-6 becomes confirmation with an external anchor; fails → a finding. |
| C9.1 | ✅ Grant–Zhao–Wang, *Not All Features Are Created Equal* (Mar 2026): six models 80M–7B, 394k+ rollout episodes, four benchmarks; activation injection + SAEs + probes; vision dominates action generation; language ignored when vision disambiguates (X-VLA libero_goal 94% → 10% under wrong prompts) and critical when it does not; expert pathways encode motor programs, VLM pathways goal semantics (π-family, SmolVLA, GR00T); "Action Atlas" released. |
| C9.2 | = CTRLIFACE's S_action ⊥ S_text separability at population scale from outside — corroboration and a positioning problem (ours causal: ablation ladders, matched nulls, sealed LIBERO rollout; theirs broad). |
| C9.3 | ○ Embodied Interpretability · ○ SAEs reveal steerable features in VLAs · ○ Event-Grounded SAEs for VLA Policies · ○ Generalizable VLA Finetuning via Representation Anchoring (someone actively trying to prevent the erasure PCR/RFP measured). |
| C10.1 | ✅ Ruan–Zhang–Wang–Zhang, *Muon Learns More Robust and Transferable Features than Adam* (Jun 2026): more isotropic weight matrices, broader spectral energy, higher effective rank, larger layer-wise logit margins, better transfer — vs Adam and SGD, transformers and CNNs. ○ *Can Muon Fine-tune Adam-Pretrained Models?* — the cross-optimizer hop. |
| C10.2 | The benched Muon-pretrained-base off-family fine-tune (CURIOSITY 4.5, queue item 8) stops being a hunch: if the sink is Adam's second-moment artifact inherited from pretraining, a Muon-pretrained base should carry a weaker/absent sink, and isotropy/effective-rank is the ready-made readout → a decisive, registerable universality test with a named killer; the second paper is MN-7's SGD-span-signature arm with a better-motivated optimizer. |
| C11.1 | ✅ Gan & Isola, *Neural Thickets* (Mar 2026): sample N random parameter perturbations, keep top-K, majority-vote — competitive with PPO/GRPO/ES on large models, no gradients; expert density negligible in small models, substantial in large ones. |
| C11.2 | = CURIOSITY 4.9 (retargetability spectrum; "disposition, not state") built externally; scale warning touching the whole null corpus — if thickets exist only above some scale, the 2B negatives (TRAINSCAFFOLD non-identifiability at 2B; FAIRSCRATCH reachability) may measure the thin regime → scoping question before the next round of 2B nulls. |
| C12.1 | ○ *Overcoming Sparsity Artifacts in Crosscoders* — L1 loss misattributes concepts as unique to the fine-tuned model; BatchTopK fixes it; almost certainly the published account of W4's degenerate signature (78–90% latents live, zero past the emergent threshold) → cite in the re-scope. |
| C12.2 | ○ *Delta-Crosscoder* — robust diffing in narrow fine-tuning regimes, precisely where our instrument went blind. |
| C12.3 | ○ *Cross-Architecture Model Diffing with Crosscoders* (Dedicated Feature Crosscoders) — diffing across families/tokenizers; the enabling instrument for the comparative core census (CURIOSITY 4.12). |
| C12.4 | ○ *Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences* · ○ *Sparse Crosscoders for diffing MoEs and Dense* · ○ CRaFT (cross-layer transcoders) · ○ Sparsely-connected CLTs · ○ *CLTs are incentivized to learn unfaithful features* — the last is the entry toll for CURIOSITY 4.11, partly paid externally. |
| C13.1 | *Forgetting is Not Erasure: Recovering Latent Knowledge via Transport Keys* (✅ single author; split-CIFAR-100 / ResNet / small ViT): apparent forgetting = interface drift between stages, recoverable by realignment operators — our REPRICE at toy scale; we are far ahead; value = framing collision + the term "interface drift". |
| C13.2 | ○ *Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining* · ○ *Mechanistic Analysis of Catastrophic Forgetting During Continual Fine-tuning*. |
| C13.3 | ○ Shape lane: *Probing for Representation Manifolds in Superposition* · *Manifold Steering Reveals the Shared Geometry of Representation and Behavior* · *The Geometric Wall* · *Shape Happens* — the field arrives at "shapes over spans" mostly without moment-matched nulls; CURIOSITY 4.10's methods-export has an audience. |
| C13.4 | ○ Sink prior-art sweep before MENDEL ships: *Attention Sink survey* · *Structural Origin of Attention Sink: variance discrepancy, super neurons, dimension disparity* (→ MN-9 "what is L9", MN-12 coordinate 1967) · *A Single Layer to Explain Them All* · *Anatomy of MAs and Attention Sinks* (ICML 2026). |
| C13.5 | ○ Lineage-from-weights, the external form of MENDEL's inheritance question: *MoTHeR* · *LLM DNA: Tracing Model Evolution via Functional Representations*. |

### 1.D  Agent 3, block 2 — paper-level review (section numbers per §0.1 item 2)

| id | point |
|---|---|
| D0 | Same provenance legend (✅ / ○). |
| D1.1 | ✅ Duan, *Perplexity Can Miss SAE Feature Damage Under Quantization* (Jun 2026): Gemma-2-2B INT7 improves perplexity while degrading 18.7% of active SAE features; sliding-window INT6 improves perplexity with 51.3% of features surviving; "behavioral parity need not imply feature fidelity"; Pythia-70M + Gemma-2-2B; targeting TMLR. |
| D1.2 | ✅ Rath & Maliakkal (Meta, May 2026), *Weight Pruning Amplifies Bias*: Wanda 50% on Mistral-7B — perplexity +3.5%, stereotype reliance +83.7% (24× disparity); 12,148 BBQ items, 3 models, 4 sparsity levels, 5 seeds; perplexity gives "false assurance of behavioral equivalence". |
| D1.3 | ○ UniComp: 40 datasets; factual recall preserved while reasoning / multilingual / instruction-following degrade — "decoupling between performance and reliability". |
| D1.4 | Validation and constraint: the generic claim (perplexity is a blind readout) is taken; ours is not — a weight-space subspace identified by cross-fine-tune consensus, with matched-null controls on both readouts; Duan and Rath compare full-precision to compressed with no energy-matched control → §7 should name this differentiation. |
| D2.1 | The most important finding, on §5: decodability collapse (0.93 → 0.10 vs 0.80 energy-matched) under ablation of the carrier is close to definitional — shows the band *carries* position, not that the model *uses* it; §1's own carries-vs-read distinction indicts §5; RMASK already established linear presence ≠ use; Basu = 53-point probe-vs-behavior gap; a reviewer turns §1 on §5 within a page. |
| D2.2 | Fix: a behavioral position-dependent readout under the same matched control — induction/copying accuracy, positional retrieval, length generalization — not a probe; if the band is an addressing mediator, that is the stronger claim and the title should make it. |
| D2.3 | ○ "readout-mediator angle" (2026, ID unpinned): a sin/cos probe recovers day-of-year almost perfectly, ablating its direction changes nothing, while a 4-dim DAS subspace at the same layer collapses performance — do not cite until located; the argument holds without it. |
| D3.1 | ✅ *Massive Activations Are Architecturally Robust* (Jun 2026, 2606.20743): "Ledger Residuals" split the residual into protected and mutable streams; the model rebuilds the canonical fixed-dimension start-token outlier inside the protected channel; a stronger sparsity penalty makes it more persistent and concentrated; matched-loss LMs at 160M/290M → functional, not incidental. |
| D3.2 | With Sun et al. 2026 (spikes as load-bearing implicit parameters), 2603.05498, and ○ 2605.08504 the cluster converges on high-energy = functional; our headline is the opposite for the non-spike band — a good position, but §9's one sentence on Sun no longer covers it. |
| D3.3 | 2606.20743's re-emergence is a live alternative reading of our inheritance (A6) and re-formation findings: a structure that rebuilds itself under architectural pressure is not obviously "mass the model barely uses". |
| D4.1 | A question §8 does not exclude: the band is defined on q/k inputs; RoPE partitions q/k into d/2 two-dimensional frequency subspaces rotated by position — is the band a RoPE frequency band? If yes: conserved / high-energy / low-gain / carries-position all have one boring explanation and the paper collapses; if no: a one-line exclusion that kills the most obvious deflation. Cheap per-layer overlap check; belongs in §8 beside "not the BOS/attention sink". |
| D4.2 | Given §5's positional-function claim, this moved from nice-to-have to the paper's most exposed flank. |
| D5.1 | Voita et al. 2019 — classical precedent: positional heads (adjacent-token, high attention weight) are among the least important by ablation while low-attention rare-word heads are essential; the priority claim for "observational measure diverges from causal importance"; §1 reads as if the idea were new. Verified only as a citation inside ○ 2601.04398 — go to Voita directly. |
| D5.2 | ○ *Deconstructing Positional Information: From Attention Logits to Training Biases* (ICLR 2026) — additive vs multiplicative encodings; a "single-head deposit pattern" proved inherent to multiplicative encodings. |
| D5.3 | ○ *Positional versus Symbolic Attention Heads: RoPE Geometry and Length Generalization* (May 2026). |
| D5.4 | ○ Position Encoding survey (Aug 2026) — how RoPE turns absolute indices into relative phase in Q·K. |
| D6.1 | ○ *Ablation-Reversible Heads Don't Transfer* (Jun 2026) — head sets whose ablation selectively damages one capability; tests ablation-reversibility → importable: does restoring the band's clean activations restore position decodability? |
| D6.2 | ○ SCALPEL (capabilities as low-rank parameter subspaces, precise removal). |
| D6.3 | ○ Subspace-Aware SAEs. |
| D6.4 | ○ Cross-Layer Interaction under Weight-Space Ablation. |

**Intake count (re-tallied from the tables):** A-touched 34 · B 24 · C 37 · D 21 → **116 IDs**. §7 must show 116 landing rows. (The plan's first draft said 120/35/40 — a tally error, corrected here rather than smoothed.)

---

## 2. VERIFICATION LEDGER (phase P1 — DONE 2026-08-25; two read-only agents, 99 tool reads; every row re-read at the artifact)

Legend: **M** match · **M+** match with a scope fact the claim omitted · **X** mismatch (caught error) · **NF** not found. `R/` = `paligemma1-pi0/research/`; `G/` = the gutenberg worktree's `R/`.

| V | claim (source) | artifact → field | value found | status · note |
|---|---|---|---|---|
| V1 | TENANT R3 0.19/0.20 → 16.28/22.32 (B1.1) | `R/2026-08-06_tenant_result.md:58,61-62,109` (prose only; no tenant JSON on disk) | AdamW 16.13×/0.191 and 16.50×/0.201 in/out; SGD displacement 16.28/22.32 with SGD's own grad ratio 16.21/17.28 | **M+** — seed 2's displacement (22.32) overshoots its gradient ratio (17.28); "rises to the gradient ratio" is seed-1 exact, seed-2 above. |
| V2 | TENANT R2 0.263/0.268 vs 0.401/0.406 (B2.4) | same `:48-50` | leverage 0.401/0.406, core 0.263/0.268, random 0.0162 ≈ Haar 0.0156 | **M** — "gradient capture is a coordinate-leverage phenomenon", structured control 1.5× the core. |
| V3 | A-TENANT-1 leak 0.87–0.90 (B5.2) | same `:89-91` | 0.87–0.90; random arm 0.17 | **M** — the 0.17 random reference travels with it. |
| V4 | M-A3 0.223 → 6.184 (×27.7); Haar 0.94–1.05; complement 0.83 (B1.2) | `R/mercator_core_vs_control.json .rows[1]`; journal_cont `:434,436,443,2527,2540` | core32 27.689; haar 1.053/0.943/0.946; complement 0.829; anti32 1.178; topσ 1.603; bottomσ 2.177 | **M+** — "every other bank 0.8–2.2×" = 0.83–2.18 battery ✓; the pre-registered ε-monotonicity gate **fails** (0.223→0.277→0.233→0.555) — A §4.3 "ε floor irrelevant" must carry that. |
| V5 | M-Q 0.0768→0.0794; 0.0137→0.1805; "47× collapses to ~1" (B1.3) | journal_cont `:488,498,502,519-527`; completion_report `.arms[45].note` | grad share unrotated 0.0768 / hadamard 0.0794 / align 0.0779 / haar 0.0798–0.0797; motion share 0.0137 → 0.1805; native delivery core 0.181 vs complement 8.56 (47×); under Hadamard all banks 2.1–2.6 | **M+** — the *spread* collapses (core 2.278 vs complement 2.564 ≈ 1.1×); absolute deliveries do not go to 1. Wording: "the spread collapses", not "to ~1". |
| V6 | CO-A2 MECHANISM-CLEAN: S_net −0.04 vs [−4.1, −3.3] (B1.4) | `R/2026-08-17_copernicus_result.md:28-29`; `copernicus_arms.tsv:9`; completion_report `.rows[3].verdict` | unrotated −3.6863, hadamard −0.0413, core delivery 0.170→2.319, lr band [−4.0716, −3.3438] | **M+** — the frozen token is **DUAL: COVERAGE-IMPOSSIBLE (frozen band) \| MECHANISM-CLEAN (repaired band, post-hoc)**; item 96 caught a post-unblind band change (lr 8e-5 misses frozen admissibility by 0.26%). B quotes the bare token; A has the dual. Cite as DUAL. |
| V7 | MN-7 0.2194 / 0.6381 / 0.8679 / 0.8660; 72/72; r=512; 200 steps (B1.5) | `R/mendel_arms.tsv:18` = `mendel_completion_report.json:109` (free-text `artifact` string; **no `mendel/mn7*.json` exists**) | as claimed; verdict SPAN-CLEAN; 4 types, 18 layers, fp32 | **M** — machine-readable home is a free-text string only. |
| V8 | CO-F1 0.4764 [0.4371, 0.5161] (B2.2) | `R/2026-08-17_copernicus_journal.md:272-274` (JSON is S3-only) | activation-magnitude 0.4764 [0.4371, 0.5161] vs **γ² 0.0273 [0.0197, 0.0352]**, ~17× worse, no overlap; REFUTER-FIRED; 54 activation cells vs 90 γ cells, o_proj excluded | **M+** — the competitor was γ², not "gradient statistics" (that comparison is M-8: 0.42 vs 0.31). |
| V9 | GB-A2 ceiling 0.307; λ32/λ31 1.007 (A-2.a, B2.2, C3.3) | `G/gutenberg_gba2_ceiling.json .ceiling_summary.median`, `.lam32_over_lam31.median` | 0.3070 (per layer 0.182–0.447; A/B vs full 0.532/0.570; CEILING-CLEAR, GB-A/ceiling 0.191); λ32/λ31 1.0071 (range 1.002–1.018 is the union with λ33/λ32) | **M** — **0.4545 is NOT this statistic**: it is MENDEL MN-12's bootstrap re-draw Jaccard (`mendel_completion_report.json:154`, 108 cells, 38/108 stable). Never quote them side by side. |
| V10 | write-avoidance 0.041 / 0.121 / 0.125, 2592/2592; "≤ k/m"; item 75 "no avoidance-ratio row ships" (B2.3) | `R/mendel_arms.tsv:13` (**MN-2**), `2026-08-19_mendel_journal.md:1534-1550`; item 75 = `R/2026-08-14_queue_addendum_post_start.md:625-635` | sink 0.04126 vs energy-matched 0.12099 vs Haar 0.12498 = √(32/2048); token ENERGY-ONLY (journal says the token misdescribes: the sink sits 3× *below* the control; prereg sign error) | **X (attribution + unit)** — the numbers are MENDEL MN-2, not MERCATOR; they are **Frobenius-norm shares** (squared-energy chance would be 0.0156). Item 75's closure is "re-label program-wide + matched-spectrum null required"; the phrase "no avoidance-ratio row ships" exists nowhere (BALLAST's paraphrase). |
| V11 | top-32 energy overlap 0.300 vs 0.00625 (48×); "argmax IS the #1 energy coordinate at L24/L47" (B2.5; live draft A-row L6) | `R/amundsen_core_topenergy_overlap.json` | median 0.30031, max 0.46260, chance 0.00625, 48.05×; `per_layer[24]` 0.394, `[47]` 0.179 | **M on the four numbers; NF on the argmax clause** — the JSON has no argmax/top-coordinate field; L47 is below the median. The live draft's App C / A-row L6 cites this JSON for the argmax sentence → unbacked (→ L4). |
| V12 | 15/32 in top-32 position-0 energy coordinates (~30×) (B2.5) | `G/gutenberg_gb5_rmsnorm.json .median.n_top32_corelev_in_top32_pos0`, `.chance_top32_overlap_of_2048`, `.median.pos0_share_of_total_energy` | 15.0 / 0.5 = 30.0×; per-layer counts 3 (L0) … 20 (L9), layers 0–17; pos-0 share 0.126% | **M** — substrate gemma-2b (**O2**), EXPLORATORY rider. |
| V13 | O1 reader gain 0.716× (B2.6) / 0.72× (A) | `G/gutenberg_gb2b_o1gain.json .median.q_proj.core_over_haar`, `.anti_over_haar` | 0.7162; complement q 2.769, k 3.780, v 2.614, gate 1.886; overlaps core∩top32 0.0145 (≈chance 0.93×), ∩bottom32 0.0435, ∩bottom256 0.275 | **M** — 0.13× is O2's (`amundsen_reader_gain.json`); GB-2b `.why`: the paper had quoted O2's overlap and gain as O1's. |
| V14 | GB-1 2.902 [2.738, 3.084], 98/98, q and q+k; S/C 2.44; Haar 23.1× (B3.1, A-2.b) | `G/gutenberg_gb1_verdict.json .sites.q.E_over_C`, `.S_over_C`, `.sites.qk.E_over_C`, `.dnll.core32/haar32` | 2.9023 [2.7384, 3.0843]; 98/98; qk 2.025 [1.962, 2.096]; S/C 2.436 [2.307, 2.589]; core/haar ΔNLL 0.15221/0.006578 = **23.14×**; topenergy/haar 52,694× | **M** — the 23.1× is **O1 / GB-1 / per-token ΔNLL**. |
| V15 | 14B inversion: B 5.172 [4.382, 6.068] vs A 4.96 [4.11, 5.94] / 5.03 | `R/amundsen_am1_verdict.json .E_over_C`, `.verdict`; `_am1b_ .S_over_C`, `.verdict`; `G/gutenberg_gb3_verdict.json .S_over_C`, `.E_over_C`, `.fresh_draw_arms`, `.verdict` | AM-1: 4.9648 [4.1085, 5.9378], n=98, **`.verdict = "VOID-INSTRUMENT"`** (planted control failed); AM-1b: 5.0291 [4.2093, 5.9769], 94/98, `FINDING-SURVIVES`, **EXPLORATORY rider, Δppl, n_draws=1 for core**; GB-3: S/C **5.1718 [4.3820, 6.0675]**, E/C 5.516 [4.678, 6.428], 96/98 (spec) 91/98 (energy), fresh draws s3/s4/s5, **per-token ΔNLL**, `AM1B-CONFIRMED`, qk bridge 7.617 | **M, three distinct measurements** — same object (Qwen2.5-14B O3), different readouts/draws. B is right that 5.172 is the confirmatory number; A's O3 row must carry AM-1's VOID token and AM-1b's EXPLORATORY register beside GB-3. |
| V16 | "same run reads 23.1× more load-bearing vs Haar" (B3.1) | as V14; `R/2026-08-19_amundsen_result.md:197-198` | O1/GB-1 ΔNLL: 23.14×; **O3/AMUNDSEN ppl: 6×** (+0.152 vs +0.024) | **M+** — B attaches the 23.1× to the 14B sentence; it belongs to O1. Two Haar-null figures exist (6× ppl on O3, 23.1× ΔNLL on O1); never merge them. |
| V17 | GB-5: B −0.396 vs A −0.46 vs BALLAST −0.459 / −0.046 | `G/gutenberg_gb5_rmsnorm.json .median.*`; result doc Result 5 | `rho_gain_lngain` **−0.4590** (per-layer +0.775 … −0.845; 8/18 positive → sign-unstable) = the RMSNorm-account test, refuted; `rho_gain_energy` **−0.3955** = the "free finding" (abstract ρ = −0.40); partial given LN gain −0.294; `rho_corelev_gain` **−0.0457** (unquoted anywhere); also unmined: `rho_corelev_energy` 0.197, `rho_corelev_lngain` 0.111, `rho_corelev_pos0` 0.093, `rho_energy_lngain` 0.530 | **M — all three exist and are different statistics.** Register: EXPLORATORY rider, **gemma-2b (O2), 18 layers, Spearman**. "Two free findings" = ρ(gain, energy) −0.396 and the BOS 15/32. |
| V18 | GB-2c 2.23× vs 2.90× → ~75%; GB-4 CURVE via degenerate arm (B4.2) | `G/gutenberg_gb2c_o1twin.json`, `G/gutenberg_gb4_surface.json`; result doc Result 10 | gain ratio 2.2317 (spec-matched 1.571) vs cost 2.9023 [2.7384, 3.0843] → ln ratio 0.753; DIRECTIONAL by the frozen rule (outside CI); GB-4 auto-CURVE, 0.335 replicates discarded, degenerate arm = bottomsigma32 (cost 1.0e-4 nats, gain 2e-5) — "does not establish the two-factor law and does not cleanly test it either" | **M** — "untested, not refuted" is the result doc's own phrasing; forward pre-registration: pre-exclude arms whose cost CI includes zero. |
| V19 | AM-7 TRANSIENT-ONLY; "the one benchmark with headroom is slightly worse"; ~1.10× wikitext; 33× lr (B4.3) vs live §9 "MMLU has no headroom" | `R/amundsen_am7_verdict.json .benchmarks`, `.headroom`, `.lever_benchmarks`; `amundsen_am2_verdict.json` | mmlu_cloze informative (0.342, 4.54σ): Δ **−0.0124** [−0.0278, +0.0015] p 0.098; mmlu_blankimg uninformative (1.08σ): +0.0124 [−0.0088, +0.0344] p 0.314; BH rejects neither; lever_benchmarks []. AM-2 INTRINSIC-COST ratio 1.1035 (margin 0.0035 over the 1.10 bar; 2 of 3 seeds 1.0936/1.0937 below it); lr 3e-6…1e-4 = 33.3×; rotated **task** loss 2.4641 beats unrotated 2.5085 at its own best lr | **M** — B4.3 is supported verbatim (result `:156`). **Live draft §9 names only the uninformative benchmark** and says the instrument "cannot speak" — incomplete: mmlu_cloze had headroom and read slightly worse, n.s. (→ L4). |
| V20 | AM-5b re-forms "by ~3600, windowed 0.951" (B5.1; A §1/§3/§4.4) vs A graveyard "0.95 by 5000" | `R/amundsen_am5b_verdict.json`, `_trajectory.json`; journal `:600-613`; `amundsen_arms.tsv:12` | windowed: 120 8.963 · 600 2.677 · 1200 1.711 · 2400 1.186 · 3000 1.240 · **3600 1.069** · 4200 1.198 · **5000 0.951**; top-level verdict AMBIGUOUS-EXTEND (cumulative 1.32 at 5000; crosses 1.25 at ~2829) | **X (splice)** — 0.951 is the step-5000 value; ~3600 is the prose onset of parity. Correct sentence: "windowed tracker at parity from ~3600 (1.07) and 0.951 at 5000; cumulative still 1.32 → AMBIGUOUS-EXTEND". Both A and B spliced it. |
| V21 | MN-7 66.8% vs ~36%; W15 f_perp 0.81 Adam-measured (B7) | `R/mendel_arms.tsv:18`; `paligemma2/research/2026-06-05_w15_result.md:43,93`; `2026-06-18_gate3_outofspan_journal.md:45,72-78` | MN-7 note: "the banked 'Adam ~36% outside' measures 66.8% here; different setup, so the ORDERING replicated, not the constant" ✓. **f_perp(install) = 0.81 is the share of the install-*gradient* energy outside W_before's top-eff-rank span** — a gradient statistic; no optimizer is named anywhere in W15; GATE3's out-of-span side-adapter route is "COMPLETE: NO WIN" (in-span recovers best, out-of-span worst) | **M on 66.8/36; X on the inference** — f_perp is optimizer-independent (it is the gradient, not an update) and is measured against a *different span* (weight top-eff-rank, not MN-7's activation span; memory: "f_perp names TWO objects"). B7's Adam-scoping applies to trained-ΔW out-of-span claims and to GATE3's Adam-trained routes, not to f_perp itself. |
| V22 | HUMBOLDT H3 site and values (C1.3) | `R/2026-08-14_surprise_mining_report.md:70-72`; `2026-08-09_humboldt_journal.md:64-67`, `_result.md:83` | 0.506 (7.6×) L9; L17 5.8×; π0 L9 0.704 (9.0×); L0 inverts; **e_U read at the q_proj input (the FUNC site) for q/k/v banks** | **M; site resolved** — VESALIUS's `o_proj_in` GQA void does not touch H3. No small JSON of the position curves exists (raw series 9.94 GiB). |
| V23 | C's "~9× gradient in, ~0.31× motion out" (C1.2) | `R/2026-08-06_tenant_program_spec.md:8,44`; pragnanz spec `:7,93`; referee spec `:49`; **retirement**: `R/2026-08-04_erlangen_result.md:366`, `RESEARCH_INDEX.md:121` | "the pooled 9.01×/0.311 is RETIRED as a mixture statistic" (18 real q_proj at 16.25×/0.201 + 18 MQA k_proj kernel matrices at 0.91) | **X (retired number)** — C quoted a retired mixture statistic that survives in four downstream spec preambles. Live pair: 16.25× / 0.201× on 18 q_proj. |
| V24 | DARWIN S1/S2 (C2) | `R/2026-08-14_surprise_mining_report.md:8-30` | S1: k/v core 0.385/0.318 vs bottomσ 0.022/0.036 → 10–45× specific; q = low-σ byproduct. S2: outlier set MOBILE (gemma-2b 0.385 > ft-vqav2 0.313 > π0-reshell 0.287 > pt224 0.281 > ft-refcoco 0.260), sink FIXED — labelled **Hypothesis**, follow-up unrun | **M** — S1 is the better-supported half; S2's mobility is a hypothesis-to-kill (register header `:5`). |
| V25 | ERLANGEN 16.25× / 0.201×; k_proj 0.906; p5–p95 [0.001, 25.56] (B2.4, A-1.a) | `R/2026-08-04_erlangen_result.md:112,132-133,142,366` | q_proj 16.25 [0.001, 25.56] / 0.201 [0.080, 0.280]; k_proj 0.906 [0.395, 3.12] / 0.509 [0.335, 0.665]; "~80× separation" | **M** — the p5–p95 is on the gradient ratio; p5 = 0.001 so the median is the summary; k_proj under MQA is an exact kernel (4th unfailable null). |
| V26 | REFEREE 1.42; low-dose +0.023 (A-1.h, BALLAST 22) | `R/2026-08-06_referee_result.md:38-40,63,139-141` | exponent 1.418 on nine in-core textvqa cells; +0.023 (λ=1), +0.021 (λ=4), 3/6 CIs positive, best +0.048 [+0.022, +0.075]; λ=16 uniformly negative; "sits below the +0.05 bar" | **M** — with its own caveat: unpowered vs the +0.05 bar. |
| V27 | GB-A 0.0586 vs 0.0080, 18/18, 1000 draws (A-2.b) | `G/gutenberg_gba_overlap.json` | 0.05857; `rotation_null_median_p95` 0.008031 **and** `rotation_null_per_layer_p95` 0.008456 (18/18 is computed against the per-layer one); per-layer 0.029–0.145; DISTINCT | **M+** — two p95 fields; the quoted threshold and the 18/18 count come from different fields (→ L4 note). |
| V28 | D's section map (§0.1.2); live draft state | both DRAFT.md | Map **confirmed** (main §6/§8/§9/§10/App F = D's §5/§7/§8/§9/Gate). Live draft: **no positional/addressing claim at all** (0 hits; the routing story survives only in App F row F2 as a *retracted* claim: +0.063 vs random, **−0.462 vs energy-matched**); **RoPE 0 real hits** (the 4 greps were "properly/property"); Voita/Michel/Duan/Rath/UniComp/Vemula/"ballast" 0 hits; App G: 9 gates → 3 cleared bullets, "None outstanding" | **X on my own §0.1.1 ("RoPE: 4")** — RoPE was dropped, not deferred; the gate it guarded was deleted with the claim. Main-draft's 0.93→0.10 pair was `†` (registry-quoted, never re-derived) and has no artifact. |
| V29 | Literature status (C/D ✅ items; bib) | `G/…gutenberg_gbc_priorart.md`, `gb7_priorart_verify.md`, `gbc_bibfix.md`, `gb7_critic.md`; live `references.bib` (31 entries, all cited) | VERIFIED/CORRECTED at source: Chen (all three claim points; Thm 2 quoted), Sun (author/title; **full-text ablations unchecked**), Thomas (arXiv only; ICOMP acceptance uncorroborated), Feng 2605.12705, Pando, Basu (8 authors), Fora (input-side Q; "barely read" is our addition), Intruder, Ruan 2606.09658, muonft 2605.10468 (ICML 2026 — **poster qualifier missing**; critic: "thin fit"), Thickets 2603.12228 (bib says Poster; `bibfix` says Spotlight from a README — bib follows the critic), Chaudhury 2606.02860, 2605.16600 (adjudicated: null-construction fork flips the sign), 2608.05136 NO-SCOOP, 2410.17174 NO-SCOOP, hewitt. **Absent from the live bib:** Duan 2606.03002, Rath 2605.08137 (main bib: "author list unverified"), **Vemula 2606.20743 (flagged twice as the closest work a reviewer will find)**, 2310.17715, Voita/Michel (**never adjudicated anywhere**), Deconstructing Positional, Ablation-Reversible, SCALPEL, UniComp, 2605.08504 (title never recorded), 2211.09359 (scoop lanes only) | **M with 9 residuals** (→ L4). Bib has no `[?]` fields left; stale header comment at `references.bib:3`. |
| V30 | "+10838 ppl" top-energy deletion on O1 (A §1/§2; imported from the paper's A5) | `G/gutenberg_gb1_verdict.json .gates.topenergy32_dppl` | 10837.716; `.gates.tope_over_haar` 52,693.9 | **M** — added after the critic (P4). |
| V31 | O1 energy share 24%, 16× Haar (A §1) | `G/gutenberg_gb1_arm_shares.json .median_share.core32`, `.haar_share_median` | 0.2414 / 0.01506 = 16.03× (energy-matched twins 0.242–0.245; spec-matched 0.199–0.208) | **M** — added after the critic. |
| V32 | O3 energy share "~9%" (A §1/§4.5) | `R/2026-08-19_amundsen_result.md:44` | core32 median share 0.0904 vs energy-matched 0.0902 | **M** — added after the critic. |
| V33 | CORE-PROVENANCE 52.6× vs matched-random, "Haar-priced" (A §4.1) | `R/2026-08-03_core_provenance_result.md:130`; BALLAST scope 13 | +4.509 vs +0.086 (52.58×); PG1 control 50.88×; BALLAST: "Inheritance 52× is Haar-nulled — unpriced by the paper's own protocol" | **M** — the "unpriced" scope is BALLAST's adjudication, not a new measurement. |
| V34 | Chen Thm 2 bound ‖J_rms(x)‖_op ≤ ‖γ‖_∞/rms(x) (A §2) | `G/2026-08-19_gutenberg_gbc_priorart.md:110-112` | confirmed as their Theorem 2, matching the draft's citation form | **M**. |
| V35 | Grant arXiv:2603.19233; +103.6 ppl positive control on O3 (A §3) | live `references.bib` (`grant2026vla`); `R/2026-08-19_amundsen_result.md:48` | 2603.19233; +103.58 vs +103.62 banked | **M**. |
| V36 | AM-1 "+103 ppl at 14B" vs GB-1 "+10838" (A §2, both) | as V30 / V35 | two substrates, two units (O3 Δppl per window; O1 Δppl) | **M** — not one number; A §2 states both with objects. |

**Caught errors, in one place (never smoothed):** V10 (program attribution + unit, B/BALLAST) · V11 (argmax clause unbacked, BALLAST + live draft) · V20 (step splice, A and B) · V21 (f_perp inference over-reach, B) · V23 (retired 9×/0.31× pair, C) · V28 (my own "RoPE: 4" count; RoPE dropped not deferred) · V6/V16/V5 (token/attribution/wording scopes, B).

---

## 3. TENSION REGISTER (phase P2 — ADJUDICATED against §2)

| T | parties | tension | adjudication (final) |
|---|---|---|---|
| T1 | A §1/§2, memory vs scoop, C1.5, live draft | House term collision with Chen 2603.17771. | **OD1(a)**: "gradient sink" stays the internal house term; any external text renames (scoop rule stands); A §2 gets a name-history line; Chen's object keeps their name. |
| T2 | A-1.a vs B2.4, C1.2, V2/V23/V25 | 16× headline is Haar-priced and q_proj-only; leverage-matched control captures 1.5× more; C's 9×/0.31× is retired. | A §1/§4.2 rewritten: the claim is the **dissociation** (gradient in ≠ motion out, same run; SGD closes it — TENANT); 16.25×/0.201× stated as q_proj-only vs matched-random with the leverage-matched 0.40 vs 0.26 beside it; graveyard adds "16× as a sink-specific property" and "9.01×/0.311 (retired mixture)". |
| T3 | A-1.c/A-3.12 (noise) vs B2.1/B2.2, M-8, CO-F1, MN-4 (energy) | Which statistic is the address. | Activation energy predicts the **address** (M-8 0.42 vs 0.31; CO-F1 0.4764 vs γ² 0.0273; MN-4 SINKFORM membership 0.046 vs energy 0.394); M3 derives why (v̂ ≈ E[δ²]E[x²]); σ²/μ² is a co-varying **membership correlate** (M-A3 s1) and T* = σ²/μ² is the **horizon** law (SINKFORM), not the address law. The −½ exponent (C6) tests completeness. A §1/§4.3 restated with these roles. |
| T4 | A-1.b/A-2.c vs B2.5, V11, V12, live App C | Disjointness vs 48× overlap. | "Behaviorally opposite under deletion, not disjoint": top-energy overlap 48× (O3), BOS 15/32 = 30× (O2 rider). The **argmax clause is dropped** (V11 NF). Unit trap recorded: top-σ (weight SVD) 0.00023 ≠ top-energy (activation) 0.30. |
| T5 | A O3 row vs B3.1 (V15/V16) | 4.96 / 5.03 / 5.172. | Three measurements of one object: AM-1 4.96 (Δppl, arm verdict **VOID-INSTRUMENT**), AM-1b 5.03 (Δppl, EXPLORATORY rider, 94/98), GB-3 **5.172 [4.382, 6.068]** (ΔNLL, fresh draws, AM1B-CONFIRMED, 96/98; E/C 5.516). A's O3 row rewritten to carry all three with tokens. B3.1's 23.1× is O1/GB-1; O3's Haar figure is 6× (ppl). |
| T6 | A-3.15 vs B3.2 (V17) | −0.46 vs −0.396 vs −0.046. | Three statistics from one artifact: ρ(gain, LN-gain²) −0.459 sign-unstable = RMSNorm account **refuted**; ρ(gain, carried energy) **−0.396** = the free finding (abstract −0.40); ρ(core leverage, gain) −0.046 unquoted. All on **O2 (gemma-2b)**, exploratory rider. B3.2 lands with the O2 tag; A §4.5 gains the −0.396 line. |
| T7 | A-1.h, B4.3 vs BALLAST 22, MN-17, live §9 (V19, V26) | "No benchmark capability". | Three readouts, stated separately: (i) training-task loss — REFEREE low-dose +0.023 real but generic (MN-17) and below the +0.05 bar; AM-2 rotated task loss 2.464 < 2.509; (ii) wikitext ppl — intrinsic 1.1035× (margin 0.0035; 2/3 seeds below 1.10); (iii) benchmarks — AM-7 TRANSIENT-ONLY; the one informative benchmark (mmlu_cloze, 4.54σ) reads −0.012, CI straddling zero; blank-image MMLU uninformative. B4.3 supported; live §9 incomplete (→ L4). |
| T8 | GB-5/E6 vs C1.1/C1.4 | RMSNorm Jacobian in two roles. | Read-side per-coordinate account: **refuted** (V17). Write-side brake (Chen Thm 2, VERIFIED at source): open hypothesis; TENANT's SGD replay discriminates against a purely forward-path suppression (SGD moves the core from the same snapshot) — written as an explicit ◇ link in A §4.2. |
| T9 | A-2.c SINK-ORDER vs C1.2 chain | Opposite arrows. | Different sides: read-side symptom (deleting the band collapses attention onto BOS) and write-side cause (attention sink concentrates gradient) can both hold. Composition = hypothesis-to-kill; consistent-with: H3 at the q_proj-input site (V22) and 15/32 BOS overlap (V12); killers: V-scale / pre-norm removal applied to our object. Lands in A §2 and §6. |
| T10 | §0.1.1–3, V28, V29 | Paper state. | What-is-where table + residual port list in L4 (11 items). Applied to the gutenberg draft under OD2 as reversible uncommitted edits. |
| T11 | A-7/A-2.a vs C3.2, E8, V9 | Identifiability standard. | GB-A2 0.3070 (disjoint halves) is the same-object ceiling; MN-12 0.4545 (bootstrap re-draw, 108 cells) is a different statistic — never side by side. Chordal distance on simultaneous splits computed nowhere → E13. A §7 gains the rule. |
| T12 | A-2.a/CURIOSITY 4.12 vs B2.2 | "Consensus-Gram never load-bearing". | Hypothesis-to-kill: CO-F1 vs GB-A2 is cross-instrument (Jaccard vs bank cells; 0.4764 vs 0.3070 are not the same estimand). Killer = C6 exponent + E15 same-instrument comparison. A §6 decider, not graveyard. |
| T13 | B6.2 | SGD-family rebuild is new. | E9, killer named; n ≥ d/rank → ≥4 SGD runs at r=512 (MN-7 has one). |
| T14 | B7 vs V21 | f_perp Adam-scoping. | **B7 over-reaches**: f_perp(install) 0.81 is an install-*gradient* statistic vs the weight top-eff-rank span — optimizer-independent and a different span from MN-7's. Surviving rider: trained-ΔW out-of-span claims and GATE3's Adam-trained side-adapter routes (NO WIN) are Adam-scoped → E10 narrowed to that. A-3.1 annotated. |
| T15 | A-3.6 vs C4.2 | PLENUM scope. | Annotated: negative is scoped to fine-tune-side predictors; acquisition-side predictor (Feng 2605.12705, VERIFIED) unobservable in our design. |
| T16 | A-6.4, A-5, E2, F1/item 8 vs C10 | Muon in four places. | One decider cell: Muon-pretrained base (E2; killer = same-strength sink) · Muon/Lion fine-tune pinning order (item 8, unmeasured) · Ruan's isotropy/effective-rank readout (VERIFIED) · muonft (poster, thin fit) · 2605.06654 (AdamW forgets less than Muon) as the contradiction M4 addresses. |
| T17 | C1.2 vs A/CURIOSITY 4.4 | "Never explained why gradient concentrates". | No conflict; 4.4 is open; Chen is the candidate; lands as such. |
| T18 | D2/D4 vs V28 | The critiqued claim was withdrawn; tests unrun. | Paper: no positional claim; RoPE **dropped, not deferred**; behavioral-readout gate deleted with the claim; the routing story sits in App F as retracted (sign reversal −0.462 vs energy-matched). A-3.3 annotated: 0.93→0.10 was registry-quoted, never re-derived (`†`), and the successor routing test reversed sign. Tests → E11 (RoPE image) and E12 (behavioral readout), both benched with killers. |
| T19 | D3.3 vs A-1.d/e, A-4.4 | Re-emergence as alternative reading. | Added to A §4.4 with the discriminating observation: energy-matched deletion cost of the *re-formed* band (if again cheapest of its energy class, "functional because it rebuilds" is unsupported). Vemula VERIFIED-absent from the live bib (→ L4). |
| T20 | B2.3 arithmetic (V10) | ≤ k/m vs 0.125. | Norm shares; MN-2 not MERCATOR; sentence landed with the unit. |

---

## 4. LANDING MAP (phase P3 — APPLIED 2026-08-25; every edit rests on a §2 row)

**L1 — `studies/lineage/UNDERSTANDING.md` (A), in place (297 → 451 lines).** §1 rewritten as the three-verdict
picture (B0) with A-1.a scoped (T2), A-1.b re-stated as opposite-not-disjoint (T4), the address law as activation
energy with σ²/μ² demoted to correlate/horizon (T3), M5 as the practical corollary (B5.2), the three readouts of
"no lever" (T7), the AM-5b steps corrected (V20), B3.3's "one fact seen twice". §2: reproducibility paragraph
(C3.1–3.3, V9; MN-12 0.4545 firewalled), O1/O2/O3 rows re-priced with tokens (T5, T6, V13–V16), sources
extended, name history (T1/OD1), topenergy / spike / Chen clauses rewritten (T4, T8, T9; argmax dropped per
V11; H3 site per V22). §3: seven rows annotated (W15/T14, REPRICE/C6 C13.1, conserved-core/T18, CTRLIFACE/C9,
PLENUM/T15, ERLANGEN/V23, MERCATOR/V4 V5, COPERNICUS/V6 V8) and three rewritten (AMUNDSEN/V15 V16 V19 V20,
MENDEL/V10, GUTENBERG/V14 V15 V17, BALLAST/V10 V11). §4: all seven links rewritten with the verified numbers;
link 8 (M5) added; ◇ caveats for the Chen write-side chain (T8), the Vemula alternative reading (T19), the DUAL
token (V6), the failed ε gate (V4). §5: twelve rows added. §6: re-ranked to eleven deciders, E9–E27 wired in.
§7: five rules added (carry ≠ use; reproducible rank; tokens travel; retired numbers; same unit/readout). §8:
2026-08-25 entry with the caught-error list and updated gaps.

**L2 — `2026-08-19_open_items_collection.md` §E:** E9–E27 appended (each with killer and cost; E10 and E17
text-only and applied; E19–E21, E27 cross-references; E22–E26 gated on the E16 verification queue; D6.1's
reversibility test written into E12).

**L3 — `CURIOSITY.md`:** one dated "External anchors" block after 4.12 (4.4, 4.5, 4.9, 4.10, 4.11, 4.12), past
entries untouched per the file's own append rule. The larger A2 debt is not absorbed.

**L4 — Paper, gutenberg worktree (uncommitted; note the worktree already carried uncommitted DRAFT.md edits
dated 2026-08-20 15:52 and rebuilt `out/` files before this session — untouched here):** §7 genre-positioning
paragraph (D1.1, D1.2, D1.4) · §8 massive-activation cluster + Vemula + alternative reading (D3.1–D3.3) · §9
benchmark paragraph completed with cloze MMLU (V19) and a withdrawn-claim paragraph (D2.1, D2.2, D4.1) · A17
row extended (V19) · L6 row and App C argmax clause withdrawn (V11) · abstract and R5 ρ = −0.40 tagged to the
gemma-2b census core (V17) · App C RoPE bullet "unrun" (D4.1) · A15 p95 field note (V27) · A9b unit clause (V15)
· App G gate 4 "opened, not cleared" with the withdrawn ≠ cleared distinction (V28) · bib: three entries carried
over with verify-at-source notes, `muonft2026` poster qualifier (V29), header comment updated; every cite key
resolves. **Not done, recorded:** Voita/Michel remain uncited (never adjudicated — E16); 2310.17715 (critic
flag, outside the three agents) not added.

**L5 — memory:** `project_programs.md` registry line + two transferable lessons; `MEMORY.md` hook updated.

**L6 — Registry gap:** unchanged (0 rows for nine programs on main); recorded in A §8 and open item A3.

---

## 5. OWNER DECISIONS — taken at the recorded defaults on the owner's "execute end to end" instruction

- **OD1 — house term → (a):** "gradient sink" stays internal; every external text renames; name history in A §2.
- **OD2 — where edits land:** in place on the untracked main-worktree docs; the paper port applied in
  `../ntm-frozen-gemma-gutenberg` as reversible uncommitted edits (`git diff` shows them; nothing committed).
- **OD3 — new items:** benched (recorded with killers); text-only riders applied (E10, E17).
- **OD4 — commits:** none.

---

## 6. EXECUTION PLAN

| phase | what | who | output |
|---|---|---|---|
| **P0** | This file (done): intake §1, ledger skeleton §2, tension register §3, landing draft §4. | lead | §1 = 116 IDs |
| **P1** | Artifact verification V1–V29. Two read-only agents in parallel: (i) main-worktree artifacts (TENANT, ERLANGEN, MERCATOR, COPERNICUS, MENDEL, AMUNDSEN, DARWIN, REFEREE, W15/GATE3, HUMBOLDT); (ii) gutenberg-worktree artifacts (`gutenberg_*.json`, result doc, `gbc_priorart`, `gb7_priorart_verify`, `references.bib`, both DRAFT.md for V28/V29). Each returns `V | file | exact field | value` only; lead assigns status. | 2 agents + lead | §2 filled |
| **P2** | Adjudicate T1–T20 with §2 values; every MISMATCH written in full. | lead | §3 final |
| **P3** | Apply L1–L3 (+L4/L5 per OD2); each edit cites the V-row it rests on. | lead | edited docs |
| **P4** | Coverage: §7 filled (116 rows); one fresh critic agent given the four source texts + this file, asked only for omissions — 38 findings, all fixed (§8). | lead + 1 agent | DONE |
| **P5** | Report to owner: verified/mismatched counts, edits made, items benched, decisions still open. No commits. | lead | closing message |

Stop conditions: a P1 MISMATCH on a load-bearing number (V14, V15, V17, V25) halts P3 for that row until adjudicated; a P4 critic finding of any omission re-opens §1.

---

## 7. COVERAGE MATRIX (phase P4 — 116 / 116 IDs; every ID has a landing row)

| ID | §2 rows | §3 rows | landing | status |
|---|---|---|---|---|
| A-1.a | V2 V23 V25 | T2 | A §1(1), §4.2, §5 ×2 | landed |
| A-1.b | V11 V12 | T4 | A §1(2), §2 not-the-sink, §5 | landed |
| A-1.c | V8 | T3 | A §1(2), §4.3 | landed |
| A-1.d | V22 | T19 | A §1(2), §4.1, §4.4 | landed |
| A-1.e | V20 | T19 | A §1(2), §4.4, §5 (splice row) | landed, corrected |
| A-1.f | V13 V17 | T6 | A §1(3), §2 table | landed |
| A-1.g | V28 | T18 | A §1(3), §4.6, §6.1, §6.10 | landed |
| A-1.h | V19 V26 | T7 | A §1(3), §4.7 | landed |
| A-1.i | — | — | A §1(3) close, §7 | landed |
| A-2.a | V9 | T11 T12 | A §2 reproducibility ¶, §6.3, §6.9 | landed |
| A-2.b | V13 V14 V15 V16 V27 | T5 | A §2 O1/O2/O3 rows + sources | landed |
| A-2.c | V11 V12 V22 V24 | T4 T8 T9 | A §2 topenergy / spike / Chen clauses | landed |
| A-3.1 | V21 | T14 | A §3 W15 rider; E10 | landed, narrowed |
| A-3.2 | — | — | A §3 REPRICE row anchors; D1 x-ref | landed |
| A-3.3 | V28 | T18 | A §3 conserved-core row; E11 E12 | landed |
| A-3.4 | — | T9 | A §2 Chen ¶ (arrow compatibility) | landed |
| A-3.5 | — | — | A §3 CTRLIFACE row (Grant) | landed |
| A-3.6 | — | T15 | A §3 PLENUM row; E17 | landed |
| A-3.7 | V1 V2 V3 | T2 | A §4.2 §4.3 §4.8 (numbers verified) | landed |
| A-3.8 | V22 | T9 | A §2 Chen ¶ (H3 site) | landed |
| A-3.9 | V24 | — | A §2 spike clause (S1 vs S2 status) | landed |
| A-3.10 | V4 V5 | — | A §3 MERCATOR row (ε gate; 47× wording) | landed |
| A-3.11 | V6 V8 | T3 | A §3 COPERNICUS row (CO-F1 numbers; DUAL) | landed |
| A-3.12 | — | T3 | A §1(2), §4.3 (horizon ≠ address) | landed |
| A-3.13 | V15 V16 V19 V20 | T5 T7 | A §3 AMUNDSEN row rewritten | landed, corrected |
| A-3.14 | V7 V10 V21 | T20 | A §3 MENDEL row (MN-2 units) | landed |
| A-3.15 | V13 V14 V17 V18 | T5 T6 | A §3 GUTENBERG row (GB-3, GB-5) | landed |
| A-3.16 | V10 V11 | T20 | A §3 BALLAST row (two failed quotes) | landed |
| A-3.17 | V22 | — | A §2 Chen ¶ (void n/a) | landed |
| A-4.1–7 | V1–V26 | T2 T3 T7 T8 T19 | A §4 rewritten; link 8 added | landed |
| A-5.x | V2 V6 V10 V11 V20 V21 V23 | T2 T4 T20 | A §5 +12 rows | landed |
| A-6.1–7 | — | T12 T13 T16 T18 | A §6 re-ranked to 11 | landed |
| A-7 | — | T11 T18 | A §7 +5 rules | landed |
| A-8 | — | T10 | A §8 entry + gaps | landed |
| B0 | — | — | A §1 three-verdict structure | landed |
| B1.1 | V1 | — | A §1(1), §4.3 (seed-2 overshoot noted) | landed |
| B1.2 | V4 | — | A §1(1), §4.3, §3 MERCATOR (ε gate) | landed |
| B1.3 | V5 | — | A §1(1), §4.3, §3 MERCATOR (spread, not ~1) | landed, reworded |
| B1.4 | V6 | — | A §4.3 (DUAL), §5 | landed, corrected |
| B1.5 | V7 | — | A §1(1), §4.3 | landed |
| B1.6 | — | — | A §1(1) "not a quirk" | landed |
| B2.1 | — | T3 | A §1(2), §4.3 | landed |
| B2.2 | V8 V9 | T12 | A §2 reproducibility ¶, §6.3; E15 | landed as hypothesis-to-kill |
| B2.3 | V10 | T20 | A §3 MENDEL/BALLAST rows, §5 (attribution + unit) | landed, corrected |
| B2.4 | V2 V25 | T2 | A §1(1), §4.2, §5 | landed |
| B2.5 | V11 V12 | T4 | A §1(2), §2, §5 (argmax dropped) | landed |
| B2.6 | V13 | — | A §2 table, §1(3) | landed (already in A) |
| B3.1 | V14 V15 V16 | T5 | A §1(3), §2 O3 row, §4.5, §5 (23.1× attribution) | landed, corrected |
| B3.2 | V17 | T6 | A §1(3), §2 O2 row, §4.5, §3 GUTENBERG | landed with O2 tag |
| B3.3 | — | — | A §1(3) | landed |
| B4.1 | — | — | A §1(3) heading | landed |
| B4.2 | V18 | — | A §1(3), §4.5 | landed |
| B4.3 | V19 | T7 | A §1(3), §3 AMUNDSEN, §4.7; paper §9/A17 | landed |
| B5.1 | V20 | T19 | A §4.4, §6.7; E27 | landed, step corrected |
| B5.2 | V3 | — | A §1(1), §4.8 | landed |
| B6.1 | — | T3 T12 | A §6.3 (= C6) | landed |
| B6.2 | — | T13 | A §6.4; E9 | landed (benched) |
| B7 | V21 | T14 | A §3 W15 rider, §5; E10 | landed, narrowed |
| C0 | V29 | — | §0 rules; E16 | landed |
| C1.1 | V29 | T8 | A §2 Chen ¶ | landed |
| C1.2 | V23 | T2 T17 | A §2 Chen ¶, §4.2, §5 (retired pair) | landed, corrected |
| C1.3 | V22 | T9 | A §2 Chen ¶ (H3, site) | landed |
| C1.4 | — | T8 | A §4.2 ◇; E14 leg (a) | landed |
| C1.5 | — | T1 | OD1(a); A §2 name history | landed |
| C2 | V24 V29 | T9 | A §2 spike clause; E14 leg (b) | landed |
| C3.1 | V29 | T11 | A §2 reproducibility ¶ | landed |
| C3.2 | V9 | T11 | A §7 rule; E13 | landed |
| C3.3 | V9 | T11 | A §2 reproducibility ¶, §6.9 | landed |
| C4.1 | V29 | T15 | A §3 PLENUM row | landed |
| C4.2 | — | T15 | A §3 PLENUM row, §6.11; E17 | landed |
| C5.1 | V29 | — | A §3 REPRICE row | landed |
| C5.2 | — | — | E21 (= E5) | landed |
| C6.1 | V29 | — | A §3 REPRICE row | landed |
| C6.2 | — | — | A §3 REPRICE row (10 instances; D1) | landed |
| C6.3 | — | — | A §3 REPRICE row (replacement law) | landed |
| C7.1 | V29 | — | A §6.7 | landed |
| C7.2 | — | — | A §6.7; E20 (= E4) | landed |
| C8.1 | V29 | — | A §6.7 | landed |
| C8.2 | — | — | A §6.7; E19 (= E3) | landed |
| C9.1 | V29 | — | A §3 CTRLIFACE row | landed |
| C9.2 | — | — | A §3 CTRLIFACE row | landed |
| C9.3 | — | — | E26 (gated on E16) | landed (queue) |
| C10.1 | V29 | T16 | A §6.4; CURIOSITY 4.5; bib poster qualifier | landed |
| C10.2 | — | T16 | A §6.4; E2 x-ref | landed |
| C11.1 | V29 | — | CURIOSITY 4.9 | landed |
| C11.2 | — | — | A §6.11; E18 | landed |
| C12.1 | — | — | E22; CURIOSITY 4.11 | landed (gated) |
| C12.2 | — | — | E22 | landed (gated) |
| C12.3 | — | — | E22; CURIOSITY 4.12 | landed (gated) |
| C12.4 | — | — | E22 E16; CURIOSITY 4.11 | landed (gated) |
| C13.1 | V29 | — | A §3 REPRICE row | landed |
| C13.2 | — | — | E16 | landed (queue) |
| C13.3 | — | — | E25; CURIOSITY 4.10 | landed (gated) |
| C13.4 | — | — | E23 | landed (gated) |
| C13.5 | — | — | E24 | landed (gated) |
| D0 | — | — | §0 rules | landed |
| D1.1 | V29 | — | paper §7 sentence; bib (verify note) | landed |
| D1.2 | V29 | — | paper §7 sentence; bib (author list unverified) | landed |
| D1.3 | — | — | E16 | landed (queue) |
| D1.4 | V28 | T10 | paper §7 differentiation sentence | landed |
| D2.1 | V28 | T18 | A §3 conserved-core row, §7 carry≠use; paper §9 withdrawn-claim ¶ | landed |
| D2.2 | — | T18 | E12; A §6.10; paper §9 | landed (benched) |
| D2.3 | — | — | E16 (ID unpinned; never cited) | landed (queue) |
| D3.1 | V29 | T19 | paper §8 Vemula ¶; bib | landed |
| D3.2 | V29 | T19 | paper §8 cluster sentence | landed |
| D3.3 | — | T19 | A §4.4 ◇; paper §8 | landed |
| D4.1 | V28 | T18 | E11; paper App C RoPE bullet; A §6.10 | landed (benched; "dropped, not deferred" recorded) |
| D4.2 | V28 | T18 | A §3 conserved-core row (flank closed by withdrawal; exclusion still unrun) | landed |
| D5.1 | V29 | — | E16 (Voita/Michel never adjudicated; live §1 already cites Mu/Timkey/Salfati) | landed (queue) |
| D5.2 | — | — | E16 | landed (queue) |
| D5.3 | — | — | E16 | landed (queue) |
| D5.4 | — | — | E16 | landed (queue) |
| D6.1 | — | — | E16; reversibility import written into E12 | landed (queue) |
| D6.2 | — | — | E16 | landed (queue) |
| D6.3 | — | — | E16 | landed (queue) |
| D6.4 | — | — | E16 | landed (queue) |

**Count:** A 34 · B 24 · C 37 · D 21 = 116 rows above; 116 IDs in §1. After the P4 critic (below), every detail-drop finding was re-landed: B/C/D paper details now live in open item **E28** (external anchor cards) and, where they belong to the picture, in A §1/§2/§3/§6; the two A→merged omissions (SHACKLETON V2 in link 7; the GB-10 identifier) and the one missing landing (Sun's content in A §2) are fixed; the six imported numbers have ledger rows V30–V36. Landed 116; of these 9 landed with a correction to the source's number/attribution (A-1.e, A-3.13, B1.3, B1.4, B2.3, B3.1, B5.1, C1.2, and B7/A-3.1 narrowed), 11 landed as a gated/queued literature item (E16), 4 benched experiments (E9, E11, E12 + E13 offline).

---

## 8. P4 CRITIC REPORT AND FIXES (independent omission critic, 2026-08-25; 46 + 61 + 38 source sentences and 125 A statements checked)

| category | findings | fix |
|---|---|---|
| (a) source sentence with no §1 ID | **0** | — |
| (b) ID whose landing was missing from its target | 1 — C2 (Sun's three findings and the S1/S2 mapping were not in A §2) | A §2 spike clause now carries Sun verbatim-level content |
| (c) landing dropped a detail the source had | 28 — B: MN-7's 200 steps / 72/72 / "alignment not arithmetic" / "cleanest instrument"; Haar twins 0.94–1.05×; "best-established"; the "precious" deflation; "without any conservation law"; the caught-then-shipped sequence; "nothing to do with Adam"; "no ablation"; the three-leg IFF decomposition with its two named novelties. C: "in pre-norm transformers"; "measured in a lineage"; Thomas's Pythia-160M/r=128, N^(−1/4) not N^(−1/2), 70M–6.9B four families, the MERCATOR atlases; Feng's pipeline and "manifest ≠ disposition"; Pando's per-method results and "when explanations are faithful"; Basu's CBM 20/53 and SAE 3,695; Fora's method/substrate/result and the RELAW pivot; Intruder's numbers and full-FT-below-threshold; Grant's six models / four benchmarks / instruments / 94→10 / "critical when it doesn't"; Ruan's full signature and the muonft ↔ MN-7 arm; Thickets' method and PPO/GRPO/ES; BatchTopK's L1-misattribution mechanism; Transport Keys' substrates and thesis link; "cite for framing, don't lean on". D: Duan's INT6/51.3%/quote/Pythia-70M/TMLR; Rath's 24×/design/quote; "on both readouts"; Ledger Residuals / "more concentrated" / 160M/290M; the ○ identifying snippets | Every item re-landed: A §1 (B details), A §2 (Chen pre-norm, lineage, Thomas details), A §3 (Feng pipeline + disposition; Pando/Basu numbers; Chaudhury substrates/thesis/usage rule; Grant details), A §6 (Fora, Intruder, Ruan/muonft, Thickets details), paper §7 ("on both readouts") and §8 (Ledger Residuals, 160M/290M, "more concentrated"), and **E28** (full anchor cards incl. Duan/Rath extra numbers, BatchTopK mechanism, every ○ identifying snippet) |
| A → merged A omissions | 2 real (SHACKLETON V2 dropped from link 7; GB-10 identifier lost) + 1 moved-only ("not starved, not stiff, not the weight null space" now in §4.2/§2) | link 7 cites SHACKLETON V2; §6.7 says "GB-10 = E4"; moved-only left as is |
| numbers/claims in merged A without a ledger row | 6 (+10838; 24%/16×; ~9% O3; 52.6× "Haar-priced"; the Chen Thm 2 bound; Grant's ID and +103.6) | verified at artifact and added as V30–V36 |

Everything in source A that the critic checked one-to-one — 34 chronology rows, 42 graveyard rows, 7 rules, 7 links, 7 deciders, all aliases, every §2 number — is present in merged A.

**Status: DONE.** P0–P5 complete; 116/116 IDs landed; 36 ledger rows; 20 tensions adjudicated; 38 critic findings fixed. Nothing committed (OD4). Files touched: `UNDERSTANDING.md`, `CURIOSITY.md`, `2026-08-19_open_items_collection.md` (E9–E28), this file, the gutenberg worktree's `DRAFT.md` + `references.bib`, `memory/project_programs.md` + `MEMORY.md`.
