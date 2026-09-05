# Cross-Disciplinary Angles on LLM Geometry as Universal Computation

**Status**: exploratory survey — mapping research traditions onto our core question
**Date**: 2026-04-15
**Author**: research session with Claude Opus 4.6
**Companion to**: `2026-04-15_physics_of_llm_geometry.md` (physics-ML frameworks)

---

## Motivation

The physics-ML community (RG, QFT, SLT, scaling laws) is one lens on our question. But "can frozen LLM geometry serve as a general computation substrate?" is fundamentally a cross-disciplinary question. Different traditions approach it with different tools, different invariants, and — critically — different experimental predictions.

This document maps **every distinct angle we've identified**, organized by intellectual tradition. Each angle offers at minimum:
1. A core theoretical claim
2. A specific prediction for our research
3. A distinctive experimental approach (not just reinterpretation of existing data)

The goal is to identify which angles give us the highest-information experiments — the ones most likely to reveal the **boundary** of LLM geometry's generality.

---

## Part I: Engineering / Computer Science Angles

### 1. Reservoir Computing

**Tradition**: Computational neuroscience → recurrent network engineering (Jaeger 2001, Maass et al. 2002)

**Core idea**: ANY sufficiently complex fixed dynamical system can serve as a computation substrate. Echo State Networks (ESNs) and Liquid State Machines (LSMs) use random, untrained recurrent networks as "reservoirs." Only a linear readout layer is trained. The reservoir's job is to project inputs into a high-dimensional state space where linear separation becomes possible.

**The parallel to our work**: Our A7 experiment (frozen Gemma + linear decoder) IS reservoir computing — with a pretrained reservoir instead of a random one. The question "does pretrained geometry help?" maps directly to the reservoir computing question "do structured reservoirs outperform random ones?"

**What reservoir theory says**:
- **Echo State Property (ESP)**: the reservoir must have fading memory — past inputs influence current state but don't dominate indefinitely. Causal attention in Gemma naturally has this property (attention decays with distance for sliding-window layers).
- **Separation property**: distinct input histories must map to distinct reservoir states. Pretrained transformers are trained specifically to separate distinct contexts — this is what next-token prediction requires.
- **Edge of chaos**: reservoirs at the boundary between stable and chaotic dynamics have maximal computational capacity (Bertschinger & Natschlager 2004, Legenstein & Maass 2007). Too stable → inputs are forgotten. Too chaotic → states are noise. The edge of chaos maximizes the "usable memory" of the reservoir.

**Key prediction**: Pretrained LLM layers should sit closer to the edge of chaos than random-init layers. This would explain why A5 beats A2 (random Gemma) — not because of "learned features" per se, but because pretraining tunes the dynamical regime toward criticality, where computational capacity is maximized.

**Distinctive experiment**:
1. Compute the largest Lyapunov exponent of the frozen Gemma slice (L24-29) treated as a dynamical system. Perturb an input, forward through the 6 layers, measure divergence rate.
2. Do the same for a random-init slice (A2) and an LSTM (A0).
3. Prediction: Gemma L24-29 has Lyapunov exponent near zero (edge of chaos). Random Gemma has negative exponent (too stable, signals die). LSTM is tunable but starts far from criticality.
4. If confirmed: the "magic" of pretrained geometry is partly that pretraining finds the critical regime.

**Also testable**: Reservoir computing has well-developed benchmarks (NARMA, Mackey-Glass, nonlinear channel equalization) that are completely outside the NLP domain. Run frozen Gemma as a reservoir on standard reservoir computing benchmarks. If it outperforms random reservoirs, it's direct evidence for "pretrained geometry as superior computation substrate."

**Literature**: Jaeger 2001, Maass, Natschlager & Markram 2002, Verstraeten, Schrauwen & Stroobandt 2007, Lukoševičius & Jaeger 2009 (survey), Gallicchio & Micheli 2017 (deep reservoirs), Tanaka et al. 2019 (recent advances survey).

---

### 2. Algorithmic Information Theory — The Geometry as Universal Prior

**Tradition**: Theoretical CS / information theory (Solomonoff 1964, Kolmogorov 1965, Chaitin 1966)

**Core idea**: The optimal predictor for any computable sequence is Solomonoff's universal prior — a mixture over ALL computable hypotheses weighted by 2^{-K(h)} where K(h) is the Kolmogorov complexity (shortest program length) of hypothesis h. No finite system achieves this, but systems can approximate it.

**The hypothesis**: LLM pretraining on internet text approximates Solomonoff induction over the distribution of human-relevant computations. Internet text describes algorithms, mathematics, physics, biology, engineering, social dynamics — essentially all of human knowledge. A model that predicts this text well must internalize a prior over the computational structures that GENERATE this text.

**Deeper than "compression = computation"**: Deletang et al. (2023) showed LLMs compress non-text data. AIT explains WHY: the model has learned short programs (low-K descriptions) that generate diverse data types. The frozen geometry doesn't just store features — it stores an approximate **program library** weighted by how often each program is useful for predicting human text.

**Key prediction**: Transfer should work for any task describable by a short program (low Kolmogorov complexity). Transfer should FAIL for tasks requiring long programs (high K), regardless of domain.

This is a DIFFERENT boundary than:
- Sharma-Kaplan (manifold dimension)
- SLT (distributional similarity)
- Reservoir computing (dynamical regime)

AIT says the boundary is **algorithmic complexity of the task itself**.

**Distinctive experiment**:
1. Design a task battery ordered by Kolmogorov complexity: copy (K ~ 10 bits), reverse (K ~ 15), sort (K ~ 30), primality testing (K ~ 50), arbitrary cellular automata (K varies), tasks generated by random Turing machines (K → high).
2. Run frozen Gemma on each. Plot performance vs. estimated K.
3. Prediction: sharp performance cliff at some K threshold. Tasks below the threshold are "in the model's program library." Tasks above it are not.
4. The location of the cliff tells us how rich the program library is.

**The Solomonoff connection to the learnable selection question**: If the geometry encodes a universal prior, then different layers encode programs at different "lengths." Learnable layer mixing is equivalent to searching for the right program in the library — gradient descent as program search.

**Literature**: Solomonoff 1964, Kolmogorov 1965, Li & Vitanyi 1997 (textbook), Hutter 2005 (AIXI), Schmidhuber 2009 (compression-based AI), Deletang et al. 2023.

---

### 3. Compressed Sensing and Random Projections

**Tradition**: Signal processing / applied mathematics (Candes & Tao 2005, Donoho 2006)

**Core idea**: The Johnson-Lindenstrauss lemma shows that random projections from high-d to low-d preserve pairwise distances with high probability. Compressed sensing shows that sparse signals can be recovered from far fewer measurements than the ambient dimension requires.

**The hypothesis**: LLM geometry acts as a STRUCTURED projection — better than random projections because pretraining optimizes the projection for the distribution of signals the model encounters. The frozen slice is a "measurement matrix" that preserves the structure relevant to computation.

**Key prediction**: If frozen Gemma layers are acting as structured projections, they should:
1. Preserve distances between functionally distinct inputs (task-relevant discrimination)
2. Collapse distances between functionally equivalent inputs (invariance)
3. Do BOTH better than random projections of the same dimensionality

**Connection to our data**: The row-shuffle finding (destroying weight directions kills transfer) is consistent with this — random projections (row-shuffle) lose the structured measurement directions. The pretrained projections specifically preserve task-relevant structure.

**Distinctive experiment**:
1. For a given task, generate pairs of inputs that should be "functionally same" (e.g., copy sequences with same content, different position) and "functionally different" (different content).
2. Measure pairwise distances in frozen Gemma representation space vs. random projection space.
3. Compute a "discrimination ratio" (inter-class distance / intra-class distance).
4. Prediction: frozen Gemma has higher discrimination ratio than random projections of same dimensionality — it's a BETTER measurement matrix.

**Literature**: Candes, Romberg & Tao 2006, Donoho 2006, Baraniuk 2007, Johnson & Lindenstrauss 1984, Dasgupta & Gupta 2003.

---

### 4. Program Synthesis / Learned Interpreters

**Tradition**: Programming languages / program induction (Devlin et al. 2017, Ellis et al. 2021 DreamCoder)

**Core idea**: Program synthesis systems build libraries of reusable subroutines (DreamCoder's "learned library"). As the system solves more tasks, it compresses successful solution patterns into new library primitives. Future tasks are solved by composing library primitives.

**The hypothesis**: LLM pretraining implicitly performs program synthesis. The frozen geometry IS the learned library. Each attention head, each MLP column, is a "subroutine" that the model learned was useful across many training contexts. Task-specific readout = composing the right subroutines for a new task.

**Key prediction**: The frozen geometry should contain a discrete set of identifiable "subroutines" — not a continuous manifold of features, but a library of distinct computational operations. Different tasks should compose different subsets.

**Connection to superposition**: This is the program-synthesis interpretation of Elhage et al.'s superposition finding. Features in superposition = subroutines stored in a compressed library. Sparse activation of features = selecting relevant subroutines for the current computation.

**Distinctive experiment**:
1. Run many diverse tasks through frozen Gemma. For each task, identify which attention heads are causally necessary (via head ablation).
2. Build a "head usage matrix": tasks × heads, binary (used/not-used).
3. Look for structure: are there "universal" heads used by all tasks? "Specialist" heads used by one? "Module" clusters?
4. This directly reveals the library structure — which subroutines are general, which are specific.

**Deep question this raises**: If the library has K subroutines and a task requires composing J of them, is there a complexity ceiling? DreamCoder shows library-based systems scale well when the library matches the task distribution — but fail on tasks outside the library's compositional reach.

**Literature**: Ellis et al. 2021 (DreamCoder), Devlin et al. 2017 (RobustFill), Wong et al. 2021 (Leveraging Language for Abstraction and Program Search), Hewitt et al. 2020 (RNNs as programs).

---

## Part II: Biological Sciences Angles

### 5. Neuroscience — The Universal Cortical Algorithm

**Tradition**: Computational neuroscience / neuroanatomy (Mountcastle 1978, Hawkins 2004)

**Core idea**: Vernon Mountcastle's columnar hypothesis: all cortical columns — visual, auditory, motor, somatosensory, prefrontal — implement the SAME fundamental algorithm. The cortex is a sheet of ~150,000 identical computational units (columns). What makes visual cortex "visual" is its INPUT (from the eyes via thalamus), not its COMPUTATION.

**Evidence**:
- Blind people's visual cortex rewires for Braille reading and echolocation (Sadato et al. 1996, Thaler et al. 2011). The "visual" computation substrate processes non-visual inputs.
- Mriganka Sur's ferret experiments (Sur et al. 2000): rewire retinal input to auditory cortex → auditory cortex develops orientation selectivity for VISUAL stimuli. The cortical algorithm is the same; the computation adapts to whatever input it receives.
- Jeff Hawkins's "Thousand Brains Theory" (2021): each cortical column learns a model of an object/concept through the same sequence memory algorithm, applied to different sensory streams.

**The parallel**: Cortex = frozen geometry. Different sensory inputs = different tasks. Cortical plasticity (synaptic learning in upper layers) = trainable readout. The biological brain IS a frozen-geometry-as-universal-computation system, and it works.

**Key prediction**: Transfer should work best for tasks with **temporal/sequential structure**, because the cortical algorithm is fundamentally a sequence-processing algorithm (hierarchy of temporal predictions). Tasks without sequential structure (static classification, spatial reasoning with all information simultaneously present) should be harder.

**Deeper prediction from Thousand Brains**: Each cortical column builds a REFERENCE FRAME — a structured representation that places objects/concepts in a space with stable coordinates. If LLM attention heads implement something analogous to reference frames, they should support tasks that require stable spatial/relational coordinates — not just sequential tasks.

**Distinctive experiment**:
1. Test frozen Gemma on tasks with different temporal structure:
   - Strongly sequential: copy, assoc_recall, Turing machine simulation (current tests)
   - Weakly sequential: sorting (can be parallel), set operations
   - Non-sequential: static graph classification, image patch classification (reshape image to token sequence but task has no inherent temporal structure)
2. If performance drops sharply at the sequential → non-sequential boundary, the geometry is a TEMPORAL computation engine (like cortex).
3. If it doesn't drop, the geometry is more general than even cortex.

**Literature**: Mountcastle 1978, Sur, Angelucci & Sharma 2000, Hawkins & Blakeslee 2004, Hawkins 2021 (A Thousand Brains), Sadato et al. 1996, Yamins & DiCarlo 2016 (DNNs as models of cortex).

---

### 6. Developmental Biology — The Genome as Frozen Geometry

**Tradition**: Developmental biology / epigenetics (Waddington 1957, Kauffman 1993)

**Core idea**: A single human genome (~3B base pairs — comparable in scale to a 3B parameter model) encodes the instructions for 200+ cell types with radically different functions. The genome is FIXED after fertilization. Cell-type-specific behavior emerges from differential READOUT (gene expression programs), not different DNA.

Waddington's epigenetic landscape (1957): a fixed potential surface defined by the gene regulatory network. Different cell lineage signals (inputs) cause cells to roll into different attractor basins (cell types). The landscape IS the computation; differentiation IS the task-specific adaptation.

**The parallel**:
- Genome = frozen LLM weights (fixed, expensive to produce, encodes general instructions)
- Gene expression = task-specific readout (trainable decoder / adapter)
- Cell types = different tasks solved by the same genome
- Stem cells = mid-depth representations (pluripotent — not yet committed to a specific cell fate)
- Differentiated cells = output-layer representations (committed to next-token prediction, hard to repurpose)

**Key predictions**:

1. **Pluripotency at mid-depth**: Stem cells sit at intermediate differentiation stages — not too early (totipotent but unstructured), not too late (specialized but rigid). This predicts mid-depth layers are most transferable. Matches our A3/A5/A4 ordering exactly.

2. **Differentiation tree with barriers**: Not all cell types are equally accessible from each other. There's a tree structure: it's easy to go from hematopoietic stem cell to red blood cell OR white blood cell, but hard to go from red blood cell to neuron. Analogously, there should be a TASK DIFFERENTIATION TREE: clusters of tasks that transfer well to each other, with sharp barriers between clusters.

3. **Irreversibility at depth**: In biology, differentiation is mostly one-directional (Waddington's landscape slopes downward). Late layers should be the hardest to repurpose for non-language tasks — they've "differentiated" into next-token prediction specialists. This matches A4 (late layers) failing.

4. **Reprogramming is possible but costly**: Yamanaka factors (2006) can reprogram differentiated cells back to stem cells. Analogously, even late-layer geometry might be repurposable — but it requires more intervention (more trainable parameters, stronger adaptation) than mid-depth geometry. The cost of reprogramming tells you how "differentiated" the geometry is.

**Distinctive experiment**:
1. Run frozen Gemma on 20+ diverse tasks. Build a transfer matrix: performance[task_i, task_j] when a model trained on task_i is evaluated on task_j (without retraining).
2. Cluster the transfer matrix. Does it reveal a tree structure (like developmental lineage) or a flat structure (all tasks equally transferable)?
3. If tree structure exists: the "branches" tell us which computational primitives are shared and which are task-specific. The branch points are the most interesting — they're the "stem cell" computations.

**Literature**: Waddington 1957, Kauffman 1993 (Origins of Order), Takahashi & Yamanaka 2006 (iPSC), Moris, Pina & Arias 2016 (transition states in cell fate), Schiebinger et al. 2019 (optimal transport for developmental trajectories).

---

### 7. Evolutionary Biology — Exaptation and Pre-adaptation

**Tradition**: Evolutionary theory (Gould & Vrba 1982)

**Core idea**: EXAPTATION — a trait evolved for one function being co-opted for a completely different function. Feathers evolved for thermoregulation, then were exapted for flight. Swim bladders evolved for buoyancy, then were exapted into lungs. The trait's STRUCTURE happened to be useful for something it was never selected for.

**The hypothesis**: LLM geometry is an exaptation. It evolved (was trained) for next-token prediction. But the computational structures it developed — attention as content-addressing, MLP as nonlinear feature transformation, residual connections as information highways — happen to be useful for tasks that have nothing to do with language.

**Why this is different from "compression = computation"**: Compression implies INTENTIONAL generality (the model learned general programs). Exaptation implies ACCIDENTAL generality (the model learned language-specific structures that happen to be useful elsewhere). The experimental predictions differ:

- If compression: performance on non-language tasks should correlate with how well the model compresses those tasks' data.
- If exaptation: performance should correlate with STRUCTURAL SIMILARITY between the task and language-like operations, regardless of data compressibility.

**Key prediction**: Transfer should work when the task requires operations that are STRUCTURALLY similar to language operations (matching, retrieval, sequential composition, hierarchical grouping) — even if the task domain has nothing to do with language. Transfer should fail when the task requires operations that are structurally UNLIKE anything in language processing — even if the task data is compressible.

**Example**: Protein folding has sequential structure (amino acid chains) and involves matching/retrieval (hydrogen bond patterns). Exaptation predicts frozen Gemma geometry might help — not because it "understands" proteins, but because the computational operations are structurally similar to parsing sentences.

**Distinctive experiment**:
1. Create a taxonomy of computational operations: {sequential scan, content-match, hierarchical grouping, spatial rotation, continuous optimization, parallel reduction, ...}
2. For each operation, design a minimal task that isolates it.
3. Run frozen Gemma on each. Map which operations transfer and which don't.
4. Cross-reference with which operations appear in language processing (via existing mech interp work).
5. Prediction: transfer succeeds exactly for operations that language processing uses, fails for operations it doesn't. This is the exaptation signature — the geometry is useful for non-language tasks only insofar as those tasks borrow language's computational operations.

**Literature**: Gould & Vrba 1982, Gould 2002 (The Structure of Evolutionary Theory), Buss et al. 1998 (Adaptations, Exaptations, and Spandrels).

---

## Part III: Mathematics / Physics Angles

### 8. Dynamical Systems — Attractors as Computations

**Tradition**: Nonlinear dynamics / chaos theory (Strogatz 1994, Sussillo & Barak 2013)

**Core idea**: Any deterministic iterated map x_{n+1} = f(x_n) defines a dynamical system with fixed points, limit cycles, strange attractors, and basins of attraction. The GEOMETRY of the attractor landscape determines what computations the system can perform.

**Application**: The frozen Gemma forward pass through L24-29 is a discrete dynamical system: h_{l+1} = Layer_l(h_l). Six iterations. The frozen weights define f. Different inputs are different initial conditions. The output is determined by where the trajectory lands after 6 steps.

**Key concepts**:
- **Basin of attraction**: set of initial conditions that converge to the same attractor. For us: set of inputs that produce functionally equivalent representations.
- **Attractor dimension**: complexity of the attractor. Low-dimensional attractors (fixed points, limit cycles) = simple computation. High-dimensional (strange) attractors = complex computation.
- **Transient dynamics**: behavior BEFORE reaching the attractor. In a 6-layer system, the trajectories may be entirely transient (never reaching an attractor). The transient dynamics themselves can carry computation — this is the "echo state" property from reservoir computing.
- **Bifurcation**: qualitative change in attractor structure as a parameter varies. Depth acts as a parameter — more layers = more iterations = possible bifurcations. The mid-depth "sweet spot" may correspond to a depth just BEFORE a bifurcation, where the dynamics are maximally complex.

**Key prediction**: The number of distinct computations the frozen geometry can support is bounded by the number of distinct attractor basins (or distinct transient trajectories). This is a CAPACITY measure independent of any specific task.

**Distinctive experiment**:
1. Characterize the dynamical system defined by frozen Gemma L24-29:
   - Sample random inputs in the correct dimension/distribution
   - Forward through the 6 layers, recording trajectory h_24, h_25, ..., h_29
   - Estimate the Jacobian at each layer via finite differences
   - Compute Lyapunov exponents from the Jacobian product
2. Compare to random-init Gemma (A2) and identity (A1) dynamical systems.
3. Prediction: pretrained Gemma has Lyapunov exponent near zero (edge of chaos, max capacity). Random Gemma has strongly negative exponent (contractive, low capacity). Identity has exponent exactly zero (neutral, no computation).
4. If confirmed: the computational capacity of the geometry is determined by its dynamical regime, and pretraining navigates to the critical regime.

**Deeper analysis**: Compute the effective dimension of the trajectory manifold (the set of all possible 6-step trajectories). If this dimension is much larger for pretrained vs. random, pretrained geometry spans a richer trajectory space — more diverse computations are possible.

**Literature**: Strogatz 1994, Sussillo & Barak 2013, Maheswaranathan et al. 2019, Vogt, Descoins & Bhatt 2022, Engelken et al. 2023 (Lyapunov exponents in deep networks).

---

### 9. Topology — Is Geometry Even the Right Invariant?

**Tradition**: Algebraic topology / Topological Data Analysis (Carlsson 2009)

**Core idea**: Geometry measures distances, angles, curvatures — properties that change under continuous deformation. Topology measures INVARIANTS: connected components (H0), loops (H1), voids (H2), higher-dimensional holes. These are robust to deformation, noise, and reparameterization.

**The question**: When we say "LLM geometry transfers," do we mean the METRIC properties transfer, or the TOPOLOGICAL properties? These are different claims with different implications.

**If it's metric (geometry)**: Specific distances and angles in representation space matter. Small perturbations to the weights could destroy transfer. The geometry is fragile.

**If it's topological**: The shape of the representation manifold — its holes, connected components, and higher-dimensional structure — is what matters. The geometry is ROBUST to perturbations that don't change topology. This would explain why the geometry survives being sliced out of a 60-layer model and frozen.

**Key prediction from the topological view**:
- Row-shuffle (permuting weight directions) changes BOTH geometry AND topology of the representation manifold → should destroy transfer. Matches our data.
- Layer-shuffle (permuting composition order) changes geometry but may PARTIALLY preserve topology (each layer's topological contribution is preserved, just reordered) → should partially preserve transfer. Matches our data (layer_shuffle degrades less than row_shuffle).
- Adding noise to weights (continuous perturbation) should preserve topology but change geometry → should partially preserve transfer. TESTABLE and not yet tested.

**Distinctive experiment**:
1. Compute persistent homology (Betti numbers, persistence diagrams) of the L24-29 representation manifold for pretrained, random-init, row-shuffled, and layer-shuffled variants.
2. Correlate topological similarity (measured by bottleneck distance between persistence diagrams) with task transfer performance.
3. Prediction: topological similarity predicts transfer better than geometric similarity (CKA, cosine similarity, etc.).
4. If confirmed: the relevant structure is topological, and we should be measuring Betti numbers instead of singular values.

**Practical implication for geometry selection**: If topology is the right invariant, then the "optimal geometry" question becomes "what topological structure is needed?" — a much more discrete, tractable question than optimizing over continuous geometric properties.

**Literature**: Carlsson 2009, Naitzat, Zhitnikov & Lim 2020, Gebhart, Schrater & Hylton 2019, Rieck et al. 2019, Moor et al. 2020 (topological autoencoders), Watanabe & Yamana 2022 (TDA for neural network analysis).

---

### 10. Information Geometry — The Natural Metric on Model Space

**Tradition**: Differential geometry of statistics (Amari 1998, Amari & Nagaoka 2000)

**Core idea**: The space of probability distributions has a natural Riemannian metric — the Fisher information metric. This metric defines the "natural gradient" (Amari 1998) and determines how quickly a model can learn in different directions in parameter space.

**Application**: Instead of analyzing the REPRESENTATION space (what the model computes), analyze the MODEL space (the manifold of possible models defined by varying the frozen weights). The Fisher information metric on this space tells us:
- Which weight directions are "informative" (high Fisher information = small perturbation → big change in output distribution)
- Which are "degenerate" (low Fisher information = perturbation doesn't matter)
- The effective dimensionality of the model (how many non-degenerate directions exist)

**The hypothesis**: Pretrained LLM weights sit at a point in model space where the Fisher information has specific structure: many degenerate directions (the model is over-parameterized), a few highly informative directions (the "active subspace"), and specific curvature properties. The INFORMATIVE directions encode the computational primitives. The degenerate directions are noise.

**Key prediction**: The number of informative directions (eigenvalues of the Fisher matrix above some threshold) gives the TRUE dimensionality of the computation the model performs. If this number is much smaller than 31B (which it certainly is), then the "31B parameters" is misleading — the actual computational content lives in a much smaller subspace.

**Connection to learnable geometry selection**: The Fisher information eigenvectors ARE the optimal directions to select. Instead of layer-mixing or head-selection, project the frozen weights onto the top-k Fisher eigenvectors. This is the information-theoretically optimal geometry extraction.

**Distinctive experiment**:
1. Estimate the Fisher information matrix of the frozen Gemma slice (use empirical Fisher via gradient outer products on sampled data).
2. Eigendecompose. Count eigenvalues above threshold.
3. This gives the "effective computational dimension" of the frozen geometry.
4. Compare: does this dimension predict transfer capacity better than nominal parameter count or layer count?

**Practical limitation**: The Fisher matrix for a 31B model is intractable. But for a 6-layer frozen slice with ~3B parameters, block-diagonal approximations or low-rank estimates may be feasible.

**Literature**: Amari 1998, Amari & Nagaoka 2000, Martens 2020 (natural gradient survey), Kunstner et al. 2019 (limitations of Fisher), Karakida et al. 2019 (Fisher in deep networks).

---

### 11. Random Matrix Theory — Spectral Signatures of Learned Computation

**Tradition**: Mathematical physics / statistics (Marchenko & Pastur 1967, Pennington & Worah 2017)

**Core idea**: The eigenvalue distribution of a random matrix follows the Marchenko-Pastur law. Deviations from this law in trained network weight matrices indicate LEARNED structure — eigenvalues that stick out beyond the MP bulk are "signal," the bulk is "noise."

**Application**: Analyze the weight matrices of frozen Gemma L24-29. For each layer, decompose Q, K, V, O, MLP matrices. Compare their spectral distributions to the MP law.

**Key predictions**:
- **Large outlier eigenvalues** (beyond MP edge) = learned computational primitives. The number and magnitude of outliers indicates how many distinct computations the layer performs.
- **Bulk spectrum shape** = randomness structure. If the bulk matches MP, most of the parameters are "random-like" and only the outliers carry information. This is consistent with over-parameterization.
- **Cross-layer spectral evolution**: if eigenvalue structure changes dramatically across layers, each layer performs distinct computations. If it's stable, layers are redundant. This predicts whether depth matters.

**Connection to our findings**:
- Row-shuffle destroys the eigenvector structure (the directions associated with outlier eigenvalues) → kills transfer.
- Layer-shuffle preserves each layer's eigenvalues but reorders the eigenvectors' composition → partially kills transfer.
- The "1-2 slots used" NTM finding: the NTM's effective rank is 1-2, consistent with the task requiring only 1-2 computational primitives from the geometry.

**Distinctive experiment**:
1. SVD each weight matrix (Q, K, V, O, up_proj, down_proj, gate_proj) in the frozen L24-29 slice.
2. Compare spectral distribution to MP law. Count outlier eigenvalues.
3. For each outlier, examine its eigenvector: what input patterns activate it? This identifies specific computational primitives without assuming interpretability.
4. Correlate: do tasks that use more outlier directions perform better? Is task difficulty related to the number of outlier directions needed?

**Literature**: Marchenko & Pastur 1967, Martin & Mahoney 2019 (heavy-tailed self-regularization), Pennington & Worah 2017, Yang & Hu 2021 (tensor programs), Papyan et al. 2020 (spectral analysis of deep networks).

---

### 12. Category Theory — Compositionality Without Interpretation

**Tradition**: Pure mathematics / applied category theory (Fong & Spivak 2019, Gavranovic et al. 2024)

**Core idea**: Category theory describes composition abstractly — without requiring interpretation of what's being composed. Objects and morphisms, functors and natural transformations. Applied to neural networks: each layer is a morphism, composition is the forward pass, and the question "does geometry transfer?" becomes "is there a functor from the category of tasks to the category of layer compositions?"

**Why this matters**: Every other approach in this document tries to MEASURE something about the geometry (eigenvalues, Lyapunov exponents, Betti numbers, etc.). Category theory asks a structural question: does the WAY tasks compose match the way layers compose? If yes, the geometry naturally supports task transfer. If no, transfer requires "unnatural" mappings.

**The hypothesis**: Pretrained LLM layers form a category where morphisms are differentiable maps. This category has specific compositional structure (residual connections create a specific kind of composition — skip connections make it a "freely generated" category with additional structure). If the category of tasks has the same compositional structure, transfer is guaranteed by functoriality.

**Key prediction**: Transfer should work for tasks that decompose into sub-tasks in a way that matches the layer-wise decomposition of the frozen geometry. Tasks that require a DIFFERENT compositional structure (e.g., tasks that need non-sequential composition, or tasks where sub-tasks interact in ways that residual connections can't express) should fail.

**Distinctive experiment (conceptual)**:
1. Decompose each test task into its minimal sub-operations (copy = {read, store, recall, emit}; assoc_recall = {encode_pairs, match_query, retrieve_value}).
2. Attempt to map each sub-operation to a specific layer or sub-layer in the frozen geometry.
3. If such a mapping exists AND the composition order matches, predict transfer succeeds.
4. If no consistent mapping exists, predict transfer fails.
5. This is a STRUCTURAL prediction, not a statistical one.

**Practical limitation**: Category theory gives existence proofs, not algorithms. The experiment above is more of a analysis framework than a runnable benchmark.

**Literature**: Fong & Spivak 2019 (Seven Sketches in Compositionality), Gavranovic et al. 2024 (Category Theory for Autonomous and Networked Dynamical Systems), Shiebler, Gavranovic & Wilson 2021 (Category Theory in Machine Learning).

---

## Part IV: Cognitive Science / Philosophy Angles

### 13. Analogical Reasoning — Structure Mapping Theory

**Tradition**: Cognitive science (Gentner 1983, Gentner & Markman 1997)

**Core idea**: Humans reason by analogy: mapping RELATIONAL STRUCTURE from a source domain to a target domain, while ignoring surface features. "Atom is like solar system" works because both share the relational structure {central body, orbiting bodies, attractive force} — not because atoms look like solar systems.

**Application**: When frozen Gemma geometry transfers from language to algorithmic tasks, it may be performing analogical transfer — mapping relational structures learned from language (subject-verb-object, modifier-head, antecedent-pronoun) to analogous structures in the task domain (input-delimiter-output, key-value, query-match).

**Key prediction**: Transfer should work when there's a valid STRUCTURAL ANALOGY between the task and language processing. The analogy doesn't need to be semantic — it's about the pattern of relationships, not the content.

**Examples of structural analogies**:
- Copy task ↔ quotation in language (reproduce a string verbatim)
- Associative recall ↔ coreference resolution (match a key to its value)
- Sorting ↔ linearization of hierarchical structure (impose order on unordered items)
- Graph traversal ↔ syntactic parsing (follow edges in a structured representation)

**Distinctive experiment**:
1. For each candidate task, explicitly define the relational structure (as a labeled graph of relations between variables).
2. Define the relational structure of a corresponding language task.
3. Compute structural similarity (graph edit distance, subgraph isomorphism) between the two.
4. Predict: transfer performance correlates with structural similarity, not domain similarity.

**Literature**: Gentner 1983, Gentner & Markman 1997, Holyoak & Thagard 1995, Webb et al. 2023 (emergent analogical reasoning in LLMs).

---

### 14. Embodied Cognition — Does Computation Require Grounding?

**Tradition**: Philosophy of mind / cognitive science (Lakoff & Johnson 1980, Harnad 1990, Barsalou 1999)

**Core idea**: The "symbol grounding problem" (Harnad 1990): symbols only have meaning when grounded in sensorimotor experience. Language-only models manipulate ungrounded symbols — they process text about the world without experiencing the world. Embodied cognition argues that understanding requires grounding; disembodied systems are fundamentally limited.

**What this predicts for our question**: **Pessimistic for full generality**. If computation requires grounding, then LLM geometry can only compute on tasks that are ALREADY linguistic in nature (or that can be fully described by text). Tasks that require genuine spatial understanding, physical intuition, or sensorimotor reasoning should fail — not because the geometry lacks capacity, but because it lacks GROUNDING in those domains.

**The counter-argument from our data**: A7 solves copy and assoc_recall — tasks that are "about" binary sequences, not language. The model has no sensorimotor experience of binary sequences. It processes them through geometry learned from language. If grounding were necessary, this shouldn't work.

**Possible resolution**: Maybe the tasks we've tested are simple enough to not require grounding — they're purely syntactic. More semantically complex tasks (physical reasoning, causal reasoning about the real world) might hit the grounding wall.

**Distinctive experiment**: This predicts a specific category of tasks that should FAIL:
1. Physical reasoning: predict trajectory of a projectile, predict balance of a lever
2. Causal reasoning: predict effect of interventions in a causal graph
3. Spatial reasoning: mental rotation, navigation
If frozen Gemma fails on these but succeeds on syntactic tasks, the grounding hypothesis is supported.

**Literature**: Harnad 1990, Lakoff & Johnson 1980, Barsalou 1999, Bisk et al. 2020 (Experience Grounds Language).

---

## Part V: The Master Map

### All angles organized by what they predict

| # | Angle | Tradition | Transfer prediction | Boundary predicted at | Distinctive measurement |
|---|---|---|---|---|---|
| 1 | Reservoir computing | Engineering | Works if substrate is critical | Edge of chaos | Lyapunov exponents |
| 2 | Algorithmic info theory | CS theory | Works for low-K tasks | Kolmogorov complexity threshold | Performance vs. program length |
| 3 | Compressed sensing | Applied math | Works if structured projection | Discrimination ratio drops | Inter/intra-class distance ratio |
| 4 | Program synthesis | PL/AI | Works if operation in library | Library coverage boundary | Head usage matrix across tasks |
| 5 | Universal cortical algorithm | Neuroscience | Works for sequential tasks | Sequential vs. non-sequential | Performance vs. temporal structure |
| 6 | Genome as frozen geometry | Dev biology | Works, with differentiation tree | Cluster boundaries in task space | Transfer matrix clustering |
| 7 | Exaptation | Evolutionary biology | Works for structurally similar ops | Structural analogy boundary | Operation taxonomy mapping |
| 8 | Dynamical systems | Math/physics | Works if rich attractor landscape | Attractor dimension limit | Trajectory manifold dimension |
| 9 | Topology | Math | Works if topology matches | Topological mismatch | Persistent homology comparison |
| 10 | Information geometry | Math/stats | Works along informative directions | Fisher eigenvalue threshold | Effective computational dimension |
| 11 | Random matrix theory | Math/physics | Works using outlier eigenvalues | Number of outlier modes | MP law deviation analysis |
| 12 | Category theory | Pure math | Works if compositional match | Compositional mismatch | Sub-operation mapping |
| 13 | Analogical reasoning | Cognitive science | Works if structural analogy exists | Structural similarity threshold | Relation graph edit distance |
| 14 | Embodied cognition | Philosophy | FAILS for ungrounded tasks | Grounding boundary | Physical/causal/spatial tasks |

### The meta-insight

Every angle predicts a DIFFERENT boundary where transfer should fail. The boundaries are not the same:

- AIT says: Kolmogorov complexity of the task
- Reservoir theory says: dynamical regime of the substrate
- Neuroscience says: temporal structure of the task
- Embodied cognition says: grounding requirements of the task
- Topology says: topological match between representation and task manifold
- Exaptation says: structural similarity to language operations
- Dev biology says: position in the differentiation tree

**These are independent predictions.** They can all be tested. The TRUE boundary of LLM geometry's generality will show up as a line that SOME of these frameworks predict and others don't. Whichever framework predicts the boundary most accurately is the correct theory.

**This is how we turn philosophical speculation into science**: derive distinguishable predictions, test them, and see which framework wins.

---

## Next Steps

1. **Priority-rank the distinctive experiments** by information value and feasibility.
2. **Design the task battery**: tasks that span the predicted boundaries (varying Kolmogorov complexity, temporal structure, grounding requirements, etc.)
3. **Run the cheapest high-info experiments first**: Lyapunov exponents and spectral analysis require only forward passes through the frozen slice (no training). These characterize the substrate before testing any task.
4. **Connect to the learnable geometry selection program**: each angle suggests a different OBJECTIVE for what the selection should optimize. Fisher information says: select informative directions. Topology says: preserve Betti numbers. Dynamical systems says: maintain criticality.

---

## Papers Cited (by angle)

**Reservoir computing**: Jaeger 2001; Maass, Natschlager & Markram 2002; Verstraeten, Schrauwen & Stroobandt 2007; Lukoševičius & Jaeger 2009; Gallicchio & Micheli 2017; Tanaka et al. 2019

**Algorithmic information theory**: Solomonoff 1964; Kolmogorov 1965; Li & Vitanyi 1997; Hutter 2005; Schmidhuber 2009; Deletang et al. 2023

**Compressed sensing**: Johnson & Lindenstrauss 1984; Candes, Romberg & Tao 2006; Donoho 2006; Baraniuk 2007; Dasgupta & Gupta 2003

**Program synthesis**: Ellis et al. 2021 (DreamCoder); Devlin et al. 2017; Wong et al. 2021; Hewitt et al. 2020

**Neuroscience**: Mountcastle 1978; Sur, Angelucci & Sharma 2000; Hawkins & Blakeslee 2004; Hawkins 2021; Sadato et al. 1996; Yamins & DiCarlo 2016

**Developmental biology**: Waddington 1957; Kauffman 1993; Takahashi & Yamanaka 2006; Moris, Pina & Arias 2016; Schiebinger et al. 2019

**Evolutionary biology**: Gould & Vrba 1982; Gould 2002; Buss et al. 1998

**Dynamical systems**: Strogatz 1994; Sussillo & Barak 2013; Maheswaranathan et al. 2019; Engelken et al. 2023

**Topology**: Carlsson 2009; Naitzat, Zhitnikov & Lim 2020; Gebhart, Schrater & Hylton 2019; Rieck et al. 2019; Moor et al. 2020

**Information geometry**: Amari 1998; Amari & Nagaoka 2000; Martens 2020; Karakida et al. 2019

**Random matrix theory**: Marchenko & Pastur 1967; Martin & Mahoney 2019; Pennington & Worah 2017; Yang & Hu 2021; Papyan et al. 2020

**Category theory**: Fong & Spivak 2019; Gavranovic et al. 2024; Shiebler, Gavranovic & Wilson 2021

**Analogical reasoning**: Gentner 1983; Gentner & Markman 1997; Holyoak & Thagard 1995; Webb et al. 2023

**Embodied cognition**: Harnad 1990; Lakoff & Johnson 1980; Barsalou 1999; Bisk et al. 2020
