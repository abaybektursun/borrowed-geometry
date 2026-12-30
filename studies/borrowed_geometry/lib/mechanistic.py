"""Mechanistic interpretability probes and causal head ablations for Experiment 2.

Tests Causal Cross-Domain Circuit Identity ("Platonic Computation"): whether frozen
LLM induction and previous-token heads identified purely on English text causally
execute non-language binary associative recall through linear adapters.
"""
from __future__ import annotations

import gc
import inspect
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from .backbones import (
    FrozenHFSlice,
    _SafetensorsCheckpoint,
    _build_4d_causal_mask,
    _extract_slice_config_meta,
    _get_base_backbone,
    _get_decoder_layers,
    _get_layer_attention,
    _load_embed_tokens,
    _load_single_layer,
    _resolve_text_model_classes,
)
from .tasks import TaskBatch
from .transfer import derive_seed

# 64 diverse embedded English passages (>= 75 words each -> cleanly >= 50 BPE tokens).
ENGLISH_PASSAGES: list[str] = [
    # Prose, history, & essays (12)
    "The Mediterranean trade networks of the late Bronze Age depended on tin carried from distant mountain valleys and copper smelted on dry island hills. Merchants sealed clay tablets with carved cylinder stones before loading heavy amphorae of olive oil, pine resin, and dyed wool onto sturdy wooden hulls bound for coastal harbors. When palace cities later collapsed within a single turbulent generation, scribes stopped recording warehouse inventories and entire writing systems vanished from daily commerce across the eastern basin for centuries.",
    "Early mapmakers filled uncharted oceans with compass roses, rhumb lines, and imagined sea monsters because empty parchment felt like an uncomfortable admission of ignorance. As marine chronometers grew accurate enough to measure longitude reliably at sea, national hydrographic offices replaced mythic coastlines with depth soundings, tidal currents, and magnetic declination contours. What began as a decorative symbol of imperial reach gradually became an austere instrument of shared navigational safety across busy international shipping lanes.",
    "Public libraries reshaped urban literacy by turning rare bound volumes into enduring civic infrastructure open to anyone willing to cross a quiet stone threshold. Architects designed tall reading rooms with north-facing clerestory windows so diffuse natural light could fall evenly across oak tables without fading delicate ink or warming fragile bookbinding glue. Over decades, wooden catalog drawers gave way to searchable electronic terminals, yet the essential promise of unhurried inquiry inside a shared room remained completely unchanged.",
    "During the nineteenth century, botanical collectors shipped living ferns, spices, and rare orchids across oceans inside sealed glass Wardian cases that recycled their own evaporated moisture. Before these miniature portable greenhouses existed, corrosive salt spray and bitter deck winds killed almost every delicate specimen before it ever reached European glasshouses. Once fragile plants survived long sea voyages reliably, colonial agricultural stations began moving tea, rubber, and cinchona trees between continents, altering local economies and landscapes on an unprecedented global scale.",
    "Urban planners long debated whether grand multi-lane boulevards or narrow pedestrian alleys create healthier, more resilient neighborhoods over several generations. Wide avenues move delivery trucks and emergency vehicles swiftly across districts, yet high traffic speeds discourage casual sidewalk conversation and splinter residential blocks into isolated concrete islands. Mixed-use streets with modest setbacks, mature shade trees, and frequent raised crosswalks invite slower travel, letting small independent shops flourish while giving children and older residents safe access to parks, transit stops, and neighborhood clinics.",
    "Printmaking transformed scientific illustration because carved woodblocks and copperplate engravings allowed hundreds of distant readers to inspect the exact same anatomical drawing simultaneously. Earlier handwritten manuscripts drifted inevitably with every copied generation as tired scribes simplified unfamiliar blood vessels, delicate botanical stamens, or intricate astronomical diagrams. Reliable mechanical reproduction turned visual evidence into a cumulative shared archive where naturalists separated by national borders could argue over identical plates, correct subtle observational mistakes, and refine biological taxonomies together.",
    "Acoustic designers treat a symphony concert hall as a vast wooden musical instrument whose walls, balconies, and suspended ceiling canopies shape every note long after the bowed string stops vibrating. If lateral reflections arrive too slowly, rapid orchestral passages blur into muddy echoes; if heavily upholstered seats absorb too much mid-frequency energy, strings sound thin and brittle. Careful geometric balance between early lateral reflections and warm reverberant decay lets quiet solo phrases carry clearly to the farthest upper gallery.",
    "Coastal salt marshes once looked like wasted, insect-ridden mudflats to developers eager to drain tidal wetlands for farmland, highways, or commercial port expansion. Field ecologists later demonstrated that dense cordgrass roots trap suspended river sediment, buffer destructive storm surges during autumn hurricanes, and shelter juvenile fish from open-water predators. Restoring breached earthen dikes and winding tidal channels has become one of the most cost-effective strategies for protecting low-lying coastal towns while storing atmospheric carbon steadily in waterlogged peat beneath the reeds.",
    "Mechanical watchmaking matured through centuries of relentless battles against pivot friction, seasonal thermal expansion, and gravity pulling unevenly on delicate coiled hairsprings. Master artisans pierced thin brass plates with synthetic ruby jewel bearings to reduce wear on fast-spinning shafts and engineered compensated bimetallic balance wheels so pocket watches stayed accurate inside both winter coats and summer heat. Even after inexpensive quartz crystals surpassed mechanical precision, the miniature gear train remained an enduring benchmark of patient handcraft and geometric discipline.",
    "Field linguists studying endangered island languages often discover intricate spatial vocabularies tied directly to prevailing trade winds, steep mountain slopes, and coastal coral reefs rather than relative left and right. Fluent speakers track their bearings automatically during ordinary conversation, orienting casual hand gestures toward true cardinal directions even inside windowless concrete rooms. Recording oral histories, traditional navigation songs, and everyday dialogues alongside community elders preserves not merely lists of rare words, but distinct conceptual frameworks for perceiving landscape, memory, and kinship.",
    "Bridge engineering shifted dramatically once cast iron, riveted trusses, and high-tensile steel cables allowed clear spans far wider than stone masonry arches could ever support safely. Designers learned painfully that static dead weight was only half of the structural problem; rhythmic marching footsteps, heavy steam locomotives, and steady crosswinds could excite resonant oscillations capable of twisting solid bridge decks completely apart. Scale wind-tunnel testing, aerodynamic deck fairings, and tuned mass dampers now tame invisible gusts long before crews pour concrete piers.",
    "Documentary photographers often wait patiently for hours in ordinary kitchens, rural bus depots, and noisy factory yards for a single unguarded posture that summarizes an entire social shift. Harsh flashbulbs and carefully staged smiles rarely survive rigorous historical scrutiny, whereas quiet unposed frames showing worn hand tools, faded painted signs, and weathered hands accumulate unexpected meaning with every passing decade. Thoughtful visual archives preserve uncut contact sheets alongside exhibition prints so future historians can trace exactly how the observer framed reality.",
    # Code & software engineering (10)
    "def merge_intervals(spans): spans = sorted(spans, key=lambda pair: (pair[0], pair[1])); merged = []; [merged.append(list(s)) if (not merged or s[0] > merged[-1][1]) else merged[-1].__setitem__(1, max(merged[-1][1], s[1])) for s in spans]; return merged. When implementing interval coalescing inside production bytecode compilers and time-series parsers, sorting once in O(n log n) time eliminates quadratic comparisons, guarantees strictly deterministic output ordering across overlapping coordinate ranges, and simplifies downstream binary searches over disjoint sorted index segments without extra heap allocations.",
    "class RingBuffer: def __init__(self, cap): self.buf = [None] * cap; self.head = 0; self.size = 0. Pushing a fresh item writes into slot (head + size) modulo cap while incrementing size until full capacity is reached, after which oldest entries are overwritten cleanly without allocating new backing arrays. Fixed-capacity circular queues eliminate unpredictable garbage-collection spikes in real-time telemetry collectors, low-latency audio synthesis pipelines, and kernel network packet drivers where bounded tail latency matters far more than unbounded dynamic buffering.",
    "Writing reliable concurrent software requires cleanly separating immutable configuration snapshots from shared mutable state guarded by narrow, well-documented critical sections. Whenever two background worker threads acquire multiple mutex locks in inconsistent order, rare operating-system scheduling interleavings eventually trigger silent production deadlocks right under peak customer traffic. Enforcing a strict global lock hierarchy, preferring bounded lock-free message queues, and running deterministic concurrency stress tests with randomized thread yields exposes subtle memory-ordering race conditions long before a software release reaches paying customers.",
    "Relational database query optimizers translate declarative SQL statements into executable physical trees of sequential scans, partitioned hash joins, and B-tree index lookups guided by column histograms and selectivity estimates. When stale table statistics underestimate intermediate row counts by two orders of magnitude, the cost planner may pick a naive nested-loop join that stalls an entire production cluster for twenty minutes. Inspecting actual versus estimated row counts inside runtime execution plans remains the fastest diagnostic tool for sudden query latency regressions.",
    "Static type checkers catch entire families of subtle integration errors before a single unit test even runs by verifying data contracts strictly across module boundaries. Explicit algebraic sum types force downstream callers to handle missing configuration fields, network read timeouts, and malformed JSON payloads deliberately instead of letting null pointers propagate silently across five layers of helper functions. Combined with automated property-based fuzz testing, strict compile-time interfaces shrink painful debugging time dramatically during large multi-team architecture refactors.",
    "Modern garbage collectors continuously trade throughput, resident memory overhead, and stop-the-world pause duration depending on whether allocated objects die young or linger in caches for hours. Generational collectors exploit the empirical observation that most temporary heap allocations become unreachable within milliseconds, scanning compact nursery regions rapidly while compacting long-lived tenured arenas incrementally in background threads. Profiling memory allocation hot spots often reveals that reusing a single preallocated scratch buffer saves far more CPU cycles than micro-optimizing inner arithmetic loops.",
    "Continuous integration pipelines lose engineering trust rapidly when flaky end-to-end tests fail intermittently due to colliding localhost ports, tight wall-clock timeouts, or unseeded pseudorandom generators. Treating every non-deterministic test failure as a real software defect forces teams to isolate ephemeral test databases, inject deterministic virtual clocks, and replace arbitrary sleep delays with explicit service readiness probes. Once an automated verification suite runs cleanly without retries and finishes within minutes, engineers ship smaller, safer incremental changes with dramatically greater confidence.",
    "Version control commit histories serve as useful institutional memory only when engineers explain why a subtle runtime constraint exists rather than merely restating the line-by-line diff. Six months after an emergency holiday outage, nobody remembers why an HTTP retry loop caps exponential backoff at twelve seconds or why a Redis cache key embeds an explicit schema version prefix. Clear explanatory commit messages and minimal focused patches make automated git bisect sessions straightforward even inside monorepositories shared by thousands of active contributors.",
    "Memory-mapped columnar files allow analytical query engines to scan multi-gigabyte event tables without copying data pages repeatedly between operating-system kernel buffers and user-space heap arrays. By storing numerical attributes contiguously with lightweight dictionary encoding and bit-packed validity headers, vectorized SIMD instructions can evaluate predicate filters over millions of rows per second while touching only the referenced columns. Careful alignment to sixty-four-byte processor cache lines prevents expensive split loads and keeps hardware memory prefetchers streaming blocks smoothly from NVMe disks.",
    "Graceful shutdown signal handlers protect distributed backend services from corrupting in-flight database transactions during routine rolling deployments and sudden cloud spot-instance preemptions. Upon receiving a Unix termination signal, a well-behaved worker stops accepting fresh TCP connections, drains active request sockets within a strict bounded deadline, flushes buffered observability metrics, and releases distributed coordination leases cleanly. Exercising shutdown paths regularly under realistic synthetic traffic prevents split-brain recovery bugs, orphaned locks, and duplicate customer billing charges during ordinary infrastructure maintenance.",
    # Science: physics, biology, chemistry, neuroscience (12)
    "Mitochondria generate cellular adenosine triphosphate by pumping protons steadily across a deeply folded inner membrane to maintain an electrochemical gradient that spins rotary ATP synthase complexes. Because these essential organelles still retain their own circular DNA genomes and bacterial-style ribosomes, evolutionary biologists trace their origin to ancient symbiotic prokaryotes engulfed by early eukaryotic hosts over a billion years ago. Even subtle point mutations in mitochondrial respiratory enzymes can severely impair high-energy tissues including retina, cardiac muscle, and peripheral sensory nerves.",
    "Plate tectonics explains why the deepest ocean trenches, curved volcanic island arcs, and devastating megathrust earthquakes cluster tightly along narrow subduction belts encircling the Pacific basin. Dense oceanic basalt cools and thickens as it spreads steadily away from mid-ocean volcanic ridges until gravity pulls the heavy lithosphere slab downward beneath more buoyant continental crust. As subducted ocean rock descends into the hotter mantle, released water lowers the melting point of overlying silicate minerals, feeding buoyant magma chambers that build steep stratovolcanoes.",
    "Superconductors expel weak external magnetic fields completely below a material-specific critical transition temperature through the Meissner effect, allowing persistent electrical currents to circulate around closed rings without measurable ohmic decay. In conventional metallic alloys, quantized crystal lattice vibrations couple pairs of conduction electrons with opposite spins and momenta into coherent Cooper pairs that resist ordinary scattering off atomic impurities. Applied physicists harness high-field superconducting wire coils inside clinical magnetic resonance scanners, high-energy particle accelerators, and experimental magnetic-confinement fusion tokamaks.",
    "Photosynthetic organisms harvest solar photons efficiently using dense antenna complexes of chlorophyll and carotenoid pigments arranged with nanometer geometric precision inside folded thylakoid membranes. Absorbed electronic excitation energy hops rapidly toward photochemical reaction centers where ultrafast charge separation splits liquid water molecules into molecular oxygen gas, free protons, and energized electrons. Downstream carbon fixation enzymes inside the stroma then assemble atmospheric carbon dioxide into three-carbon sugar precursors, powering terrestrial food webs across forests, grasslands, and sunlit surface waters of the open ocean.",
    "Mammalian cortical circuits constantly balance rapid excitatory glutamate transmission against precisely timed inhibitory GABAergic interneurons to prevent runaway synchronous electrical oscillations across neighboring columns. Fast-spiking parvalbumin basket cells wrap directly around pyramidal neuron cell bodies, clamping action-potential timing within narrow millisecond windows that generate coherent gamma rhythms during focused sensory attention. When early developmental mutations weaken inhibitory synaptic receptors or alter voltage-gated ion-channel kinetics, local neural networks become vulnerable to chronic hyperexcitability, sensory gating deficits, and recurring focal epileptic seizures.",
    "Heterogeneous catalysts accelerate sluggish chemical reactions by stabilizing high-energy transition states along alternative surface mechanistic pathways without altering the overall thermodynamic equilibrium between reactants and final products. Industrial Haber-Bosch ammonia synthesis relies on potassium-promoted iron surfaces under elevated temperature and pressure to cleave the remarkably stubborn triple bond of atmospheric nitrogen molecules. Inside living cells, intricately folded protein enzymes achieve comparable catalytic rate enhancements at mild ambient temperature by positioning polar amino-acid residues and transition-metal cofactors around bound substrates.",
    "Global seismologists map Earth's inaccessible deep interior by timing compressional pressure waves and transverse shear waves refracted through rocky mantle silicates and reflected sharply off the liquid outer core. Because transverse shear waves cannot propagate through low-viscosity fluids, a broad seismic shadow zone on the opposite side of the planet reveals the exact outer radius of molten iron-nickel alloys thousands of kilometers beneath our feet. Dense continental seismometer arrays now image ancient cold subducted tectonic slabs sinking slowly toward the core-mantle boundary.",
    "Vertebrate adaptive immunity relies on randomized somatic DNA recombination inside developing bone-marrow lymphocytes to generate billions of distinct antigen receptor shapes from a compact library of inherited gene segments. When an unfamiliar pathogen breaches mucosal epithelial barriers, sentinel dendritic cells transport digested peptide fragments into nearby lymph nodes, activating rare helper T and B cells whose surface receptors bind tightly. Rapid clonal expansion and somatic affinity maturation then sharpen antibody specificity dramatically while leaving behind long-lived memory cells ready for swift secondary responses.",
    "Atmospheric aerosol particles exert a complex net cooling influence on Earth's radiative budget both by scattering incoming solar radiation directly back toward space and by seeding brighter, longer-lived marine stratocumulus clouds. Microscopic sulfate droplets emitted by explosive volcanic eruptions or marine shipping exhaust provide abundant cloud condensation nuclei that divide available water vapor into smaller, more reflective liquid droplets. Quantifying subtle aerosol-cloud microphysical interactions across remote southern oceans remains one of the largest persistent sources of uncertainty in multi-decade global climate projections.",
    "Polymer chemists engineer macroscopic mechanical toughness by precisely controlling molecular chain length, side-group branching architecture, and semicrystalline packing between adjacent hydrocarbon polymer strands. Linear high-density polyethylene crystallizes tightly into stiff, impact-resistant sheets well suited for pressurized underground water pipes, whereas lightly crosslinked silicone elastomers stretch several times their resting length before snapping back cleanly through entropic chain elasticity. Incorporating dynamic reversible hydrogen and disulfide bonds now enables self-healing protective coatings that repair microscopic surface scratches automatically when warmed gently by afternoon sunlight.",
    "Exoplanet astronomers discover distant worlds orbiting faint main-sequence stars by measuring tiny periodic dips in starlight during planetary transits alongside subtle Doppler wavelength wobbles in stellar absorption lines. Combining photometric transit depth with spectroscopic radial-velocity amplitude yields both planetary radius and bulk density, distinguishing rocky terrestrial super-Earths from puffy sub-Neptunes wrapped in thick primordial hydrogen-helium envelopes. Space-based infrared spectrographs now sample starlight filtered through alien upper atmospheres during transit, searching for water vapor, methane, carbon dioxide, and high-altitude photochemical hazes.",
    "Multispecies bacterial biofilms resist clinical antibiotics and host immune clearance by embedding cooperating microbial communities inside a protective viscoelastic matrix of extracellular polysaccharides, structural proteins, and tangled DNA strands. Metabolically active cells near the nutrient-rich outer rim divide briskly while deeper oxygen-starved dormant layers survive antimicrobial drugs that only target active cell-wall biosynthesis. Diffusible chemical quorum-sensing signals coordinate collective virulence gene expression once local colony density crosses a critical threshold, making chronic catheter and orthopedic implant infections notoriously difficult to eradicate cleanly.",
    # Technical writing, systems, ML, networking (10)
    "Rotary positional embeddings inject relative token offsets directly into transformer self-attention by rotating consecutive pairs of query and key channels through position-dependent planar trigonometric angles. Because the dot product between any two rotated feature vectors depends solely on their integer index difference, unnormalized attention logits naturally represent relative sequence distance without introducing separate learned positional bias tables. Extending context windows far beyond pretraining sequence lengths requires rescaling base rotary frequencies carefully so high-frequency phase components do not alias destructively.",
    "Global content delivery networks deploy reverse proxy edge caches inside hundreds of regional internet exchange points so static images, compiled scripts, and segmented video streams travel only a few dozen kilometers to end users. BGP anycast routing steers incoming client packets automatically toward the nearest healthy edge cluster while rendezvous consistent hashing distributes cache keys uniformly across local storage nodes. Whenever an origin server publishes updated build assets, content-addressed versioned filenames guarantee instant global cache invalidation without stale browser artifacts.",
    "FlashAttention accelerates long-context transformer training and inference by tiling query, key, and value submatrices inside fast on-chip GPU SRAM instead of materializing huge quadratic attention probability matrices in slower high-bandwidth memory. Using an exact online softmax rescaling recurrence, the fused kernel accumulates running row maxima and normalization denominators block by block during a single streaming pass over SRAM. Because backward-pass recomputation transfers dramatically fewer bytes from global memory, deep sequence models run several times faster with exact mathematical equivalence.",
    "Distributed consensus protocols such as Raft maintain strongly consistent replicated state machines across failure-prone commodity servers by electing a single authoritative leader responsible for appending totally ordered log entries. Follower nodes reject vote requests from stale candidates whose local write logs lag behind a strict cluster majority, guaranteeing that committed transactions never vanish silently after transient network partitions heal. Production operators still monitor local disk fsync tail latency closely because sluggish storage hardware on a leader triggers unnecessary election storms.",
    "Mixed-precision training accelerates large neural networks on modern matrix tensor cores by storing forward activations and linear weights in sixteen-bit bfloat16 while maintaining master weights and AdamW optimizer moments in full thirty-two-bit floating point. Keeping layer normalization statistics, residual-stream additions, rotary phase tables, and cross-entropy loss reductions strictly in fp32 prevents subtle numerical underflow when learning rates decay late in cosine schedules. Monitoring per-layer gradient norms continuously catches silent floating-point saturation long before validation metrics diverge catastrophically.",
    "Public-key infrastructure binds cryptographic server identities to registered domain names through hierarchical digital certificate chains signed by trusted root authorities preinstalled inside modern operating systems. During an encrypted TLS handshake, the remote host proves possession of its private signing key while ephemeral elliptic-curve Diffie-Hellman exchanges establish fresh symmetric session keys providing forward secrecy against future compromises. Automated short-lived certificate renewal protocols and public append-only transparency logs have curtailed forged credentials and eliminated countless manual expiration outages across global web services.",
    "Post-training quantization compresses large language models down to four-bit integer weights to relieve memory bandwidth bottlenecks during autoregressive token decoding, where generation throughput depends primarily on streaming parameters from DRAM. Naive uniform round-to-nearest quantization degrades language perplexity severely because a tiny fraction of hidden activation channels exhibit persistent large-magnitude outlier spikes across tokens. Fine-grained group-wise scaling factors, mixed-precision outlier isolation, and calibration-aware second-order Hessian rounding preserve downstream benchmark accuracy remarkably well at roughly one quarter of original memory footprint.",
    "Modern out-of-order superscalar processors hide hundred-cycle main-memory stalls by decoding dozens of machine instructions ahead, renaming architectural registers dynamically to remove false write hazards, and issuing ready micro-operations speculatively across parallel arithmetic execution ports. Sophisticated neural branch predictors steer instruction fetch down probable control-flow paths while hardware reorder buffers commit architectural state strictly in program order whenever a speculative misprediction occurs. Cache-friendly contiguous sequential memory access patterns still yield dramatic real-world speedups by keeping L1 and L2 cache lines saturated.",
    "Modern observability platforms unify structured JSON application logs, high-cardinality distributed request traces, and aggregated time-series metrics so on-call engineers can trace a single failing checkout call across thirty independent microservices. Recording every routine healthy trace indiscriminately quickly overwhelms cluster storage budgets, so tail-based collector pipelines buffer recent spans briefly and retain elevated tail latencies, timeouts, and rare error codes preferentially. Consistent trace identifiers propagated automatically through standard HTTP headers turn opaque distributed production outages into readable causal waterfall diagrams within seconds.",
    "Production vector databases accelerate approximate nearest-neighbor similarity search over hundreds of millions of dense floating-point embeddings by constructing hierarchical navigable small-world proximity graphs or inverted product-quantization index lists. During online query execution, greedy beam traversal hops rapidly across sparse long-range skip links before refining candidate distances inside dense local neighborhoods. Tuning graph out-degree and dynamic search beam width cleanly balances recall accuracy against millisecond query latency, enabling retrieval-augmented pipelines to combine semantic vector similarity with strict relational metadata filters.",
    # Mathematics, probability, & geometry (10)
    "Every real symmetric matrix admits a complete orthonormal eigenbasis whose real-valued eigenvalues describe pure axial stretching along mutually perpendicular principal directions without any rotational shear. By the finite-dimensional spectral theorem, arbitrary quadratic forms reduce cleanly to weighted sums of squared orthogonal coordinates, turning constrained optimization over the unit hypersphere into direct inspection of extremal Rayleigh quotients. Singular value decomposition extends this fundamental geometric factorization to arbitrary rectangular matrices, exposing low-rank structure, minimum-norm pseudoinverses, and exact numerical condition numbers immediately.",
    "The classical central limit theorem explains why standardized sums of many independent, finite-variance random variables converge in distribution toward a universal Gaussian bell curve regardless of the underlying component probability law. Even heavily skewed waiting-time distributions or discrete biased coin flips smooth out remarkably rapidly once centered by their mean and rescaled by the square root of sample size. Heavy-tailed stochastic processes lacking finite second moments break this classical universality, converging instead toward alpha-stable limit laws dominated by rare extreme jumps.",
    "Convex optimization problems possess the powerful structural guarantee that every local minimum is automatically a global minimum, completely eliminating the treacherous non-convex saddle points and spurious basins common in general nonlinear landscapes. Supporting hyperplanes touching any point along the epigraph boundary yield subgradients that steer iterative first-order descent and proximal algorithms reliably toward optimal feasible solutions. Lagrangian duality theory pairs each primal minimization problem with a concave dual lower bound whose gap vanishes under Slater interiority conditions, giving exact algebraic optimality certificates.",
    "Discrete-time Markov chains model memoryless stochastic transitions across countable state spaces where tomorrow's conditional probability distribution depends solely on today's state rather than the entire preceding sample path. Whenever a finite Markov chain is both irreducible and aperiodic, repeated multiplication by its row-stochastic transition matrix converges geometrically fast toward a unique stationary equilibrium governed by the spectral gap between the first and second eigenvalues. Markov chain Monte Carlo algorithms construct reversible transition kernels whose invariant distribution matches otherwise intractable high-dimensional Bayesian posteriors.",
    "Bayes' theorem updates quantitative prior beliefs coherently in light of newly observed experimental data by multiplying prior probability density with the statistical likelihood of the evidence and normalizing across all competing hypotheses. Given abundant informative observations from a well-specified model, the concentrated likelihood function overwhelms moderate differences among reasonable priors and pulls posterior mass tightly around the true data-generating parameters. Hierarchical Bayesian models pool statistical strength across related sparse subpopulations, shrinking noisy small-sample group estimates smoothly toward informed population-level averages.",
    "Classical Fourier analysis decomposes periodic waveforms and square-integrable spatial functions into orthogonal complex exponential harmonics whose complex amplitudes reveal hidden oscillatory frequencies and relative phase shifts. Linear convolution in the physical time domain transforms effortlessly into simple pointwise multiplication in frequency space, powering fast high-precision polynomial multiplication, spectral partial differential equation solvers, and crisp zero-phase digital audio filters. Fundamental harmonic uncertainty principles guarantee that no nonzero wave packet can be localized arbitrarily sharply in both time and frequency simultaneously.",
    "Combinatorial graph theory abstracts complex networks of highways, electrical circuits, and social interactions into discrete vertices joined by weighted edges whose connectivity structure determines maximum flow capacity, fault resilience, and shortest routing paths. By the celebrated max-flow min-cut theorem, the largest steady throughput deliverable from a designated source vertex to a sink equals the minimum total weight of edges whose removal disconnects them completely. Spectral graph Laplacians link algebraic eigenvalues directly to bottleneck conductance, mixing times, and natural community partitions.",
    "Shannon information theory quantifies average statistical surprise through discrete entropy, establishing the exact asymptotic lossless compression limit achievable for any stationary ergodic message source. Relative entropy, known widely as Kullback-Leibler divergence, measures the average extra bits wasted per symbol whenever a practical prefix coder assumes an approximate model distribution instead of the true generating law. Noisy-channel coding theorems further prove that structured error-correcting block codes can transmit messages with vanishing error probability at any rate strictly below channel capacity.",
    "Riemannian differential geometry investigates curved smooth surfaces and higher-dimensional abstract manifolds using intrinsic positive-definite metric tensors that measure arc lengths, angles, and local volumes without referencing any surrounding flat Euclidean space. Carl Friedrich Gauss famously proved that Gaussian curvature remains strictly invariant under local isometric bending, explaining why a flat sheet of paper rolls effortlessly into a cylinder yet inevitably creases when pressed smoothly over a sphere. Geodesic curves generalize straight lines as locally length-minimizing trajectories governed by Levi-Civita parallel transport.",
    "Non-asymptotic concentration inequalities such as Hoeffding, Bernstein, and McDiarmid bounds replace coarse large-sample limit approximations with explicit finite-sample probability guarantees quantifying how tightly empirical averages hug their true expectations. When independent bounded random variables are averaged across n repeated trials, the tail probability of any fixed additive deviation decays exponentially fast in n rather than slowly as an inverse polynomial power law. Modern statistical learning theory combines these sub-Gaussian tail inequalities with metric covering numbers to prove uniform generalization bounds.",
    # Narrative & descriptive scenes (10)
    "Steady autumn rain tapped against the foggy greenhouse skylight while Mara sorted heirloom tomato seed packets across a damp cedar workbench dusted with dried peat moss and white vermiculite. Outside, gusty harbor wind rattled the corrugated tin awning and bent wet birch branches low toward the muddy gravel garden path. She carefully penciled harvest dates onto narrow wooden plant labels, brewed a battered tin mug of bitter black tea on the electric hot plate, and listened to distant ferry horns echoing across the bay.",
    "Just before dawn the cobbled bakery alley smelled warmly of toasted sesame seeds, damp red brick, and fragrant sourdough steam venting steadily from basement ovens beneath heavy iron sidewalk grates. Two early delivery cyclists leaned their scratched steel touring frames against the mortar wall, stamping cold boots rhythmically while waiting for tall wicker baskets stacked high with crusty country loaves. Inside, fine flour hung suspended in golden shafts of early sunlight as sleepy apprentices scored pale risen dough swiftly before sliding trays onto hot hearthstone.",
    "Julian discovered the heavy brass pocket compass wrapped tightly inside an oiled canvas cloth at the very bottom of his grandfather's weathered cedar sea chest. The beveled glass bezel carried a faint hairline crack near south, yet the blued steel magnetic needle still swung smoothly on its jewel pivot and settled steadily toward north without hesitation. Beneath the removable hinged wooden tray lay folded coastal ferry timetables, three tarnished silver harbor coins, and a careful pencil sketch of a whitewashed wooden lighthouse perched on a rocky headland.",
    "Dry powdery snow drifted silently through amber sodium streetlights as the overnight mountain express slowed with metallic groans across riveted steel river trusses into the deserted valley station. Only three bundled passengers stepped down onto the freshly shoveled platform, wool coat collars turned high against the biting alpine air while their leather suitcases clicked sharply over frozen concrete seams. Inside the tiny pine-paneled waiting room, a black cast-iron stove crackled warmly beside a corkboard pinned with faded topographic trail maps and handwritten winter bus schedules.",
    "Along the exposed granite ridge well above timberline, afternoon cumulus clouds swelled rapidly into flat purple anvils that swallowed distant snow-streaked mountain peaks one by one. Tarek cinched his worn canvas pack straps tighter, glanced at the dropping barometric pressure dial on his wrist watch, and started descending briskly along loose scree switchbacks before static electricity could gather along the rocky crest. Far below, clear turquoise glacial lakes darkened abruptly to cold slate gray as the first stinging pellets of hail bounced across mossy boulders.",
    "The neighborhood clockmaker's workshop occupied a narrow angled corner behind frosted plate glass painted with chipped gold Roman numerals that caught passing evening tram headlights. Inside, forty brass pendulums ticked gently out of sync like soft summer rain across polished mahogany shelves crowded with cracked porcelain clock dials, coiled steel mainsprings, and scratched jeweler's loupes. Every Tuesday afternoon, retired neighbors stopped inside not merely to collect repaired mechanical wristwatches, but to trade local street news over tiny porcelain cups of fragrant spiced cardamom coffee.",
    "An unusually low spring tide exposed broad slippery shelves of brown bull kelp, barnacle-encrusted timber pilings, and crystal-clear basalt tide pools where translucent ghost shrimp darted rapidly beneath spiny purple sea urchins. Elena crouched patiently beside a shadowed rocky crevice holding a waterproof field notebook, sketching the banded shell patterns of tiny shore crabs retreating sideways into wet coarse sand. Farther out beyond the stone harbor breakwater, brown pelicans glided effortlessly just inches above rolling swells before folding their broad wings and plunging cleanly into silver anchovy shoals.",
    "During the unexpected August power outage, apartment residents carried folding canvas chairs out onto darkened front stoops and discovered with surprise how vividly the Milky Way stretched overhead once neon billboard floodlights finally blinked out. Neighborhood children chased pulsing green fireflies along damp privet hedges while older neighbors shared cool sliced peaches from picnic coolers and swapped half-remembered stories about earlier summer storms. When street transformers eventually hummed back to life near midnight, several families lingered quietly outside, reluctant to trade cool breezes for buzzing fluorescent lamps.",
    "The varnished wooden sailboat heeled sharply to leeward as a sudden mountain gust swept down the narrow coastal fjord, sending bright sheets of cold spray across the teak foredeck and pulling every braided Dacron halyard bar-tight. Nadia eased the mainsheet two measured inches, watched the red wool telltales stream completely flat along the white canvas jib, and steered cleanly past a rusted channel buoy bobbing sharply in the opposing tidal chop. Steep dark-green spruce cliffs rose sheer from deep ink-colored water on both sides, sheltering the quiet anchorage ahead.",
    "Inside the subterranean archive vault, cool filtered air smelled faintly of handmade linen rag paper, seasoned cedar shelving, and iron-gall ink aged slowly over two centuries to warm chestnut brown. Wearing clean white cotton handling gloves, Priya turned oversized bound ledger pages meticulously documenting nineteenth-century timber shipments, deckhand monthly wages, and winter storm hull repairs along the rugged northern coast. Marginal notes scribbled hastily in soft graphite pencil revealed sudden lumber price spikes, late April harbor ice jams, and quiet acts of solidarity among stranded fishing crews.",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _rankdata_avg(x: Tensor) -> Tensor:
    """1D average ranks with exact tie handling (matches scipy.stats.rankdata)."""
    order = torch.argsort(x, stable=True)
    xs = x[order]
    ranks = torch.empty(x.numel(), dtype=torch.float64)
    i, n = 0, x.numel()
    while i < n:
        j = i + 1
        while j < n and xs[j].item() == xs[i].item():
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _rankdata_avg_batched(x: Tensor) -> Tensor:
    """Tie-safe vectorized average-rank along dim=-1 in fp64 (exact parity with _rankdata_avg)."""
    xf = x.to(dtype=torch.float64) + 0.0  # normalize -0.0 -> +0.0
    n = xf.shape[-1]
    if n == 0:
        return torch.empty_like(xf)
    pos = torch.arange(1, n + 1, dtype=torch.float64, device=xf.device).expand_as(xf)

    order_f = torch.argsort(xf, dim=-1, stable=True)
    rank_f = torch.empty_like(xf)
    rank_f.scatter_(dim=-1, index=order_f, src=pos)

    xf_flip = torch.flip(xf, dims=[-1])
    order_b = torch.argsort(xf_flip, dim=-1, stable=True)
    rank_b_flip = torch.empty_like(xf)
    rank_b_flip.scatter_(dim=-1, index=order_b, src=pos)
    rank_b = torch.flip(rank_b_flip, dims=[-1])

    return 0.5 * (rank_f + rank_b)


def _spearman_batched_last_dim(a: Tensor, b: Tensor) -> Tensor:
    """Vectorized tie-safe Spearman rho along dim=-1 in fp64 (0.0 if row std < 1e-12)."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for batched Spearman: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.shape[-1] < 2:
        return torch.zeros(a.shape[:-1], dtype=torch.float64, device=a.device)
    af, bf = a.to(dtype=torch.float64), b.to(dtype=torch.float64)
    std_a = af.std(dim=-1, correction=0)
    std_b = bf.std(dim=-1, correction=0)
    ra = _rankdata_avg_batched(af)
    rb = _rankdata_avg_batched(bf)
    ra = ra - ra.mean(dim=-1, keepdim=True)
    rb = rb - rb.mean(dim=-1, keepdim=True)
    na = ra.norm(dim=-1)
    nb = rb.norm(dim=-1)
    valid = (std_a >= 1e-12) & (std_b >= 1e-12) & (na > 1e-12) & (nb > 1e-12)
    denom = (na * nb).clamp_min(1e-30)
    rho = ((ra * rb).sum(dim=-1) / denom).clamp(-1.0, 1.0)
    return torch.where(valid, rho, torch.zeros_like(rho))


def _spearman_perm(x: list[float], y: list[float], n_perm: int = 2000, seed: int = 12345) -> dict[str, float]:
    """Spearman rank correlation and two-sided permutation p-value (Phipson-Smyth +1)."""
    if len(x) != len(y) or len(x) < 3:
        raise ValueError(f"Need matched vectors of length >= 3, got {len(x)} and {len(y)}")
    rx = _rankdata_avg(torch.tensor(x, dtype=torch.float64))
    ry = _rankdata_avg(torch.tensor(y, dtype=torch.float64))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    nx, ny = rx.norm().item(), ry.norm().item()
    if nx <= 1e-12 or ny <= 1e-12:
        return {"rho": 0.0, "p_value": 1.0, "n_perm": int(n_perm)}
    ux, uy = rx / nx, ry / ny
    rho = float((ux * uy).sum().clamp(-1.0, 1.0).item())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm_rhos = uy[torch.rand((n_perm, ux.numel()), generator=gen).argsort(dim=-1)] @ ux
    ge = int((perm_rhos.abs() >= abs(rho) - 1e-12).sum().item())
    return {"rho": rho, "p_value": float((ge + 1) / (n_perm + 1)), "n_perm": int(n_perm)}


def _set_eager_configs(cfgs: list[Any]) -> list[tuple[Any, Any]]:
    saved: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    for cfg in cfgs:
        if cfg is not None and id(cfg) not in seen:
            seen.add(id(cfg))
            saved.append((cfg, getattr(cfg, "_attn_implementation", None)))
            cfg._attn_implementation = "eager"
    return saved


def _get_attn_o_proj(attn: nn.Module) -> nn.Linear:
    """Return output projection Linear (`o_proj`, `dense`, or `out_proj`)."""
    for attr in ("o_proj", "dense", "out_proj"):
        sub = getattr(attn, attr, None)
        if isinstance(sub, nn.Linear):
            return sub
    raise ValueError(f"Unsupported attention output projection on {type(attn).__name__}")


def _attn_head_spec(attn: nn.Module) -> tuple[int, int]:
    """Return (n_heads, head_dim) and fail loud on output projection shape mismatch."""
    cfg = getattr(attn, "config", None)
    o_proj = _get_attn_o_proj(attn)
    if cfg is None or not hasattr(cfg, "num_attention_heads"):
        raise ValueError(f"Unsupported self_attn module: {type(attn).__name__}")
    n_heads = int(cfg.num_attention_heads)
    raw_hd = getattr(attn, "head_dim", None) or getattr(attn, "head_size", None)
    if raw_hd is None:
        if hasattr(cfg, "_getattr_without_heterogeneous_validation"):
            raw_hd = cfg._getattr_without_heterogeneous_validation("head_dim", None)
        else:
            raw_hd = getattr(cfg, "head_dim", None)
    head_dim = int(raw_hd or (o_proj.in_features // n_heads))
    if o_proj.in_features != n_heads * head_dim:
        raise ValueError(f"o_proj.in_features ({o_proj.in_features}) != n_heads*head_dim ({n_heads}*{head_dim})")
    return n_heads, head_dim


# ---------------------------------------------------------------------------
# 1. English head probing on the FULL HF model
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_english_heads(
    hf_model: nn.Module,
    tokenizer: Any,
    layer_indices: list[int],
    device: torch.device | str,
    n_passages: int = 64,
    repeat_len: int = 50,
) -> dict[str, Any]:
    """Score induction, prev-token, dup-token, and entropy on full-model English runs.

    Runs ``hf_model`` (L0 -> L_end) in eval/eager mode on ``[anchor] + toks + toks``
    built from embedded ``ENGLISH_PASSAGES``, restoring original attention config cleanly.
    """
    if repeat_len < 3 or not layer_indices or not (1 <= n_passages <= len(ENGLISH_PASSAGES)):
        raise ValueError(f"Invalid args: repeat_len={repeat_len}, n_passages={n_passages}, layers={layer_indices}")
    anchor_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if anchor_id is None:
        raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id")

    all_layers = _get_decoder_layers(hf_model)
    base = _get_base_backbone(hf_model)
    sorted_layers = sorted({int(L) for L in layer_indices})
    if sorted_layers[0] < 0 or sorted_layers[-1] >= len(all_layers):
        raise ValueError(f"layer_indices {sorted_layers} out of range [0, {len(all_layers) - 1}]")

    P, T = int(repeat_len), 2 * int(repeat_len) + 1
    sequences: list[list[int]] = []
    for text in ENGLISH_PASSAGES[:n_passages]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        while ids and ids[0] == anchor_id:
            ids = ids[1:]
        if len(ids) >= P:
            seq = [int(anchor_id)] + ids[:P] + ids[:P]
            assert seq[0] == anchor_id and len(seq) == T
            sequences.append(seq)
    if len(sequences) < min(8, n_passages):
        raise RuntimeError(f"Only {len(sequences)} valid passages yielded P={P} tokens (need >= {min(8, n_passages)})")

    embed_dev = hf_model.get_input_embeddings().weight.device if hasattr(hf_model, "hf_device_map") else torch.device(device)
    cfgs = [getattr(hf_model, "config", None), getattr(base, "config", None)] + [
        getattr(_get_layer_attention(lyr), "config", None) for lyr in all_layers
    ]
    saved_cfgs = _set_eager_configs(cfgs)
    was_training = hf_model.training
    hf_model.eval()

    ind_q, prev_q, dup_q = torch.arange(P + 2, 2 * P), torch.arange(2, T), torch.arange(P + 1, T)
    accum: dict[int, dict[str, Tensor]] = {}
    n_heads_ref: int | None = None
    try:
        for seq in sequences:
            out = hf_model(input_ids=torch.tensor([seq], dtype=torch.long, device=embed_dev), output_attentions=True, use_cache=False)
            if (
                out.attentions is None
                or len(out.attentions) != len(all_layers)
                or any(out.attentions[L] is None for L in sorted_layers)
            ):
                raise RuntimeError("hf_model did not return per-layer eager attention weights")
            for L in sorted_layers:
                A = out.attentions[L][0].float()
                if A.ndim != 3 or A.shape[1:] != (T, T):
                    raise RuntimeError(f"Unexpected attention shape at layer {L}: {tuple(A.shape)}")
                n_heads_ref = int(A.shape[0]) if n_heads_ref is None else n_heads_ref
                if A.shape[0] != n_heads_ref:
                    raise RuntimeError(f"Inconsistent n_heads across layers: {A.shape[0]} vs {n_heads_ref}")
                dl = A.device
                iq, pq, dq = ind_q.to(dl), prev_q.to(dl), dup_q.to(dl)
                ind_s = A[:, iq, iq - P + 1].mean(dim=-1)
                prev_s = A[:, pq, pq - 1].mean(dim=-1)
                dup_s = A[:, dq, dq - P].mean(dim=-1)
                ent_sum = torch.zeros(n_heads_ref, dtype=torch.float32, device=dl)
                for i in range(P + 2, 2 * P):
                    w = A[:, i, 1:i]  # Excludes anchor 0 AND self-attention i.
                    p = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    ent_sum += -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
                ent_s = ent_sum / float(2 * P - (P + 2))
                cur = {"induction": ind_s.cpu(), "prev_token": prev_s.cpu(), "dup_token": dup_s.cpu(), "entropy": ent_s.cpu()}
                if L not in accum:
                    accum[L] = cur
                else:
                    for k_m in cur:
                        accum[L][k_m] += cur[k_m]
    finally:
        for cfg, prev in saved_cfgs:
            cfg._attn_implementation = prev
        if was_training:
            hf_model.train()

    assert n_heads_ref is not None
    n_used = len(sequences)
    heads = [
        {
            "layer": L,
            "head": h,
            "induction": float(accum[L]["induction"][h].item() / n_used),
            "prev_token": float(accum[L]["prev_token"][h].item() / n_used),
            "dup_token": float(accum[L]["dup_token"][h].item() / n_used),
            "entropy": float(accum[L]["entropy"][h].item() / n_used),
        }
        for L in sorted_layers
        for h in range(n_heads_ref)
    ]
    return {
        "anchor_id": int(anchor_id),
        "n_passages_used": n_used,
        "repeat_len": P,
        "layer_indices": sorted_layers,
        "n_heads": n_heads_ref,
        "heads": heads,
    }


@torch.no_grad()
def probe_english_heads_streamed(
    model_id_or_dir: str | Path,
    tokenizer: Any,
    layer_indices: list[int],
    device: torch.device | str,
    compute_dtype: torch.dtype = torch.bfloat16,
    n_passages: int = 64,
    repeat_len: int = 50,
    seed: int = 12345,
    revision: str | None = None,
) -> dict[str, Any]:
    """Layer-outer streamed version of ``probe_english_heads`` with ``0.000e+00`` parity.

    Streams one decoder layer at a time from safetensors (``L = 0 .. max(layer_indices)``),
    running all passages (``B=1`` inner loop) on ``device`` while layer ``L`` is loaded,
    capturing eager attention weights via a forward hook on ``layer.self_attn``, and freeing
    layer ``L`` before loading ``L + 1``.
    """
    _ = seed  # Reserved for deterministic API parity; passages are deterministic.
    if repeat_len < 3 or not layer_indices or not (1 <= n_passages <= len(ENGLISH_PASSAGES)):
        raise ValueError(f"Invalid args: repeat_len={repeat_len}, n_passages={n_passages}, layers={layer_indices}")
    anchor_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    if anchor_id is None:
        raise ValueError("Tokenizer has neither bos_token_id nor eos_token_id")

    sorted_layers = sorted({int(L) for L in layer_indices})
    target_set = set(sorted_layers)
    P, T = int(repeat_len), 2 * int(repeat_len) + 1
    sequences: list[list[int]] = []
    for text in ENGLISH_PASSAGES[:n_passages]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        while ids and ids[0] == anchor_id:
            ids = ids[1:]
        if len(ids) >= P:
            seq = [int(anchor_id)] + ids[:P] + ids[:P]
            assert seq[0] == anchor_id and len(seq) == T
            sequences.append(seq)
    if len(sequences) < min(8, n_passages):
        raise RuntimeError(f"Only {len(sequences)} valid passages yielded P={P} tokens (need >= {min(8, n_passages)})")

    dev = torch.device(device)
    ind_q, prev_q, dup_q = torch.arange(P + 2, 2 * P), torch.arange(2, T), torch.arange(P + 1, T)
    accum: dict[int, dict[str, Tensor]] = {}
    n_heads_ref: int | None = None

    with _SafetensorsCheckpoint(model_id_or_dir, revision=revision) as ckpt:
        assert ckpt.snapshot_dir is not None
        text_cfg, _, layer_cls, rotary_cls, embed_meta, _ = _resolve_text_model_classes(
            ckpt.snapshot_dir, attn_impl="eager"
        )
        num_layers = int(text_cfg.num_hidden_layers)
        if sorted_layers[0] < 0 or sorted_layers[-1] >= num_layers:
            raise ValueError(f"layer_indices {sorted_layers} out of range [0, {num_layers - 1}]")
        if getattr(text_cfg, "hidden_size_per_layer_input", 0) > 0:
            raise ValueError(
                "Gemma-4 PLE (hidden_size_per_layer_input > 0) is not supported in probe_english_heads_streamed."
            )

        embed = _load_embed_tokens(ckpt, embed_meta, compute_dtype).to(dev)
        embed.eval()
        hidden_list = [
            embed(torch.tensor([seq], dtype=torch.long, device=dev)).detach().cpu()
            for seq in sequences
        ]
        del embed
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        rotary_emb = rotary_cls(text_cfg).to(device=dev) if rotary_cls is not None else None
        rotary_has_layer_type = (
            rotary_emb is not None
            and "layer_type" in inspect.signature(rotary_emb.forward).parameters
        )

        max_L = sorted_layers[-1]
        raw_types = getattr(text_cfg, "layer_types", None)
        _, _, sliding_window, _ = _extract_slice_config_meta(text_cfg, list(range(max_L + 1)))

        position_ids = torch.arange(T, device=dev).unsqueeze(0)
        cache_position = torch.arange(T, device=dev)
        full_mask = _build_4d_causal_mask(1, T, compute_dtype, dev, sliding_window=None, boolean=False)
        slide_mask = (
            _build_4d_causal_mask(1, T, compute_dtype, dev, sliding_window=sliding_window, boolean=False)
            if (sliding_window is not None and T > sliding_window)
            else full_mask
        )

        num_kv_shared = int(getattr(text_cfg, "num_kv_shared_layers", 0) or 0)
        first_kv_shared = num_layers - num_kv_shared
        keep_shared_kv = num_kv_shared > 0 and max_L >= first_kv_shared
        shared_kv_per_seq: list[dict[str, tuple[Tensor, Tensor]]] = [{} for _ in hidden_list]

        for L in range(max_L + 1):
            layer = _load_single_layer(ckpt, text_cfg, layer_cls, L, compute_dtype).to(dev)
            layer.eval()
            attn = _get_layer_attention(layer)
            if attn is not None:
                if getattr(attn, "is_causal", True) is False:
                    del layer
                    raise ValueError(
                        f"Layer {L} has non-causal attention (is_causal=False); "
                        "not supported in probe_english_heads_streamed."
                    )
                if getattr(attn, "config", None) is not None:
                    attn.config._attn_implementation = "eager"

            pset = frozenset(inspect.signature(layer.forward).parameters.keys())
            lt = raw_types[L] if raw_types is not None else None
            attn_mask = slide_mask if lt in ("sliding_attention", None) else full_mask

            cap: list[Tensor | None] = [None]
            hook_handle = None
            if L in target_set:
                if attn is None:
                    del layer
                    raise RuntimeError(f"Layer {L} has no attention module")

                def _hook(_m, _inp, out):
                    if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                        raise RuntimeError(f"Layer {L} attention did not return eager attn_weights")
                    cap[0] = out[1].detach().float()

                hook_handle = attn.register_forward_hook(_hook)

            checked_causal = False
            try:
                pos_emb = None
                if "position_embeddings" in pset and rotary_emb is not None:
                    dummy_h = hidden_list[0].to(device=dev, dtype=compute_dtype)
                    if rotary_has_layer_type and lt is not None:
                        pos_emb = rotary_emb(dummy_h, position_ids, layer_type=lt)
                    else:
                        pos_emb = rotary_emb(dummy_h, position_ids)

                for si, h_cpu in enumerate(hidden_list):
                    h = h_cpu.to(device=dev, dtype=compute_dtype)
                    kwargs: dict[str, Any] = {
                        "attention_mask": attn_mask,
                        "position_ids": position_ids,
                    }
                    if "past_key_values" in pset:
                        kwargs["past_key_values"] = None
                    elif "past_key_value" in pset:
                        kwargs["past_key_value"] = None
                    if "use_cache" in pset:
                        kwargs["use_cache"] = False
                    if "cache_position" in pset:
                        kwargs["cache_position"] = cache_position
                    if pos_emb is not None:
                        kwargs["position_embeddings"] = pos_emb
                    if "shared_kv_states" in pset:
                        if keep_shared_kv:
                            kwargs["shared_kv_states"] = {
                                k_lt: (kv[0].to(dev), kv[1].to(dev))
                                for k_lt, kv in shared_kv_per_seq[si].items()
                            }
                        else:
                            kwargs["shared_kv_states"] = {}

                    cap[0] = None
                    out = layer(h, **kwargs)
                    hidden_list[si] = (out[0] if isinstance(out, tuple) else out).detach().cpu()

                    if keep_shared_kv and "shared_kv_states" in pset:
                        shared_kv_per_seq[si] = {
                            k_lt: (kv[0].detach().cpu(), kv[1].detach().cpu())
                            for k_lt, kv in kwargs["shared_kv_states"].items()
                        }

                    if L in target_set:
                        raw_A = cap[0]
                        if raw_A is None:
                            raise RuntimeError(f"Layer {L} hook did not capture attention weights")
                        A = raw_A[0]
                        if A.ndim != 3 or A.shape[1:] != (T, T):
                            raise RuntimeError(f"Unexpected attention shape at layer {L}: {tuple(A.shape)}")
                        if not checked_causal:
                            if torch.triu(A, diagonal=1).abs().max().item() > 1e-4:
                                raise RuntimeError(
                                    f"Layer {L} captured attention is non-causal (upper-tri mass > 1e-4)"
                                )
                            checked_causal = True
                        n_heads_ref = int(A.shape[0]) if n_heads_ref is None else n_heads_ref
                        if A.shape[0] != n_heads_ref:
                            raise RuntimeError(
                                f"Inconsistent n_heads across layers: {A.shape[0]} vs {n_heads_ref}"
                            )
                        dl = A.device
                        iq, pq, dq = ind_q.to(dl), prev_q.to(dl), dup_q.to(dl)
                        ind_s = A[:, iq, iq - P + 1].mean(dim=-1)
                        prev_s = A[:, pq, pq - 1].mean(dim=-1)
                        dup_s = A[:, dq, dq - P].mean(dim=-1)
                        ent_sum = torch.zeros(n_heads_ref, dtype=torch.float32, device=dl)
                        for i in range(P + 2, 2 * P):
                            w = A[:, i, 1:i]  # Excludes anchor 0 AND self-attention i.
                            p = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            ent_sum += -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
                        ent_s = ent_sum / float(2 * P - (P + 2))
                        cur = {
                            "induction": ind_s.cpu(),
                            "prev_token": prev_s.cpu(),
                            "dup_token": dup_s.cpu(),
                            "entropy": ent_s.cpu(),
                        }
                        if L not in accum:
                            accum[L] = cur
                        else:
                            for k_m in cur:
                                accum[L][k_m] += cur[k_m]
            finally:
                if hook_handle is not None:
                    hook_handle.remove()
                del layer
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        del rotary_emb

    assert n_heads_ref is not None
    n_used = len(sequences)
    heads = [
        {
            "layer": L,
            "head": h,
            "induction": float(accum[L]["induction"][h].item() / n_used),
            "prev_token": float(accum[L]["prev_token"][h].item() / n_used),
            "dup_token": float(accum[L]["dup_token"][h].item() / n_used),
            "entropy": float(accum[L]["entropy"][h].item() / n_used),
        }
        for L in sorted_layers
        for h in range(n_heads_ref)
    ]
    return {
        "anchor_id": int(anchor_id),
        "n_passages_used": n_used,
        "repeat_len": P,
        "layer_indices": sorted_layers,
        "n_heads": n_heads_ref,
        "heads": heads,
    }


def select_circuit_slice(
    english_probe: dict[str, Any],
    slice_len: int = 6,
    min_frac: float = 0.15,
    max_frac: float = 0.90,
    post_margin: int = 2,
    pre_margin: int = 1,
) -> dict[str, Any]:
    """Deterministically pick the contiguous ``slice_len``-layer window ``W = [s, s + slice_len - 1]``
    inside ``[floor(min_frac * L), floor(max_frac * L)]`` maximizing:

        ``(round(circuit_score, 6), round(multi_ind, 6), -abs(0.5*(lp+li) - 0.5*(s+e)), -s)``

    over ``s + eff_pre <= lp < li <= e - eff_post``, where
    ``eff_post = min(post_margin, max(0, slice_len - 2))`` and
    ``eff_pre = min(pre_margin, max(0, slice_len - eff_post - 2))``.
    """
    if slice_len < 2:
        raise ValueError(f"slice_len must be >= 2 (need Lp < Li), got {slice_len}")
    if not (0.0 <= min_frac <= max_frac <= 1.0):
        raise ValueError(f"Expected 0 <= min_frac <= max_frac <= 1, got {min_frac}, {max_frac}")
    if post_margin < 0 or pre_margin < 0:
        raise ValueError(f"Expected post_margin >= 0 and pre_margin >= 0, got {post_margin}, {pre_margin}")

    layer_indices = sorted({int(L) for L in english_probe["layer_indices"]})
    if not layer_indices:
        raise ValueError("english_probe has empty layer_indices")
    total_L = int(english_probe.get("num_hidden_layers") or (layer_indices[-1] + 1))

    by_layer: dict[int, list[dict[str, Any]]] = {}
    for h in english_probe["heads"]:
        by_layer.setdefault(int(h["layer"]), []).append(h)

    prev_best_by_layer: dict[int, tuple[float, int]] = {}
    ind_top2_by_layer: dict[int, tuple[float, list[int]]] = {}
    for L, hlist in by_layer.items():
        best_prev = min(hlist, key=lambda r: (-float(r["prev_token"]), int(r["head"])))
        prev_best_by_layer[L] = (float(best_prev["prev_token"]), int(best_prev["head"]))
        top2 = sorted(hlist, key=lambda r: (-float(r["induction"]), int(r["head"])))[:2]
        ind_top2_by_layer[L] = (
            float(sum(float(r["induction"]) for r in top2)),
            [int(r["head"]) for r in top2],
        )

    eff_post = min(int(post_margin), max(0, slice_len - 2))
    eff_pre = min(int(pre_margin), max(0, slice_len - eff_post - 2))

    lo = math.floor(min_frac * total_L)
    hi = min(math.floor(max_frac * total_L), total_L - 1)

    best_window: dict[str, Any] | None = None
    best_key: tuple[float, float, float, int] | None = None
    for s in range(lo, hi - slice_len + 2):
        e = s + slice_len - 1
        if not all(L in by_layer for L in range(s, e + 1)):
            continue
        inner_lo = s + eff_pre
        inner_hi = e - eff_post
        if inner_lo >= inner_hi:
            continue
        mid_w = 0.5 * (s + e)
        multi_ind = float(sum(ind_top2_by_layer[L][0] for L in range(inner_lo + 1, inner_hi + 1)))

        win_best: tuple[float, int, int, int, list[int]] | None = None
        win_best_key: tuple[float, float, int, int] | None = None
        for lp in range(inner_lo, inner_hi):
            p_val, p_head = prev_best_by_layer[lp]
            for li in range(lp + 1, inner_hi + 1):
                i_val, i_heads = ind_top2_by_layer[li]
                score = p_val * i_val
                pair_key = (round(score, 6), -abs(0.5 * (lp + li) - mid_w), -lp, -li)
                if win_best_key is None or pair_key > win_best_key:
                    win_best_key = pair_key
                    win_best = (score, lp, p_head, li, i_heads)
        assert win_best is not None
        cand_key = (
            round(win_best[0], 6),
            round(multi_ind, 6),
            -abs(0.5 * (win_best[1] + win_best[3]) - mid_w),
            -int(s),
        )
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_window = {
                "start": int(s),
                "end": int(e),
                "slice_len": int(slice_len),
                "circuit_score": float(win_best[0]),
                "multi_ind": float(multi_ind),
                "eff_pre": int(eff_pre),
                "eff_post": int(eff_post),
                "best_prev_layer": int(win_best[1]),
                "best_prev_head": int(win_best[2]),
                "best_ind_layer": int(win_best[3]),
                "best_ind_heads": list(win_best[4]),
            }

    if best_window is None:
        raise ValueError(
            f"No contiguous {slice_len}-layer window found in [{lo}, {hi}] "
            f"(total_L={total_L}, probed={layer_indices[0]}..{layer_indices[-1]})"
        )
    return best_window


def top_k_overlap(
    english_heads: list[dict[str, Any]],
    task_heads: list[dict[str, Any]],
    key_en: str,
    key_task: str,
    ks: tuple[int, ...] = (4, 8, 16),
) -> dict[str, dict[str, Any]]:
    """Compute top-k head overlap, Jaccard similarity, and exact hypergeometric p-value."""
    en_map = {(int(r["layer"]), int(r["head"])): r for r in english_heads}
    task_map = {(int(r["layer"]), int(r["head"])): r for r in task_heads}
    common = sorted(set(en_map.keys()) & set(task_map.keys()))
    N = len(common)
    if N == 0:
        return {}

    en_sorted = sorted(common, key=lambda lh: (-float(en_map[lh][key_en]), lh[0], lh[1]))
    task_sorted = sorted(common, key=lambda lh: (-float(task_map[lh][key_task]), lh[0], lh[1]))

    out: dict[str, dict[str, Any]] = {}
    for k in ks:
        k_int = int(k)
        if k_int < 1 or k_int > N:
            continue
        top_en = set(en_sorted[:k_int])
        top_task = set(task_sorted[:k_int])
        overlap = len(top_en & top_task)
        union_sz = len(top_en | top_task)
        denom = math.comb(N, k_int)
        p_val = sum(
            math.comb(k_int, j) * math.comb(N - k_int, k_int - j)
            for j in range(overlap, k_int + 1)
            if 0 <= k_int - j <= N - k_int
        ) / float(denom)
        out[str(k_int)] = {
            "k": k_int,
            "n_total": N,
            "overlap": overlap,
            "overlap_frac": float(overlap / k_int),
            "jaccard": float(overlap / max(union_sz, 1)),
            "expected_random": float((k_int * k_int) / N),
            "p_value": float(min(max(p_val, 0.0), 1.0)),
        }
    return out


# ---------------------------------------------------------------------------
# 2. Task attention alignment probe on FrozenHFSlice
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_task_attention_alignment(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    device: torch.device | str,
    length: int = 20,
    n_samples: int = 64,
    seed: int = 12345,
    task_kind: str = "ar",
) -> dict[str, Any]:
    """Correlate English head scores with binary Associative Recall (or 2-hop) attention patterns."""
    if task_kind == "multihop_2hop":
        return probe_multihop_attention_alignment(
            model=model,
            task=task,
            english_probe=english_probe,
            device=device,
            length=length,
            n_samples=n_samples,
            seed=seed,
        )
    if task_kind != "ar":
        raise ValueError(f"Unsupported task_kind: {task_kind!r}; expected 'ar' or 'multihop_2hop'")

    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    eng_map = {(int(h["layer"]), int(h["head"])): h for h in english_probe["heads"]}
    n_layers = len(backbone.layers)
    n_heads, _ = _attn_head_spec(_get_layer_attention(backbone.layers[0]))
    for loc, gL in enumerate(backbone.layer_indices):
        if _attn_head_spec(_get_layer_attention(backbone.layers[loc]))[0] != n_heads:
            raise ValueError(f"Mismatched n_heads at slice layer {gL}")
        for h in range(n_heads):
            if (gL, h) not in eng_map:
                raise KeyError(f"Missing head (layer={gL}, head={h}) in english_probe")

    reg_offset = int(getattr(model, "num_registers", 0))
    captured: list[Tensor | None] = [None] * n_layers
    handles: list[Any] = []
    old_impl = backbone.attn_impl
    saved_cfgs = _set_eager_configs([_get_layer_attention(lyr).config for lyr in backbone.layers])
    was_training = model.training
    backbone.attn_impl = "eager"  # Ensures FrozenHFSlice builds explicit 4D causal mask.
    model.eval()

    val_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    bind_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    val_pos, key_pos = torch.arange(2, 2 * length + 1, 2), torch.arange(1, 2 * length, 2)
    total_n, num_bits, checked_causal = 0, int(task.num_bits), False

    try:
        for loc, lyr in enumerate(backbone.layers):
            def _hook(_m, _i, out, _loc=loc):
                if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                    raise RuntimeError(f"Layer local_idx={_loc} did not return eager attn_weights")
                captured[_loc] = out[1].detach().float().cpu()
            handles.append(_get_layer_attention(lyr).register_forward_hook(_hook))

        for bi in range(max(1, math.ceil(n_samples / 16))):
            bs = min(16, n_samples - bi * 16)
            if bs <= 0:
                break
            raw = task.sample(bs, length, seed=derive_seed(f"task_align::{seed}::{length}::{bi}"))
            T = raw.inputs.shape[1]
            if T == 2 * length + 5:
                readout_pos = [2 * length + 2, 2 * length + 4]
            elif T == 2 * length + 3:
                readout_pos = [2 * length + 2]
            else:
                raise ValueError(f"Unexpected AssociativeRecall sequence length T={T} for length={length}")

            keys = raw.inputs[:, 1 : 1 + 2 * length : 2, :num_bits]
            q_key = raw.inputs[:, 2 * length + 2, :num_bits]
            matches = (keys == q_key.unsqueeze(1)).all(dim=-1)
            if not (matches.sum(dim=-1) >= 1).all():
                raise RuntimeError("Query key not found among stored keys in batch.inputs")
            match_w = matches.float()

            for loc in range(n_layers):
                captured[loc] = None
            _ = model(TaskBatch(raw.inputs.to(device), raw.targets.to(device), raw.mask.to(device), raw.length))

            expected_T_attn = reg_offset + T
            for loc in range(n_layers):
                A_full = captured[loc]
                captured[loc] = None
                if A_full is None or A_full.shape != (bs, n_heads, expected_T_attn, expected_T_attn):
                    raise RuntimeError(f"Bad captured attention shape at local layer {loc}")
                if not checked_causal:
                    if torch.triu(A_full, diagonal=1).abs().max().item() > 1e-4:
                        raise RuntimeError("Captured task attention is non-causal (missing causal mask)")
                    checked_causal = True
                A = A_full[:, :, reg_offset:, reg_offset:] if reg_offset > 0 else A_full
                ret = torch.stack(
                    [(A[:, :, r, val_pos] * match_w.unsqueeze(1)).sum(dim=-1) for r in readout_pos], dim=0
                ).mean(dim=0)
                val_sum[loc] += ret.sum(dim=0).double()
                bind_sum[loc] += A[:, :, val_pos, key_pos].mean(dim=-1).sum(dim=0).double()
            total_n += bs
    finally:
        for h in handles:
            h.remove()
        backbone.attn_impl = old_impl
        for cfg, prev in saved_cfgs:
            cfg._attn_implementation = prev
        if was_training:
            model.train()

    rows = [
        {
            "layer": int(gL),
            "head": int(h),
            "task_val_retrieval": float(val_sum[loc, h].item() / total_n),
            "task_key_bind": float(bind_sum[loc, h].item() / total_n),
            "english_induction": float(eng_map[(gL, h)]["induction"]),
            "english_prev_token": float(eng_map[(gL, h)]["prev_token"]),
            "english_dup_token": float(eng_map[(gL, h)]["dup_token"]),
            "english_entropy": float(eng_map[(gL, h)]["entropy"]),
        }
        for loc, gL in enumerate(backbone.layer_indices)
        for h in range(n_heads)
    ]
    return {
        "length": int(length),
        "n_samples": int(total_n),
        "seed": int(seed),
        "layer_indices": [int(L) for L in backbone.layer_indices],
        "n_heads_total": len(rows),
        "correlations": {
            "induction_vs_val_retrieval": _spearman_perm([r["english_induction"] for r in rows], [r["task_val_retrieval"] for r in rows], 2000, derive_seed(f"perm::ind::{seed}")),
            "prev_token_vs_key_bind": _spearman_perm([r["english_prev_token"] for r in rows], [r["task_key_bind"] for r in rows], 2000, derive_seed(f"perm::prev::{seed}")),
            "dup_token_vs_val_retrieval": _spearman_perm([r["english_dup_token"] for r in rows], [r["task_val_retrieval"] for r in rows], 2000, derive_seed(f"perm::dup::{seed}")),
        },
        "top_k_overlap": {
            "induction_vs_val_retrieval": top_k_overlap(rows, rows, "english_induction", "task_val_retrieval"),
            "prev_token_vs_key_bind": top_k_overlap(rows, rows, "english_prev_token", "task_key_bind"),
            "dup_token_vs_val_retrieval": top_k_overlap(rows, rows, "english_dup_token", "task_val_retrieval"),
        },
        "top_10_val_retrieval": sorted(rows, key=lambda r: (-r["task_val_retrieval"], r["layer"], r["head"]))[:10],
        "heads": rows,
    }


@torch.no_grad()
def probe_multihop_attention_alignment(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    device: torch.device | str,
    length: int = 12,
    n_samples: int = 64,
    batch_size: int = 16,
    seed: int = 34567,
) -> dict[str, Any]:
    """Measure ``hop1_bind``, ``hop2_bind``, ``hop1_ret``, ``hop2_ret`` on 2-hop pointer chasing
    (``JointMultiHopTask(force_hop=2)`` or ``MultiHopRecallTask``) and correlate with English heads.
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    eng_map = {(int(h["layer"]), int(h["head"])): h for h in english_probe["heads"]}
    n_layers = len(backbone.layers)
    n_heads, _ = _attn_head_spec(_get_layer_attention(backbone.layers[0]))
    for loc, gL in enumerate(backbone.layer_indices):
        if _attn_head_spec(_get_layer_attention(backbone.layers[loc]))[0] != n_heads:
            raise ValueError(f"Mismatched n_heads at slice layer {gL}")
        for h in range(n_heads):
            if (gL, h) not in eng_map:
                raise KeyError(f"Missing head (layer={gL}, head={h}) in english_probe")

    reg_offset = int(getattr(model, "num_registers", 0))
    captured: list[Tensor | None] = [None] * n_layers
    handles: list[Any] = []
    old_impl = backbone.attn_impl
    saved_cfgs = _set_eager_configs([_get_layer_attention(lyr).config for lyr in backbone.layers])
    was_training = model.training
    backbone.attn_impl = "eager"
    model.eval()

    hop1_bind_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    hop2_bind_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    hop1_ret_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    hop2_ret_sum = torch.zeros(n_layers, n_heads, dtype=torch.float64)

    h1_key_pos = torch.arange(1, 2 * length, 2)
    h1_val_pos = torch.arange(2, 2 * length + 1, 2)
    h2_key_pos = torch.arange(2 * length + 2, 4 * length + 1, 2)
    h2_val_pos = torch.arange(2 * length + 3, 4 * length + 2, 2)
    q_pos = 4 * length + 3
    expected_T = 4 * length + 4
    num_bits = int(task.num_bits)
    has_force_hop = "force_hop" in inspect.signature(task.sample).parameters

    total_n = 0
    checked_causal = False
    try:
        for loc, lyr in enumerate(backbone.layers):
            def _hook(_m, _i, out, _loc=loc):
                if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                    raise RuntimeError(f"Layer local_idx={_loc} did not return eager attn_weights")
                captured[_loc] = out[1].detach().float().cpu()
            handles.append(_get_layer_attention(lyr).register_forward_hook(_hook))

        for bi in range(max(1, math.ceil(n_samples / batch_size))):
            bs = min(batch_size, n_samples - bi * batch_size)
            if bs <= 0:
                break
            b_seed = derive_seed(f"multihop_align::{seed}::{length}::{bi}")
            raw = (
                task.sample(bs, length, seed=b_seed, force_hop=2)
                if has_force_hop
                else task.sample(bs, length, seed=b_seed)
            )
            T = raw.inputs.shape[1]
            if T != expected_T:
                raise ValueError(f"Unexpected 2-hop sequence length T={T} for length={length} (expected {expected_T})")

            keys_a = raw.inputs[:, h1_key_pos, :num_bits]      # [B, L, bits]
            keys_b = raw.inputs[:, h1_val_pos, :num_bits]      # [B, L, bits]
            keys_b_shuf = raw.inputs[:, h2_key_pos, :num_bits] # [B, L, bits]
            q_key = raw.inputs[:, q_pos, :num_bits]            # [B, bits]

            match_h1 = (keys_a == q_key.unsqueeze(1)).all(dim=-1)  # [B, L]
            if not (match_h1.sum(dim=-1) == 1).all():
                raise RuntimeError("2-hop query key A_q did not uniquely match hop-1 table")
            b_q = keys_b[match_h1]  # [B, bits]
            match_h2 = (keys_b_shuf == b_q.unsqueeze(1)).all(dim=-1)  # [B, L]
            if not (match_h2.sum(dim=-1) == 1).all():
                raise RuntimeError("2-hop intermediate key B_q did not uniquely match hop-2 table")
            m1_w = match_h1.float()
            m2_w = match_h2.float()

            for loc in range(n_layers):
                captured[loc] = None
            _ = model(TaskBatch(raw.inputs.to(device), raw.targets.to(device), raw.mask.to(device), raw.length))

            expected_T_attn = reg_offset + T
            for loc in range(n_layers):
                A_full = captured[loc]
                captured[loc] = None
                if A_full is None or A_full.shape != (bs, n_heads, expected_T_attn, expected_T_attn):
                    raise RuntimeError(f"Bad captured attention shape at local layer {loc}")
                if not checked_causal:
                    if torch.triu(A_full, diagonal=1).abs().max().item() > 1e-4:
                        raise RuntimeError("Captured 2-hop task attention is non-causal (missing causal mask)")
                    checked_causal = True
                A = A_full[:, :, reg_offset:, reg_offset:] if reg_offset > 0 else A_full

                hop1_bind_sum[loc] += A[:, :, h1_val_pos, h1_key_pos].mean(dim=-1).sum(dim=0).double()
                hop2_bind_sum[loc] += A[:, :, h2_val_pos, h2_key_pos].mean(dim=-1).sum(dim=0).double()
                hop1_ret_sum[loc] += (A[:, :, q_pos, h1_val_pos] * m1_w.unsqueeze(1)).sum(dim=-1).sum(dim=0).double()
                hop2_ret_sum[loc] += (A[:, :, q_pos, h2_val_pos] * m2_w.unsqueeze(1)).sum(dim=-1).sum(dim=0).double()
            total_n += bs
    finally:
        for h in handles:
            h.remove()
        backbone.attn_impl = old_impl
        for cfg, prev in saved_cfgs:
            cfg._attn_implementation = prev
        if was_training:
            model.train()

    rows = [
        {
            "layer": int(gL),
            "head": int(h),
            "hop1_bind": float(hop1_bind_sum[loc, h].item() / total_n),
            "hop2_bind": float(hop2_bind_sum[loc, h].item() / total_n),
            "hop1_ret": float(hop1_ret_sum[loc, h].item() / total_n),
            "hop2_ret": float(hop2_ret_sum[loc, h].item() / total_n),
            "english_induction": float(eng_map[(gL, h)]["induction"]),
            "english_prev_token": float(eng_map[(gL, h)]["prev_token"]),
            "english_dup_token": float(eng_map[(gL, h)]["dup_token"]),
            "english_entropy": float(eng_map[(gL, h)]["entropy"]),
        }
        for loc, gL in enumerate(backbone.layer_indices)
        for h in range(n_heads)
    ]
    return {
        "task_kind": "multihop_2hop",
        "length": int(length),
        "n_samples": int(total_n),
        "seed": int(seed),
        "layer_indices": [int(L) for L in backbone.layer_indices],
        "n_heads_total": len(rows),
        "correlations": {
            "english_prev_token_vs_hop1_bind": _spearman_perm(
                [r["english_prev_token"] for r in rows], [r["hop1_bind"] for r in rows],
                2000, derive_seed(f"perm::mh_h1_bind::{seed}"),
            ),
            "english_prev_token_vs_hop2_bind": _spearman_perm(
                [r["english_prev_token"] for r in rows], [r["hop2_bind"] for r in rows],
                2000, derive_seed(f"perm::mh_h2_bind::{seed}"),
            ),
            "english_induction_vs_hop1_ret": _spearman_perm(
                [r["english_induction"] for r in rows], [r["hop1_ret"] for r in rows],
                2000, derive_seed(f"perm::mh_h1_ret::{seed}"),
            ),
            "english_induction_vs_hop2_ret": _spearman_perm(
                [r["english_induction"] for r in rows], [r["hop2_ret"] for r in rows],
                2000, derive_seed(f"perm::mh_h2_ret::{seed}"),
            ),
        },
        "top_k_overlap": {
            "english_prev_token_vs_hop1_bind": top_k_overlap(rows, rows, "english_prev_token", "hop1_bind"),
            "english_prev_token_vs_hop2_bind": top_k_overlap(rows, rows, "english_prev_token", "hop2_bind"),
            "english_induction_vs_hop1_ret": top_k_overlap(rows, rows, "english_induction", "hop1_ret"),
            "english_induction_vs_hop2_ret": top_k_overlap(rows, rows, "english_induction", "hop2_ret"),
        },
        "top_10_hop1_ret": sorted(rows, key=lambda r: (-r["hop1_ret"], r["layer"], r["head"]))[:10],
        "top_10_hop2_ret": sorted(rows, key=lambda r: (-r["hop2_ret"], r["layer"], r["head"]))[:10],
        "heads": rows,
    }


# ---------------------------------------------------------------------------
# 2b. Continuous-domain task attention alignment probe on FrozenHFSlice
# ---------------------------------------------------------------------------

@torch.no_grad()
def probe_continuous_task_attention(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    device: torch.device | str,
    task_kind: str,
    length: int = 32,
    n_samples: int = 64,
    batch_size: int = 16,
    seed: int = 23456,
) -> dict[str, Any]:
    """Correlate English head scores with continuous-domain (C1/Real Tabular or C2 LDS) attention patterns."""
    if task_kind == "multihop_2hop":
        return probe_multihop_attention_alignment(
            model=model,
            task=task,
            english_probe=english_probe,
            device=device,
            length=length,
            n_samples=n_samples,
            batch_size=batch_size,
            seed=seed,
        )
    if task_kind not in ("c1_linear", "real_tabular", "c2_lds"):
        raise ValueError(
            f"Unsupported task_kind: {task_kind!r}; expected 'c1_linear', 'real_tabular', 'c2_lds', or 'multihop_2hop'"
        )
    if length < 4 or n_samples < 1 or batch_size < 1:
        raise ValueError(f"Invalid args: length={length}, n_samples={n_samples}, batch_size={batch_size}")

    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    eng_map = {(int(h["layer"]), int(h["head"])): h for h in english_probe["heads"]}
    n_layers = len(backbone.layers)
    n_heads, _ = _attn_head_spec(_get_layer_attention(backbone.layers[0]))
    for loc, gL in enumerate(backbone.layer_indices):
        if _attn_head_spec(_get_layer_attention(backbone.layers[loc]))[0] != n_heads:
            raise ValueError(f"Mismatched n_heads at slice layer {gL}")
        for h in range(n_heads):
            if (gL, h) not in eng_map:
                raise KeyError(f"Missing head (layer={gL}, head={h}) in english_probe")

    is_c1 = task_kind in ("c1_linear", "real_tabular")
    expected_T = (2 * length + 1) if is_c1 else (length + 1)
    q_start = length // 2
    n_q = length - q_start
    d = int(task.d)

    if is_c1:
        seq_metrics = ("y_to_x_bind", "x_to_prev_y")
        q_metrics = (
            "y_slot_mass",
            "y_slot_dot_spearman",
            "y_slot_cos_spearman",
            "y_slot_abs_dot_spearman",
            "y_slot_raw_awcos",
            "x_slot_dot_spearman",
            "x_slot_raw_awcos",
        )
        idx_y = torch.arange(2, 2 * length + 1, 2)
        idx_x = torch.arange(1, 2 * length, 2)
        idx_x_ctrl = torch.arange(3, 2 * length, 2)
        idx_prev_y = torch.arange(2, 2 * length - 1, 2)
    else:
        seq_metrics = ("trans_bind",)
        q_metrics = (
            "state_slot_mass",
            "shifted_dot_spearman",
            "shifted_cos_spearman",
            "shifted_abs_dot_spearman",
            "shifted_raw_awcos",
            "unshifted_dot_spearman",
            "unshifted_raw_awcos",
        )
        idx_cur = torch.arange(2, length + 1)
        idx_prev = torch.arange(1, length)

    accum: dict[str, Tensor] = {
        k: torch.zeros(n_layers, n_heads, dtype=torch.float64)
        for k in (*seq_metrics, *q_metrics)
    }

    reg_offset = int(getattr(model, "num_registers", 0))
    captured: list[Tensor | None] = [None] * n_layers
    handles: list[Any] = []
    old_impl = backbone.attn_impl
    saved_cfgs = _set_eager_configs([_get_layer_attention(lyr).config for lyr in backbone.layers])
    was_training = model.training
    backbone.attn_impl = "eager"  # Ensures FrozenHFSlice builds explicit 4D causal mask.
    model.eval()

    total_n = 0
    checked_causal = False
    try:
        for loc, lyr in enumerate(backbone.layers):
            def _hook(_m, _i, out, _loc=loc):
                if not isinstance(out, tuple) or len(out) < 2 or out[1] is None:
                    raise RuntimeError(f"Layer local_idx={_loc} did not return eager attn_weights")
                captured[_loc] = out[1].detach().float().cpu()
            handles.append(_get_layer_attention(lyr).register_forward_hook(_hook))

        n_batches = max(1, math.ceil(n_samples / batch_size))
        for bi in range(n_batches):
            bs = min(batch_size, n_samples - bi * batch_size)
            if bs <= 0:
                break
            raw = task.sample(bs, length, seed=derive_seed(f"cont_attn::{task_kind}::{seed}::{length}::{bi}"))
            T = raw.inputs.shape[1]
            if T != expected_T:
                raise ValueError(f"Unexpected sequence length T={T} for task_kind={task_kind}, length={length} (expected {expected_T})")

            for loc in range(n_layers):
                captured[loc] = None
            _ = model(TaskBatch(raw.inputs.to(device), raw.targets.to(device), raw.mask.to(device), raw.length))

            if is_c1:
                xs = raw.inputs[:, 1 : 2 * length + 1 : 2, :d].detach().cpu().double()  # [B, L, d]
            else:
                xs = raw.inputs[:, 1:, :d].detach().cpu().double()  # [B, L, d]
            dot_mat = torch.bmm(xs, xs.transpose(-1, -2))  # [B, L, L]
            xs_norm = xs / xs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_mat = torch.bmm(xs_norm, xs_norm.transpose(-1, -2))  # [B, L, L]
            abs_dot_mat = dot_mat.abs()

            expected_T_attn = reg_offset + T
            for loc in range(n_layers):
                A_raw = captured[loc]
                captured[loc] = None
                if A_raw is None or A_raw.shape != (bs, n_heads, expected_T_attn, expected_T_attn):
                    raise RuntimeError(f"Bad captured attention shape at local layer {loc}")
                if not checked_causal:
                    if torch.triu(A_raw, diagonal=1).abs().max().item() > 1e-4:
                        raise RuntimeError("Captured continuous task attention is non-causal (missing causal mask)")
                    checked_causal = True
                A = (A_raw[:, :, reg_offset:, reg_offset:] if reg_offset > 0 else A_raw).double()

                if is_c1:
                    accum["y_to_x_bind"][loc] += A[:, :, idx_y, idx_x].mean(dim=-1).sum(dim=0)
                    accum["x_to_prev_y"][loc] += A[:, :, idx_x_ctrl, idx_prev_y].mean(dim=-1).sum(dim=0)
                    for t in range(q_start, length):
                        q_pos = 2 * t + 1
                        A_y = A[:, :, q_pos, 2 : 2 * t + 1 : 2]  # [B, H, t]
                        A_x = A[:, :, q_pos, 1 : 2 * t : 2]      # [B, H, t]
                        dots = dot_mat[:, t, :t].unsqueeze(1).expand_as(A_y)
                        coss = cos_mat[:, t, :t].unsqueeze(1).expand_as(A_y)
                        abs_dots = abs_dot_mat[:, t, :t].unsqueeze(1).expand_as(A_y)

                        accum["y_slot_mass"][loc] += A_y.sum(dim=-1).sum(dim=0)
                        accum["y_slot_dot_spearman"][loc] += _spearman_batched_last_dim(A_y, dots).sum(dim=0)
                        accum["y_slot_cos_spearman"][loc] += _spearman_batched_last_dim(A_y, coss).sum(dim=0)
                        accum["y_slot_abs_dot_spearman"][loc] += _spearman_batched_last_dim(A_y, abs_dots).sum(dim=0)
                        accum["y_slot_raw_awcos"][loc] += (A_y * coss).sum(dim=-1).sum(dim=0)
                        accum["x_slot_dot_spearman"][loc] += _spearman_batched_last_dim(A_x, dots).sum(dim=0)
                        accum["x_slot_raw_awcos"][loc] += (A_x * coss).sum(dim=-1).sum(dim=0)
                else:
                    accum["trans_bind"][loc] += A[:, :, idx_cur, idx_prev].mean(dim=-1).sum(dim=0)
                    for t in range(q_start, length):
                        q_pos = t + 1
                        A_s = A[:, :, q_pos, 2 : t + 1]  # [B, H, t-1], slots k=2..t holding x_{k-1} bound with x_{k-2}
                        sh_dots = dot_mat[:, t, : t - 1].unsqueeze(1).expand_as(A_s)
                        sh_coss = cos_mat[:, t, : t - 1].unsqueeze(1).expand_as(A_s)
                        sh_abs_dots = abs_dot_mat[:, t, : t - 1].unsqueeze(1).expand_as(A_s)
                        un_dots = dot_mat[:, t, 1:t].unsqueeze(1).expand_as(A_s)
                        un_coss = cos_mat[:, t, 1:t].unsqueeze(1).expand_as(A_s)

                        accum["state_slot_mass"][loc] += A_s.sum(dim=-1).sum(dim=0)
                        accum["shifted_dot_spearman"][loc] += _spearman_batched_last_dim(A_s, sh_dots).sum(dim=0)
                        accum["shifted_cos_spearman"][loc] += _spearman_batched_last_dim(A_s, sh_coss).sum(dim=0)
                        accum["shifted_abs_dot_spearman"][loc] += _spearman_batched_last_dim(A_s, sh_abs_dots).sum(dim=0)
                        accum["shifted_raw_awcos"][loc] += (A_s * sh_coss).sum(dim=-1).sum(dim=0)
                        accum["unshifted_dot_spearman"][loc] += _spearman_batched_last_dim(A_s, un_dots).sum(dim=0)
                        accum["unshifted_raw_awcos"][loc] += (A_s * un_coss).sum(dim=-1).sum(dim=0)
            total_n += bs
    finally:
        for h in handles:
            h.remove()
        backbone.attn_impl = old_impl
        for cfg, prev in saved_cfgs:
            cfg._attn_implementation = prev
        if was_training:
            model.train()

    q_denom = float(total_n * n_q)
    seq_denom = float(total_n)
    rows: list[dict[str, Any]] = []
    for loc, gL in enumerate(backbone.layer_indices):
        for h in range(n_heads):
            eh = eng_map[(gL, h)]
            row: dict[str, Any] = {
                "layer": int(gL),
                "head": int(h),
                "english_induction": float(eh["induction"]),
                "english_prev_token": float(eh["prev_token"]),
                "english_dup_token": float(eh["dup_token"]),
                "english_entropy": float(eh["entropy"]),
            }
            for k in seq_metrics:
                row[k] = float(accum[k][loc, h].item() / seq_denom)
            for k in q_metrics:
                row[k] = float(accum[k][loc, h].item() / q_denom)
            if is_c1:
                row["y_slot_norm_awcos"] = float(row["y_slot_raw_awcos"] / max(row["y_slot_mass"], 1e-8))
            else:
                row["shifted_norm_awcos"] = float(row["shifted_raw_awcos"] / max(row["state_slot_mass"], 1e-8))
            rows.append(row)

    if is_c1:
        correlations = {
            "english_prev_token_vs_y_to_x_bind": _spearman_perm(
                [r["english_prev_token"] for r in rows], [r["y_to_x_bind"] for r in rows],
                2000, derive_seed(f"perm::c1_bind::{seed}"),
            ),
            "english_induction_vs_y_slot_raw_awcos": _spearman_perm(
                [r["english_induction"] for r in rows], [r["y_slot_raw_awcos"] for r in rows],
                2000, derive_seed(f"perm::c1_raw_awcos::{seed}"),
            ),
            "english_induction_vs_y_slot_dot_spearman": _spearman_perm(
                [r["english_induction"] for r in rows], [r["y_slot_dot_spearman"] for r in rows],
                2000, derive_seed(f"perm::c1_dot_sp::{seed}"),
            ),
            "english_induction_vs_y_slot_cos_spearman": _spearman_perm(
                [r["english_induction"] for r in rows], [r["y_slot_cos_spearman"] for r in rows],
                2000, derive_seed(f"perm::c1_cos_sp::{seed}"),
            ),
            "english_dup_token_vs_x_slot_raw_awcos": _spearman_perm(
                [r["english_dup_token"] for r in rows], [r["x_slot_raw_awcos"] for r in rows],
                2000, derive_seed(f"perm::c1_dup_x::{seed}"),
            ),
        }
        top10_ind = sorted(rows, key=lambda r: (-r["y_slot_raw_awcos"], r["layer"], r["head"]))[:10]
        top10_bind = sorted(rows, key=lambda r: (-r["y_to_x_bind"], r["layer"], r["head"]))[:10]
        top_k_overlaps = {
            "english_prev_token_vs_y_to_x_bind": top_k_overlap(rows, rows, "english_prev_token", "y_to_x_bind"),
            "english_induction_vs_y_slot_raw_awcos": top_k_overlap(rows, rows, "english_induction", "y_slot_raw_awcos"),
            "english_induction_vs_y_slot_dot_spearman": top_k_overlap(rows, rows, "english_induction", "y_slot_dot_spearman"),
            "english_induction_vs_y_slot_cos_spearman": top_k_overlap(rows, rows, "english_induction", "y_slot_cos_spearman"),
            "english_dup_token_vs_x_slot_raw_awcos": top_k_overlap(rows, rows, "english_dup_token", "x_slot_raw_awcos"),
        }
    else:
        correlations = {
            "english_prev_token_vs_trans_bind": _spearman_perm(
                [r["english_prev_token"] for r in rows], [r["trans_bind"] for r in rows],
                2000, derive_seed(f"perm::c2_bind::{seed}"),
            ),
            "english_induction_vs_shifted_raw_awcos": _spearman_perm(
                [r["english_induction"] for r in rows], [r["shifted_raw_awcos"] for r in rows],
                2000, derive_seed(f"perm::c2_raw_awcos::{seed}"),
            ),
            "english_induction_vs_shifted_dot_spearman": _spearman_perm(
                [r["english_induction"] for r in rows], [r["shifted_dot_spearman"] for r in rows],
                2000, derive_seed(f"perm::c2_dot_sp::{seed}"),
            ),
            "english_induction_vs_shifted_cos_spearman": _spearman_perm(
                [r["english_induction"] for r in rows], [r["shifted_cos_spearman"] for r in rows],
                2000, derive_seed(f"perm::c2_cos_sp::{seed}"),
            ),
            "english_dup_token_vs_unshifted_raw_awcos": _spearman_perm(
                [r["english_dup_token"] for r in rows], [r["unshifted_raw_awcos"] for r in rows],
                2000, derive_seed(f"perm::c2_dup_un::{seed}"),
            ),
        }
        top10_ind = sorted(rows, key=lambda r: (-r["shifted_raw_awcos"], r["layer"], r["head"]))[:10]
        top10_bind = sorted(rows, key=lambda r: (-r["trans_bind"], r["layer"], r["head"]))[:10]
        top_k_overlaps = {
            "english_prev_token_vs_trans_bind": top_k_overlap(rows, rows, "english_prev_token", "trans_bind"),
            "english_induction_vs_shifted_raw_awcos": top_k_overlap(rows, rows, "english_induction", "shifted_raw_awcos"),
            "english_induction_vs_shifted_dot_spearman": top_k_overlap(rows, rows, "english_induction", "shifted_dot_spearman"),
            "english_induction_vs_shifted_cos_spearman": top_k_overlap(rows, rows, "english_induction", "shifted_cos_spearman"),
            "english_dup_token_vs_unshifted_raw_awcos": top_k_overlap(rows, rows, "english_dup_token", "unshifted_raw_awcos"),
        }

    return {
        "task_kind": task_kind,
        "length": int(length),
        "n_samples": int(total_n),
        "seed": int(seed),
        "layer_indices": [int(L) for L in backbone.layer_indices],
        "n_heads_total": len(rows),
        "correlations": correlations,
        "top_k_overlap": top_k_overlaps,
        "top10_induction_heads": top10_ind,
        "top10_bind_heads": top10_bind,
        "heads": rows,
    }


# ---------------------------------------------------------------------------
# 3. Causal GQA-safe fp32 o_proj head ablation
# ---------------------------------------------------------------------------

def _extract_primary_metric(model: nn.Module, metrics: dict[str, float]) -> tuple[str, float]:
    loss_kind = getattr(model, "loss_kind", None)
    if loss_kind == "mse" or "mse_second_half" in metrics:
        for key in ("mse_second_half", "mse", "loss"):
            if key in metrics:
                return key, float(metrics[key])
    elif loss_kind == "ce_groups" or "slot_err_second_half" in metrics:
        for key in ("slot_err_second_half", "slot_err", "loss"):
            if key in metrics:
                return key, float(metrics[key])
    elif "bit_err" in metrics:
        return "bit_err", float(metrics["bit_err"])
    raise KeyError(f"Unrecognized eval metrics keys: {sorted(metrics.keys())}")


def _sample_layer_entropy_matched(
    top_k: list[dict[str, Any]],
    slice_heads: list[dict[str, Any]],
    excluded: set[tuple[int, int]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for h in slice_heads:
        if (h["layer"], h["head"]) not in excluded:
            by_layer.setdefault(h["layer"], []).append(h)
    top_set = {(h["layer"], h["head"]) for h in top_k}
    targets = list(top_k)
    rng.shuffle(targets)
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[tuple[int, int]] = set()
    for t in targets:
        L = t["layer"]
        cands = [h for h in by_layer.get(L, []) if (h["layer"], h["head"]) not in chosen_ids]
        if not cands:
            cands = [h for h in slice_heads if (h["layer"], h["head"]) not in excluded | chosen_ids]
        if not cands:
            cands = [h for h in slice_heads if h["layer"] == L and (h["layer"], h["head"]) not in chosen_ids | top_set]
        if not cands:
            cands = [h for h in slice_heads if (h["layer"], h["head"]) not in chosen_ids | top_set]
        if not cands:
            raise RuntimeError(f"No candidate head available for layer-entropy matched sampling at layer {L}")
        cands.sort(key=lambda h: (abs(h["entropy"] - t["entropy"]), h["layer"], h["head"]))
        pool = cands[: max(1, min(len(cands), max(5, len(cands) // 3)))]
        diffs = [abs(h["entropy"] - t["entropy"]) for h in pool]
        temp = max(diffs[len(diffs) // 2], 1e-3)
        pick = rng.choices(pool, weights=[math.exp(-d / temp) for d in diffs], k=1)[0]
        chosen.append(pick)
        chosen_ids.add((pick["layer"], pick["head"]))
    return chosen


@torch.no_grad()
def run_causal_head_ablation(
    model: nn.Module,
    task: Any,
    english_probe: dict[str, Any],
    eval_lengths: list[int],
    device: torch.device | str,
    ks: tuple[int, ...] = (1, 2, 4, 8, 16),
    n_rand_draws: int = 10,
    eval_samples: int = 256,
    eval_batch_size: int = 64,
    ablation_modes: tuple[str, ...] = ("zero", "mean"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run GQA-safe fp32 ``o_proj`` pre-hook head ablations (zero & mean) on ``FrozenHFSlice``.

    Evaluates baseline, ``all_heads`` sanity check, top English functional head groups,
    bottom induction control, and ``layer_entropy_matched_rand`` controls across ``ks``.
    Works seamlessly for both BCE (``bit_err``) and MSE (``mse_second_half``) models.
    """
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, FrozenHFSlice):
        raise TypeError(f"Expected model.backbone to be FrozenHFSlice, got {type(backbone).__name__}")
    if not eval_lengths or eval_samples < 1 or n_rand_draws < 1:
        raise ValueError(f"Invalid eval_lengths={eval_lengths}, eval_samples={eval_samples}, n_rand_draws={n_rand_draws}")
    if any(m not in ("zero", "mean") for m in ablation_modes):
        raise ValueError(f"Unsupported ablation_modes: {ablation_modes}")

    n_layers = len(backbone.layers)
    layer_specs = [_attn_head_spec(_get_layer_attention(lyr)) for lyr in backbone.layers]
    n_heads = layer_specs[0][0]
    for loc, (nh, _) in enumerate(layer_specs[1:], start=1):
        if nh != n_heads:
            raise ValueError(
                f"Heterogeneous n_heads across slice layers: layer {backbone.layer_indices[loc]} has {nh} vs {n_heads}"
            )
    head_dims = [hd for _, hd in layer_specs]
    if int(english_probe["n_heads"]) != n_heads:
        raise ValueError(f"english_probe n_heads ({english_probe['n_heads']}) != backbone ({n_heads})")

    local_of_global = {int(g): loc for loc, g in enumerate(backbone.layer_indices)}
    slice_heads = [h for h in english_probe["heads"] if int(h["layer"]) in local_of_global]
    if len(slice_heads) != n_layers * n_heads:
        raise ValueError(f"Expected {n_layers * n_heads} slice heads in english_probe, got {len(slice_heads)}")
    if any(k < 1 or k > len(slice_heads) for k in ks):
        raise ValueError(f"Invalid k in ks={ks} for {len(slice_heads)} slice heads")

    eval_batches: dict[int, list[TaskBatch]] = {
        int(L): [
            task.sample(min(eval_batch_size, eval_samples - bi * eval_batch_size), int(L), seed=derive_seed(f"ablate_eval::{seed}::{L}::{bi}"))
            for bi in range(max(1, math.ceil(eval_samples / eval_batch_size)))
            if eval_samples - bi * eval_batch_size > 0
        ]
        for L in eval_lengths
    }

    dev = torch.device(device)
    was_training = model.training
    model.eval()
    metric_box: list[str] = []

    def _eval_once() -> dict[str, float]:
        out: dict[str, float] = {}
        for L in eval_lengths:
            tot_v, tot_n = 0.0, 0
            for raw in eval_batches[int(L)]:
                loss, m = model(TaskBatch(raw.inputs.to(dev), raw.targets.to(dev), raw.mask.to(dev), raw.length))
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite eval loss at length={L}: {loss.item()}")
                mname, mval = _extract_primary_metric(model, m)
                if not metric_box:
                    metric_box.append(mname)
                bs = raw.inputs.shape[0]
                tot_v += mval * bs
                tot_n += bs
            out[str(L)] = tot_v / max(tot_n, 1)
        return out

    try:
        mean_sums = [torch.zeros(n_heads, head_dims[loc], dtype=torch.float64) for loc in range(n_layers)]
        mean_counts = [0] * n_layers
        cache_handles: list[Any] = []
        if "mean" in ablation_modes:
            for loc, lyr in enumerate(backbone.layers):
                hd_loc = head_dims[loc]
                def _cache_pre(_m, args, _loc=loc, _hd=hd_loc):
                    x = args[0]
                    B, T, _ = x.shape
                    mean_sums[_loc] += x.detach().float().reshape(B, T, n_heads, _hd).sum(dim=(0, 1)).double().cpu()
                    mean_counts[_loc] += B * T
                cache_handles.append(_get_attn_o_proj(_get_layer_attention(lyr)).register_forward_pre_hook(_cache_pre))
        try:
            baseline = _eval_once()
        finally:
            for h in cache_handles:
                h.remove()

        mean_acts = [
            (mean_sums[loc] / max(mean_counts[loc], 1)).float().to(dev) if "mean" in ablation_modes else None
            for loc in range(n_layers)
        ]

        def _eval_ablate(head_list: list[dict[str, Any]], mode: str) -> dict[str, float]:
            by_loc: dict[int, list[int]] = {}
            for h in head_list:
                by_loc.setdefault(local_of_global[int(h["layer"])], []).append(int(h["head"]))
            handles: list[Any] = []
            try:
                for loc, h_idxs in by_loc.items():
                    idx_t = torch.tensor(sorted(set(h_idxs)), dtype=torch.long, device=dev)
                    mvec = mean_acts[loc]
                    hd_loc = head_dims[loc]
                    def _ablate_pre(_m, args, _idx=idx_t, _mv=mvec, _hd=hd_loc):
                        x = args[0]
                        B, T, D = x.shape
                        xf = x.float().reshape(B, T, n_heads, _hd).clone()
                        xf[:, :, _idx, :] = 0.0 if mode == "zero" else _mv[_idx].view(1, 1, -1, _hd)
                        return (xf.reshape(B, T, D).to(x.dtype),) + args[1:]
                    handles.append(_get_attn_o_proj(_get_layer_attention(backbone.layers[loc])).register_forward_pre_hook(_ablate_pre))
                return _eval_once()
            finally:
                for h in handles:
                    h.remove()

        ind_desc = sorted(slice_heads, key=lambda h: (-h["induction"], h["layer"], h["head"]))
        prev_desc = sorted(slice_heads, key=lambda h: (-h["prev_token"], h["layer"], h["head"]))
        dup_desc = sorted(slice_heads, key=lambda h: (-h["dup_token"], h["layer"], h["head"]))
        ind_asc = list(reversed(ind_desc))

        all_heads_res: dict[str, dict[str, float]] = {}
        ablations_res: dict[str, dict[str, Any]] = {}
        for mode in ablation_modes:
            all_heads_res[mode] = _eval_ablate(slice_heads, mode)
            ablations_res[mode] = {}
            for k in ks:
                top_ind = ind_desc[:k]
                groups: dict[str, list[dict[str, Any]]] = {
                    "top_induction": top_ind,
                    "top_prev_token": prev_desc[:k],
                    "top_dup_token": dup_desc[:k],
                    "bottom_induction": ind_asc[:k],
                }
                if k >= 2:
                    picked = list(ind_desc[: (k + 1) // 2])
                    seen = {(h["layer"], h["head"]) for h in picked}
                    for h in prev_desc:
                        if len(picked) >= k:
                            break
                        if (h["layer"], h["head"]) not in seen:
                            picked.append(h)
                            seen.add((h["layer"], h["head"]))
                    groups["top_ind_plus_prev"] = picked

                k_out = {
                    gname: {
                        "per_length": _eval_ablate(glist, mode),
                        "heads": [[int(h["layer"]), int(h["head"])] for h in glist],
                        "mean_entropy": float(sum(h["entropy"] for h in glist) / len(glist)),
                    }
                    for gname, glist in groups.items()
                }
                excl = {(int(h["layer"]), int(h["head"])) for h in ind_desc[: max(16, k)]}
                draws, draw_ents = [], []
                for d in range(n_rand_draws):
                    rng = random.Random(derive_seed(f"rand_ablate::{seed}::{mode}::{k}::{d}"))
                    rh = _sample_layer_entropy_matched(top_ind, slice_heads, excl, rng)
                    draws.append(_eval_ablate(rh, mode))
                    draw_ents.append(sum(h["entropy"] for h in rh) / len(rh))

                mean_d, std_d = {}, {}
                for L in eval_lengths:
                    lk = str(L)
                    vals = [dr[lk] for dr in draws]
                    mu = sum(vals) / len(vals)
                    var = sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
                    mean_d[lk], std_d[lk] = float(mu), float(math.sqrt(var))

                k_out["layer_entropy_matched_rand"] = {
                    "mean": mean_d,
                    "std": std_d,
                    "draws": draws,
                    "mean_entropy": float(sum(draw_ents) / max(len(draw_ents), 1)),
                }
                ablations_res[mode][str(k)] = k_out
    finally:
        if was_training:
            model.train()

    return {
        "metric": metric_box[0] if metric_box else "unknown",
        "eval_lengths": [int(L) for L in eval_lengths],
        "eval_samples": int(eval_samples),
        "layer_indices": [int(L) for L in backbone.layer_indices],
        "n_heads_per_layer": n_heads,
        "head_dim": head_dims[0] if len(set(head_dims)) == 1 else None,
        "head_dims_per_layer": head_dims,
        "baseline": baseline,
        "all_heads": all_heads_res,
        "ablations": ablations_res,
    }
