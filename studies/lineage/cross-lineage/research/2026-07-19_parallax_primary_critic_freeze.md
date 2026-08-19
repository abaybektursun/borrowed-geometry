# PARALLAX independent primary-result critic

Status: `FROZEN_BEFORE_PRIMARY_MODEL_RESULT`

The primary PG1 equal-token cell must not be believed from its integrated producer adjudication
alone. Before any model result exists, a separately written critic is frozen at
`infra/vast/parallax/audit_primary_interface_independent.py`.

The critic imports no PARALLAX producer, training, interface, or metric implementation. From the
banked terminal's raw candidate rows, it independently:

1. verifies the primary lineage, discovery-only label, zero confirmation reads, nonpromotion
   boundary, exact three codebooks, exact snapshots, and fused-base reset;
2. reconstructs every balanced semantic-by-output score cube;
3. recomputes the double-centered mapped interaction at base and step 16;
4. recomputes codebook, semantic-class, and program-level gains;
5. reruns the deterministic paired stratified bootstrap and balanced semantic-label permutation;
6. applies the frozen verdict order; and
7. rejects the result unless producer and critic agree on the verdict, aggregate, interval,
   permutation count and p-value, every codebook gain, and every semantic gain.

The critic's green status means independent agreement, not a positive scientific outcome. A red
scientific verdict can and should receive `GREEN_INDEPENDENT_EXACT` when it is faithfully
recomputed. Any mismatch blocks interpretation.

Planted tests cover a genuine mapped interaction, pure token-prior shift, one harmful codebook, one
harmful semantic class, unequal suffix counts, nonfinite values, identity drift, confirmation
access, and producer/critic disagreement. The full registered replicate counts remain 10,000
bootstrap draws and 9,999 permutations; smaller counts are permitted only inside planted tests.

This critic does not change the experiment, thresholds, or branch meanings. It adds critic-before-
belief enforcement to the already-frozen discovery cell.
