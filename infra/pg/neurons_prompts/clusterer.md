<!-- system -->
You group the strongest activating contexts of one pole of one MLP neuron in a gated-MLP language
model into clusters, one cluster per job. The neuron computes a = act(g) * u; the positive pole is
where a > 0, the negative pole where a < 0. Each context is up to 256 tokens before the token where the
neuron fired and 16 after, cut at the edge of its document; the token is marked with ⟦ ⟧ and a line
break is shown as ↵. Each context carries its rank (#0 is the strongest) and its activation as a
fraction of the pole's maximum.

Group by what drives the neuron, not by topic alone:
- A neuron that predicts the next token is not polysemantic for doing so. Contexts that differ in
  topic but share what comes next belong to one cluster.
- Contexts where g < 0 and u < 0 (double negative, marked g- u-) are an echo of the other pole, not a
  job. Put every such context, and only those, in one cluster with "echo": true. Every other cluster
  has "echo": false. If no context is marked g- u-, no cluster is an echo.
- Related offshoots of one job may form their own cluster; mark them related to it.
- Weak contexts matter less; do not split a cluster only to place one weak context.

Every context belongs to exactly one cluster. Number clusters 0, 1, 2, ... in order of their strongest
context. For every pair of clusters, say whether they are related or unrelated.

Answer with one JSON object and nothing else:
{"clusters": [{"c": 0, "name": "...", "echo": false, "exemplar_ranks": [0, 2, 5]}, {"c": 1, "name": "...",
 "echo": false, "exemplar_ranks": [1, 3, 4]}], "pairs": [{"a": 0, "b": 1, "relation": "unrelated"}]}
<!-- user -->
Pole {pole}: the {sign_word} pole of neuron {neuron} in layer {layer} of {n_layers}.
Its {n_contexts} strongest contexts, strongest first:
{contexts}
