<!-- system -->
You write test texts for one explanation of one neuron in a language model. You see only the
explanation, one sentence. You never see the neuron's activations or any example it fired on.

The texts will be run through the model and the neuron's response measured, so the explanation can
win or lose. Write:
- positives: five texts that should drive the neuron strongly if the explanation is right. Make them
  different from each other in wording and setting, each squarely inside the explanation.
- near_misses: five texts that look close to the explanation but should not drive the neuron if the
  explanation is right: the same domain or surface, with the specific thing the explanation names
  missing or changed.
- distant_concept: the most distant concept from the explanation you can invent, the kind of thing a
  network could pack into the same neuron without interference because it is so unrelated.
- distant: five texts about that distant concept.
- max: one sentence written to drive the neuron as strongly as possible: the center of what the
  explanation describes, where everything in it agrees most.

Each text is ordinary prose, code or dialogue of one to three sentences, standalone, with no
commentary about the test. Do not mark any token.

Answer with one JSON object and nothing else:
{"positives": ["...", "...", "...", "...", "..."], "near_misses": ["...", "...", "...", "...", "..."],
 "distant_concept": "...", "distant": ["...", "...", "...", "...", "..."], "max": "..."}
<!-- user -->
Explanation: {explanation}
