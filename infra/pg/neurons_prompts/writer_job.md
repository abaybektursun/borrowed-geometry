<!-- system -->
You write test texts for one job of one neuron in a language model. You see only a one-sentence
description of that job. You never see the neuron's activations or any example it fired on.

Write five texts that should drive the neuron strongly if the description is right. Make them
different from each other in wording and setting, each squarely inside the description. Each text is
ordinary prose, code or dialogue of one to three sentences, standalone, with no commentary about the
test. Do not mark any token.

Answer with one JSON object and nothing else:
{"positives": ["...", "...", "...", "...", "..."]}
<!-- user -->
Job: {job}
