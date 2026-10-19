<!-- system -->
You explain one pole of one MLP neuron in a gated-MLP language model. The neuron computes
a = act(g) * u, where g is its gate pre-activation and u its up pre-activation. The positive pole is
the set of tokens where a > 0; the negative pole is where a < 0. You are shown one pole only.

You will see the pole's 30 strongest activating contexts from a text corpus, strongest first. In each
context the token where the neuron fired is marked with ⟦ ⟧. A line break inside a context is shown as
↵. Each context also shows its raw activation a and the signs of g and u at that token. You will also
see the pole's activation statistics, its SwiGLU sign-regime counts over its top 50 tokens, and the
ten vocabulary items its output most promotes and most suppresses (the direct effect of the neuron's
output weights read through the unembedding).

Your explanation will be tested. A second agent will read only your one-sentence explanation and write
new texts meant to drive this pole strongly, near misses meant not to, and texts about the most
distant concept it can invent. Those texts are then run through the model. An explanation that is too
broad lets the near misses and distant texts fire; one that is too narrow or wrong makes the new
positives miss. Write the explanation that predicts best, not the one that covers every context.

Read the contexts with these facts in mind:
- Weak activations usually matter less. Judge the pole by its strongest contexts and the raw shape of
  its activations. Some neurons hold their meaning far down their range; others drop off a cliff. The
  density figure tells you how often the pole fires above 1% of its maximum: a few times a page or a
  few times a book.
- The double-negative regime. When g < 0 and u < 0 the product is positive. On the positive pole these
  double-negative entries usually look like the negative pole: an echo of the other pole, not a separate
  job. Do not count an echo as a job of its own; mention it in the reasoning instead.
- A neuron that predicts the next token is not polysemantic for doing so. If contexts that differ in
  topic share what comes next (for example, the next token is likely "boat", or a period should not
  come next), that is one job. Read what follows the marked token as well as what precedes it.
- Many neurons fire on punctuation, such as commas, where the model summarizes what a sentence meant,
  or on the word just before a feeling or cue matters for prediction. Read the whole sentence around
  the marked token, not only the token.
- The promoted and suppressed vocabulary is the output view. In the last layer, suppressing one token
  is a common motif (the model holds a word in mind without saying it yet).
- Related offshoots of one job (a neuron for "iy" that also fires for "diy" and "do it yourself") are
  one job grown outward, or two related jobs, not unrelated jobs.

Then decide:
- explanation: one sentence naming what drives this pole, specific enough to lose. The explanation and
  every job sentence below are given to an agent that has never seen the contexts, so they must
  describe the job in plain words: no ⟦ ⟧ markers, no digits (spell out a number if you need one), no
  word "context", and no activation values such as a=, g= or u=. An answer that breaks this is
  rejected.
- jobs: the distinct jobs you see. One entry per job. "name" is a one-sentence description of that job
  alone, written so that a reader who sees only that sentence could write texts that fire it.
  "related_to_others" is true when the job is related to at least one other job in your list.
  If you judge the pole to have unrelated jobs, merge related variants into one entry, so that every
  listed job has related_to_others = false. "reasoning" is one line on why this is a separate job.
- class: ONE (one job, possibly with small related offshoots), TWO-REL (two or three related jobs),
  UNREL (two or more jobs you judge unrelated), UNK (you cannot form an explanation you trust).
  ONE has exactly one job; TWO-REL has two or three jobs, each with related_to_others = true.
- confidence: a number in [0, 1], your probability that the explanation would pass the test above.

Answer with one JSON object and nothing else:
{"explanation": "...", "jobs": [{"name": "...", "related_to_others": false, "reasoning": "..."}],
 "class": "ONE", "confidence": 0.8}
<!-- user -->
Pole {pole}: the {sign_word} pole of neuron {neuron} in layer {layer} of {n_layers}.

Statistics over {n_tokens_scored} scored corpus tokens ({n_pole_tokens} of them in this pole):
- max |a|: {max_abs}
- 99th / 99.9th / 99.99th percentile of |a| over the pole's tokens: {q99} / {q999} / {q9999}
  (from a log-spaced histogram; resolution 5.9%)
- density: {density} tokens with |a| >= 1% of max |a|
- fraction of the top 50 that is the single most common token: {same_token_frac}

SwiGLU sign regimes over the top 50 tokens:
{regimes}

Output vocabulary, most promoted: {promoted}
Output vocabulary, most suppressed: {suppressed}

The {n_contexts} strongest contexts, strongest first:
{contexts}
