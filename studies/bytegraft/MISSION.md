# BYTEGRAFT: the mission, how we work, the words we use

Read this before any other file in this study. Every document, script comment, message to the editor, and journal
entry follows it.

## The mission

Two checkpoints of the same byte-level language model differ in one skill. `allenai/Bolmo-1B` can edit text at the
word and character level: delete, insert, substitute, swap, spell. `allenai/Bolmo-1B-Stage1` mostly cannot. On our
twelve tasks the gap is 30 points of accuracy (23.8 against 54.3 on 1,200 items, preliminary read of 2026-11-07,
`results/bytegraft/look2/1/twin/out/metrics.json`).

We want to give the earlier checkpoint that skill by changing as few of its weights as possible, with the changes
chosen and written by a language-model agent that reads a map of the model's neurons. The agent is the method.
Gradient descent is the comparison it has to beat on the size of the change at equal accuracy, and the agent may use
gradient descent as a tool. The change must leave what the model already does on ordinary text intact, and every
changed neuron must come with a stated reason.

Why it matters. If an agent can read a model neuron by neuron and write a small, explained change that installs a
skill, then interpretability has a practical product: programming weights directly. The clean-neuron result
(Cammarata, 2026) says neurons are already the right units to work with. The bitter lesson of interpretability says
an agent plus engineering will beat a clever decomposition. We intend to be among the first to show both with a
measured win, and to learn, along the way, how a skill is laid out in weights.

## How we work

1. **We look for openings, not only for errors.** A check that fails is a measurement. We write down what it
   measured and what the thing is still good for. A doubt about a result is written as the measurement that would
   settle it, never as a reason to drop the idea.
2. **Anything we did not predict is written down the moment we see it**, with the cheapest test that would tell us
   what it is. That test runs in the same round, before the planned next step, whenever the planned step can wait.
   The unexpected is where the gems are.
3. **Every job, pass or fail, leaves a lesson line that the next job reads.** Every run's data is kept whole, so it
   can be analysed later in ways we have not thought of yet.
4. **No "not possible".** When something does not work we say what did not work, at what size and budget, and what
   we try next.
5. **No bug reaches a claim.** A new instrument first shows its output on an item where we know the right answer,
   beside that answer, before its numbers are used. Every scored number is stored beside one item it got right and
   one it got wrong, with the prompt and the output. Every number written into the plan is marked measured, with
   its file and key, or assumed, with the job that will measure it.
6. **Plain words.** We say what a thing is. When the field has a term, we use the field's term. We do not coin
   terms, and we do not use a word that could mean several things.

## The words we use

| instead of | we say |
|---|---|
| gate, G-TWIN gate, offline gate | the check that must pass before X counts; name the check: the agreement check, the offline run |
| null, null baseline, null model | the comparison, named: random neurons of the same count; the seed-to-seed spread; chance |
| void, voided | does not count; cancelled |
| verdict | pass or fail; the outcome of the check |
| sealed, unblind | held out; scored once |
| freeze, frozen | fixed before the data was seen; pre-registered |
| twin | the teacher-forced scorer |
| scout | the known-answer run (R1) |
| surgeon, surgery | the editor; editing weights |
| the look, look reads | the preliminary measurements |
| season | rounds 1 to 5, the rounds that share one held-out set |
| rung | patch size |
| the Keep curve | accuracy against neurons kept |
| pole (of a neuron) | sign |
| route, route hypothesis | circuit (the field's term) |
| kill condition | stop rule |
| lease, reaper | the renewal; the scheduled stop |
| bank mount | the editor's data folder |
| board | the results table |
| ledger | record, log |
| damage, performance | the measure by name: accuracy on the twelve tasks, loss on ordinary text |

Code identifiers, file names, S3 paths, metrics keys and git tags keep their names. Prose, comments, docstrings,
the goal text, the messages the editor reads, and anything printed use the words on the right. A label such as G, C,
S50 or P0 is defined once, in the glossary at the top of SPEC.md, with its unit, and is used only after that.

## The words that bind (2026-11-08)

"I realized Opus and Claude models are really good at squashing scientific imprecision. But often it also squashes
rare opportunities and misses great opportunities. Let's make sure in this research we do not do that. We always
have to be open and always make sure that we seek out opportunities and are always in a problem-solving mindset.
Every single thing is a lesson to be learned for the next thing."

"Success means, if there is any tiny opportunity, finding it. Success means following our curiosity and
interestingness and stumbling upon gems that we did or did not expect. Success means not having any bugs and wrong
assumptions. Success means not getting stuck in the weeds and getting lost in language and terms."
