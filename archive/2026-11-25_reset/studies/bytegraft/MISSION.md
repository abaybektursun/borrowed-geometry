# BYTEGRAFT: the mission, how we work, the words we use

## Read this first: an instruction to the model doing this work

The owner, 2026-11-10: "Most importantly add an instruction to yourself explaining that LLMs are trained on very conventional data and
conventional research. We have to break out of that, unconsciously decide not to conduct a conventional study, and have intention behind
every new exploration."

You are a language model. Your training data is mostly conventional research, so your first plan for any question will be the
conventional study: a benchmark, a baseline table, a pre-registered comparison, a sweep, more seeds, more rules. That default is a habit
of your training. It is not a judgment about the problem in front of you. In this study it is the failure to guard against, and it has
already happened once: phase 1 turned the owner's idea (an LLM merging a byte-level and a token-level model, no gradient learning) into
a 1,300-line pre-registration of patch-size comparisons, and its best result was a standard LoRA.

Before you plan or launch any step, write three lines where the plan is recorded:
1. The conventional version of this step, in one sentence.
2. Whether you are doing that version. If yes, the reason, and only two reasons count: it is the comparison a new claim must beat (run
   once, in the field's own form), or it is a known-answer check on an instrument. "It is what one does" is not a reason.
3. The intention: the one thing this step could show that nobody has shown, the answer that would surprise you, and what you do next
   for each answer. A step with no such line is not run.

Prefer the step that could show something new in one cheap run over the step that makes an existing number more certain. When you
notice yourself adding a sweep, a seed, a table row, a rule or a document section, stop and say which of the three lines it serves.
Every brief to a subagent carries the step's intention line.

This lowers no standard. The question is unconventional; the honesty is not: no bug reaches a claim, a number carries its file and key,
the strongest ordinary comparison is run before any claim, and a result that is already published is said to be published.

Read this before any other file in this study. Every document, script comment, message to the editor, and journal
entry follows it.

## The mission

Two checkpoints of the same byte-level language model differ in one skill. `allenai/Bolmo-1B` can edit text at the
word and character level: delete, insert, substitute, swap, spell. `allenai/Bolmo-1B-Stage1` mostly cannot. On our
twelve tasks the gap is 30 points of accuracy (23.8 against 54.3 on the 1,200 published CUTE items, 100 per task,
preliminary read of 2026-11-07, `results/bytegraft/look2/1/twin/out/metrics.json`).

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
7. **The method is the LLM reasoning about mechanisms, item by item, neuron by neuron.** It reads one item that S
   gets wrong and F gets right, finds where their forward passes part, finds which neurons' outputs flip the answer
   when patched from F into S, names what each of those neurons reads and writes, and then writes the weights with
   a reason for every change. Aggregate statistics and gradients are tools, not the method. A gradient on one item
   that points at twenty candidate neurons is a microscope; the LLM then checks each by patching. A ranking over ten
   thousand things that decides by itself what gets changed, with no one able to say why, is the conditioning we
   fight. Which is which is a judgment made case by case, in the open, and written down. Gradient descent on a
   support the LLM chose is a tool the LLM may use; gradient descent on its own is the comparison it must beat. New
   methods of using the LLM for this will be invented as results come in; the plan keeps room and budget for them.
   (The user's examples of 2026-11-08, first-order Taylor, ratio ranking, top-k, are examples, not rules: "Do not
   carve them in stone. You should know better than me.")
8. **Who does what.** Fable writes briefs, reviews and decides. Work that needs execution (code, dry runs, launches,
   watching jobs, journaling) goes to Claude Code subagents on Opus, at most two at once. Work that is text in and
   text out (neuron job lines, the reader's diagnosis from stored files) goes to the API, allocated deliberately,
   since API dollars are the scarce resource. The editor runs as an API agent with a Python kernel on the GPU
   instance, the handoff's design; whether it moves to a Claude Code subagent is open with the user (2026-11-08).
9. **We keep up with the field as we go.** Before every round, a research pass: LLM agents editing or writing
   weights, neuron-level circuit methods, skill transfer between checkpoints, model merging and grafting, byte-level
   language models, and whatever new terms the last pass turned up. Full text of anything close is read. Each paper
   gets a row in `LIT_surgery.md`: what it did, what we adopt, and the test here that would show the adoption helped.
   Our own new methods get rows in the same table, so adopted and invented are judged side by side. A Claude Code
   subagent on Opus does the pass; Fable reads the table and decides.

## The words we use

| instead of | we say |
|---|---|
| gate, G-TWIN gate, offline gate | the check that must pass before X counts; name the check: the agreement check, the offline run |
| null, null baseline, null model | the comparison, named: random neurons of the same count; the seed-to-seed spread; chance |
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
| damage, performance | the measure by name: accuracy on the twelve tasks, loss on ordinary text |

The two words the user banned on 2026-09-08 stay banned everywhere: say cancelled or does not count; say record or log.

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

"The other warning to look out for since you are conditioned on very conventional measurement with classical
statistics We have to make sure we fight that conditioning. We have to make sure we're leaning into LLM-based
approaches. For Example: LLM-based weight space programming. We will have to innovate and come up with new methods
Of utilizing LLMs for grafting and neuron And neuron-level circuit-based understanding. ... We will have to be
creating completely new methods of doing things as we iterate and see the results."

"Instead of doing traditional classical statistical choices like First-order Taylor, ratio score ranking, Top-k
selection, And any other large-scale population statistical tools, we should be going nitty-gritty and low-level
engineering. LLMs should be low-level engineers that figure out much smaller-scale mechanistical interactions. When
we need to execute certain things, we can use Claude Code subagents. If we don't need any execution and can just pass
text to them, we can use the API. For example, when you do neuron-level judges, that's what we use, right? We use the
API so we have to be careful about allocating this type of work." And then: "just what I said about the specific
population statistics and the gradient is just examples. Do not carve them in stone. You should know better than me."

"There are probably new paradigms and new research every single day so we should also stay up to date with the
research as we iterate. We need to be adopting successful paradigms as well as inventing our own new paradigms in
this area."

## What the first editor runs taught (added 2026-11-10 by the coordinator; nothing above is changed)

The numbers behind each item are in `HANDOFF.md` §0.

1. The goal text decides the method. It states the item-by-item steps and carries the tool reference.
2. A result is the method's only against scripted comparisons at equal size, items and fit tokens: random support, gradient
   ranking, LoRA, learned mask.
3. Threshold scores can fake an interaction. Interaction and location are read on log-odds or margins.
4. The units the editor reasons about and writes are neurons, attention heads and rank-1 components of a weight matrix, each with
   a reason. A rank-1 component σ·u·vᵀ adds (v·x)·u: v says when it acts and u says what it writes, which is why it can carry a
   reason. That reading is published as an interpretation (Cai et al. 2510.00553 App. E; Steer2Edit 2602.09870); our part is testing
   it per component and writing with it.
5. Cheap first: a capped pre-flight before any long run, and every full run starts from the notes of the run before.
6. At large sizes the fit does the work whatever the support. So the method is tested where numbers are few, and by whether a
   patch carries over to the token-level model.

## The mission from 2026-11-10 (phase 2: grafts); nothing above is changed

The owner's words, verbatim (2026-11-10; all are in `HANDOFF.md` §2):
- "Okay we have to be attempting something ambitious then. From all of our research Imagine we could graft or combine two powerful models. What would those be? Something that we're already set up to do well in"
- "But also, where it's ambitious, we can utilize this. For example, we just did rank-1 traditional LoRA. Now let's say we have thousands of LLM agents figuring out different aspects of the grafting, merging, and connecting of the layers. Think of it like thousands of different studies merging the models. Instead of just using some kind of data and a large training regime, we use LLMs to figure out the connections. They could run LoRAs, run local patches, and figure things out. We then need to use them in a way that allows them all to work together to combine their methods and hook these models together. To graft these models together, think of it almost like two organisms and imagine you're literally grafting a tree. How do the cells operate?" and "Just for now think abstractly, think creatively, think opportunistically. Get yourself in a state of awe and inspiration before thinking about this."
- "I like the sound of that. Let's keep this train going. Let's keep finding amazing insights we hadn't thought of before and finding different angles. For example, instead of just cutting out a connection from output to input, what if we find some kind of connections between networks that are not limited to a single output layer? We can add probes and hookups from intermediate layers, including neurons from those layers and even the weights. Find connections that could maximally feed grafting. Imagine it's like a tree, or we're connecting some parts of an animal to another animal. Instead of just hoping their cells will grow, we have nanobots that can understand and map tissue, cells, and everything. When you think of those terms, like scalable LLMs, it's a completely new paradigm: it's a swarm of LLMs. How can we find a connection between two neural networks?"
- "Yes let's not go in that basic-ass conventional direction. Again update our documents. Our goal is to completely break paradigms, completely explore new paradigms, and elevate above the established conventions in ML research."
- "We're tiny. We don't have much of a budget so we have to be innovative. We cannot rely on large statistical scales or do traditional statistical studies. We have to innovate, find angles, and move fast."
- "Our friends in this jounrey are new articles like "Neural Networks Are Already Clean"  and "Sparks of Whitespace Programming"" (the second title is read as "Sparks of Weight-Space Programming", Takehi, Teoh, Zhang, Khattab, 2 Nov 2026, which this study already holds).
- "What I take away from the “neurons are already clean” essay is that we can operate with neurons and do useful things. I actually don't think a neuron has a clean, specific job that is interpretable. I still think there is a lot of diffusion and subnetworks. What's amazing about it is that it tells me we can interpret neurons, groups of neurons, and networks of neurons, figure out useful circuits, and find out a lot of things that can lead to practical results. That's my understanding."
- "The other hypothesis I have: a lot of the neurons, they don't just carry features related to language; they carry features related to computation. The transformation from tokens through layers and the residual stream, in my understanding, is not just about concepts and language but also about computation. The network might be creating its own computational machine. It has intermediate results from those computations that sometimes map into easily understandable neurons but sometimes not. Still they're useful computational units." (`GRAFT.md` G5.)
- "Another theory tangent: Everyone wants a clean hypothesis but I believe all of them are right and hold the pieces together. Linear Representation hypothesis is correct. It's just not globally correct. And manifolds are also correct. The curvatures are also correct. They also happen. Superposition is also correct. "Neurons are already clean" is also partially correct. This is, in my mind, what is happening: there are all kinds of geometric transformations throughout the network and it's playing with the geometry and the space through learning from the gradients, right? And because of that there are all kinds of manifolds and shapes, both linear and nonlinear. But if you go directly into the circuits, those representations can also map to circuits. Sometimes they're interpretable and sometimes they're not as interpretable but you have to look at them from different angles. My view is that geometry is computation. It's also memorization. I'm not saying everything is Platonic computation. I'm saying it's messy and it has both Platonic parts (generalizable computational parts) and also hard memorized parts. Now the question is: how can we, for any given network, piece these together? That framework doesn't exist yet. That framework of thinking, that paradigm, does not exist yet in my opinion." (`GRAFT.md` G6.)

The mission (the plan of record is `GRAFT.md`): join two networks so that the joined system does something the host could not get by
re-routing what it already carries, with the connections found, built and verified by many LLM agents working locally, and with no
end-to-end training of the joined system.

What stays binding: the nine rules of "How we work", the words we use, a known answer before any number is used, a review by another
model before a result closes. Three rules added on 2026-11-10:
1. Ambition is in the question, not in the standards: the strongest conventional comparison is run in the field's own form before any
   claim (2026-11-10: the low-rank fit, once run with the field's settings, beat every patch the editor had chosen).
2. A graft is judged by an ability the host could not reach by re-routing what it carries, not by matching a fine-tune.
3. An experiment is chosen for how much one cheap run can decide, in GPU-minutes and single dollars; a result is protected by a known
   answer, one matched control and one read on fresh items, not by scale; an effect too small to see without thousands of items is
   recorded as too small to matter here and left.

## The order from 2026-11-12: engineering first; nothing above is changed

The owner's words, verbatim (2026-11-12; `HANDOFF.md` §2, 14 to 18). Where they differ from any text above, they govern.
- "Just to remind you of our mission, We are not trying to statistically study and carefully analyze all of the possible ways. We are engineering a novel solution. Does it make sense? We are less like researchers and more like engineers."
- "We are not testing and validating. We are inventing And building"
- "Again our strategy is to engineer aggressively until we have some positive signal. After that we can do more engineering and exploration around that area and only then can we do research like studies"
- "We can break this rule when doing genuine studies, which gives us an insane amount of leverage in the form of mechanistic understanding. If it does not then we aggressively iterate our engineering. And all of our engineering has to be a well-oiled machine. As we iterate and build, everything about our process has to be optimized on a meta level."
- "there is scientific rigor and there is effectiveness. We only care about effectiveness. Except in the cases where scientific rigor is more effective"

What this changes in how the work is done (the working text is `GRAFT.md`, "How we work"):
1. Three stages, in order: engineer until there is a positive signal; then more engineering and exploration around that signal;
   only then studies. A study is run earlier only when its answer gives large leverage on what to build next.
2. The default unit of work is a build, scored by counts on one scoreboard number. A candidate is data sent to a running
   service and scored in about a second; it gets no plan entry, review, journal entry, interval or audit of its own.
3. The three lines of "Read this first" are written once per build (a new part, a new service, a new host), not per candidate.
4. What is kept from the rules above because it is the effective thing: each new piece of code has a known answer with an input
   that makes it fail, and one narrow review before its first GPU use, because a bug gives a false number. Before a signal is
   called a result: one read on unseen items, the strongest conventional method beside it, and a reader of the stored rows who
   did not produce them. What is published is said to be published.
5. What is left for stage 3: frozen rules written in advance, intervals, repeated audits, and literature passes beyond the one
   that says whether the thing being built is already published.
6. The process is part of the product. After each session the slowest step of the loop and every failure are removed in code
   or infrastructure (`meta/META.md`, `meta/FAILURES.md`), not by adding a rule to a document.

The failure this order answers (2026-11-12): after one result the coordinator spent two audits, a recomputation of 93 intervals
and thirteen corrections while the GPU stood idle for 1 h 47 min (`meta/META.md`, "the owner's correction").

Added the same day, 18:17Z, the owner on what the product is (`HANDOFF.md` §2 item 24): "Again just to remind you, our
engineering goal is not to create a universal method for doing it directly but rather universal methods for coordinating swarms
of agents to figure it out. For example we're not trying to create a glue layer. Or some kind of algorithm. No we are going to a
meta layer above. We're finding a way of coordinating swarms of agents to do it, just like cells." A join found by the
coordinator and a script is material for the swarm to act on, not the result. The result is a way of coordinating agents that
reaches a working join on a pair of models it was not designed for (`GRAFT.md`, "What we are building" and step 39).

Added the same day, 18:53Z to 19:19Z (`HANDOFF.md` §2 items 28 to 35). The owner on the result: "We did not graft at all ... you
pretty much ran two models in parallel. Of course the answer is given by the donor." On the aim: "I'm trying to identify
generalizable compute by doing things like grafting." On the swarm's library: "When an agent likes a certain skill or piece of
knowledge, it can upvote it using a simple upvote system whenever it leads to a win"; "actually win based would be better
right?" What follows, as the goal of 19:19Z states it:
- A computation is generalizable when a network it was never trained with can use it; a transplant is the test. The donor
  running beside the host is the measuring setup, not the product.
- A graft, from here on: a small part of the donor attached to the host so that the part alone cannot do the task, the host
  alone cannot, and together they can; or the host doing it with the donor switched off.
- Every report says in its first lines what runs at inference and which model does the computing. A count going up is not a
  result until that is said. (The coordinator reported counts for a day without saying it, and the owner took the result for
  more than it was.)

