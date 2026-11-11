# chain_1: notes for a reviewer (2026-11-11)

The text route for the four character edits at 1B (research pass 9, section A; the coordinator's brief with its frozen rules). Built, not
launched. Plain decodes only: no hooks, no donors, no joins. Its own job module, `infra/aws_pg/jobs/bytegraft_chain.py`, because the join
job carries donors, hooks and many modes this run does not use. It imports the bank's builders (`bytegraft_items`), the scorers
(`bytegraft_score`), and from the join job only `join2_items`, `strictify`, `task_draws` and `summarize`. Weight-free tests in
`infra/aws_pg/jobs/bytegraft_dryrun_chain.py`: 9 checks, all pass.

## Runs

- `chain_1` (`results/bytegraft/chain/chain_1`, instance i-06fa61be3b6dc7c0f): exited 1 at start, environment not entered, no result.
  About 25 s after the job started, before any model loaded, `I.moses()` raised `ModuleNotFoundError: No module named 'sacremoses'`.
  The module ran in the AMI's Python because it did not re-exec through `bytegraft_venv.ensure()` as `bytegraft_join` does (it would
  also have loaded the AMI's transformers 5.9 in place of the baked 4.57.3). There is no `metrics.json`.
- Fix: `bytegraft_chain.py` now calls `bytegraft_venv.ensure()` in its `__main__` block before `main()`, exactly as `bytegraft_join.py`
  does, under the same `--core real` condition. Its imports were checked against the baked venv:
  - its top-level imports (numpy, torch, `bytegraft_jeopardy`, `bytegraft_join`, `bytegraft_items`) are the join job's own and run in the
    AMI's Python before the re-exec, as the join's do;
  - inside `main`, `bytegraft_args`, `diff_harvest`, `bytegraft_look2` and `bytegraft_lib` with the real core are the join job's;
  - sacremoses and transformers 4.57.3 are in the baked venv (`bytegraft_bake.py:23-25`).
- The relaunch is `chain_2` (the launch command below).

## Items

The character-edit items among join_3's 480, in join_3's order: 40 each of ins_char, del_char, sub_char and swap_char (160). The job
checks the ids against join_3's `metrics.json`. Read from the real files: every word is lowercase a to z, 3 to 13 letters (mean 5.14). The
named letters are read back from each item's last prompt line by its task's question form (`operands`), and the read-back word is checked
against `word_or_sentence`.

## How a letter sequence is written

The word's letters joined by single spaces: `t h e`. Both formats hold exactly this string between their quote paddings, so no
conversion step is needed:
- the spell answer is `Answer: " t h e "`, and its gold is `" t h e"`;
- the word-edit sentence slot is `in " t h e ".`;
- the spell_inverse input is `Write the word " t h e ".`.

The bank's own `word_label` (sacremoses tokenize, edit, detokenize) on `t h e` returns letters joined by single spaces. Re-joining them
gives the char item's gold on all 160 real items (known answer 3, checked on the real files before the build: 160 of 160).

## Conditions, per model X in {F, O (main)}

- `direct`: join_3's stored rows (`F` and `O`; join_3's `O` rows equal its `O_plain` rows, `token_decode`, on all 160).
- `s1`: the bank's `spell` prompt for the word. Gold: the true spelling (`" t h e"`).
- `s2_oracle`: the bank's word-edit prompt of the matching kind (ins_word, del_word, sub_word, swap_word). The sentence is the true
  spelling and the operands are the item's named letters. Gold: `word_label` on that sequence.
- `s3_oracle`: the bank's `spell_inverse` prompt on the true edited sequence. Gold: the char item's gold.
- `chain`: s1 by X, then s2 by X on X's own s1 answer (`chain_s2`), then s3 by X on X's own s2 answer, scored against the char item's gold.

**The s2 shots.** Four lines, the bank's usual number, in the word-edit format on letter sequences. They come from the first four dev items
of the matching char task (dev words `sallies`, `lyes`, `rype`, `metier`, with those items' named letters), with golds by `word_label`.
Known answer 4 checks each shot's answer, re-joined, against its dev item's stored char gold; it holds on the real files. None of the four
words is among the 160 items' words (asserted). An example, del:
`Delete every instance of " i " in " s a l l i e s ". Answer: " s a l l e s "`.

**The prompt builder.** `build` is the bank's `olmes_query(template(task).format(*inputs))`. Given shots, it swaps them in for the four
published example lines. The inputs go in after the transform, so a model's answer that holds `1.` or a quote is passed as written, not
altered by the transform.

**Passing.** A stage's answer goes to the next prompt as the text before its first double quote (all of it when the decode wrote none,
`answer_of`). One leading and one trailing space are removed, which are the format's paddings; nothing else changes and nothing is
repaired. Invalid UTF-8 bytes are passed as U+FFFD (`answer_of` decodes with "replace").

**Decode bounds.** Each decode is bounded by its own stage gold, as in every condition: the strict gold plus 8. So s1 and both s2 decodes
are bounded by the true spelling and the true edited sequence, and both s3 decodes by the char item's gold. An s1 answer longer than the
true spelling is cut at that bound and passed as cut.

**Decoders.** F decodes with `bytegraft_score.decode_strict` (Bolmo's custom `generate`, batch 1, float32). O decodes with
`token_decode` on the strict item (gold plus its closing ` "`). These are the paths join_3 used for its F and O rows.

**S is not included.** It costs more than the 3 GPU-minutes the brief allows. join_3 has no S-alone rows: its `S` condition is the
S-donor join. So S's direct route would need 160 more decodes, about 980 decodes in all plus S's weights, about 3.5 GPU-minutes.

## Known answers (each stops the job)

1. Direct re-decodes reproduce join_3's stored rows for F and for O: 5 items per task, 20 per model, text and strict flag.
2. The builder reproduces the bank's stored dev prompts byte for byte: 10 dev items each of spell, spell_inverse and del_word (an
   ordinary sentence). Checked on the real files before the build: 10 of 10 each.
3. `word_label` on the true spelling, re-joined, gives every char item's gold. Each failing item is printed with its operands, and none is
   excluded.
4. Each s2 shot's answer, re-joined, equals its dev item's stored char gold.

## Sentences (frozen; four tasks, 160 items, strict, lenient beside, mean of task means, paired intervals), per model

- "the chain is above the direct route" when (chain − direct) has its interval above 0; else "the chain is not above the direct route".
- When the chain is above direct: "the three procedures compose at 1B" when the chain's mean is at least 0.40; else "partly".
- Printed beside:
  - the weakest stage by oracle-input accuracy (s1, s2_oracle, s3_oracle; the first on a tie, with all three accuracies printed);
  - for the chain's wrong items, the stage at which the first error enters: s1 when the spelling is wrong (strict), else s2 when the
    edited sequence is, else s3;
  - per task and condition, the right counts;
  - the chain's wrong answers that equal the unedited word.
- Every condition's accuracy under both rules, and the sentence again under the lenient rule.
- Rows per item, model and condition in `decodes.jsonl`, each with the stage's question line, answer and gold.
- One chain scored right and one scored wrong per model, every stage shown.

## Sizing

Per model: 5 decodes per item × 160 items, plus 20 direct re-decodes, = 820 decodes.

rand_1 measured 0.132 s per F decode and 0.055 s per O decode, on CUTE-format answers averaging 7.24 bytes. Scaled by bytes:
- the strict stage golds are about 12.3 bytes for s1 and both s2 decodes, and 8.2 for both s3 decodes;
- so about 53 bytes per item and model, about 0.97 s (F) and 0.40 s (O) per item;
- about 2.6 GPU-minutes for F and 1.1 for O, plus about 6 for start, weight sync and loading;
- about 10 GPU-minutes in all, under the expected 25.

The job prints its plan after known answer 1, using the measured seconds per direct decode scaled by the stage golds' bytes, and stops if
the plan exceeds `--max-minutes 45`.

## Launch (checked with `BG_DRY=1`; nothing launched)

`BG_LOG=<log> bash infra/aws_pg/bg_launch.sh 60 120 infra.aws_pg.jobs.bytegraft_chain --type g6e.2xlarge,g6e.4xlarge --weights models--allenai--Bolmo-1B,models--allenai--OLMo-2-0425-1B/snapshots/a1847dff35000b4271fa70afc5db10fd29fedbdf,models--allenai--dolma2-tokenizer --s3-prefix results/bytegraft/chain/chain_2 --args " --out /work/out --dev s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/dev.jsonl --published s3://pg-lineage-769063704696/results/bytegraft/bank/smoke_7/season_1/published.jsonl --items-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/decodes.jsonl --ids-from s3://pg-lineage-769063704696/results/bytegraft/join/join_3/out/metrics.json --per-task 40 --max-minutes 45"`

## Tests (`bytegraft_dryrun_chain.py`, 9 checks)

`test_venv_entry` (1 check, added after chain_1):
- **What it reads:** a static read of each module's source (`enters_venv`, by `ast`). Every `infra/aws_pg/jobs/bytegraft_*.py` that has
  a top-level `def main` and a top-level `if __name__ == "__main__":` block must call `bytegraft_venv.ensure()` in that block on a line
  before its `main()` call. The dry runs (`bytegraft_dryrun_*`, laptop-only) are left out.
- **What passes:** `bytegraft_chain` and `bytegraft_join` must pass. Any other failing module must be in the frozen list of those that
  failed when the check was added (2026-11-11), which were listed and not changed:
  - `bytegraft_bake`, which builds the venv and runs in the AMI's Python by design;
  - `bytegraft_ids`;
  - `bytegraft_minibank`.
- **Registered sources:** the reader passes the join's form, and fails a call placed after `main()` and a module with no call. It also
  reads False on the committed chain_1 source.
- **What it does not cover:**
  - what a module's top-level imports pull in before the re-exec (they run in the AMI's Python);
  - whether the condition around the call holds on the instance;
  - whether the baked venv holds each package (that is `bytegraft_bake.py`'s list);
  - entry points other than the `__main__` block;
  - modules with no `main` (`bytegraft_bank`'s `__main__` block calls something else).

The fakes answer a CUTE prompt's last line by the bank's own rules through Bolmo's `generate` contract (`RuleBolmo`, on the core dry
run's `FakeBolmo`) and a byte-token `generate` (`RuleToken`). The errors are planted per model:
- F answers every stage right and writes the unedited word on the direct route;
- O drops the last letter of words of six letters or more when spelling, leaves letter sequences unswapped, and on the direct route is
  right on ins_char only.

`test_pieces` (3 checks):
- the builder equals the bank's `make_item` on every char and word task except the two contains tasks, and places letter shots correctly;
- a model's answer holding `1.` and a quote passes untouched;
- the passing rule; the first-error stage; every branch of the sentences, including 0.40 itself.

`test_job` (4 checks), the job end to end on the bank's own `char_items` and `word_items`:
- exit 0; all five gates true; two del_word items left out; six rows per item and model;
- F reads "above; compose" with no wrong chain;
- O's first-error counts and reverts to the word equal those simulated stage by stage from the fake's rule, with errors at s1 and s2 and
  none at s3; s1 is the weakest stage; s2_oracle is right on every non-swap item;
- samples and plan present.

`test_registered` (1 check):
- a stored F row that differs stops at known answer 1;
- a dev spell prompt that differs stops at 2;
- a char item whose gold the word-edit function does not give stops at 3, with the item printed.
