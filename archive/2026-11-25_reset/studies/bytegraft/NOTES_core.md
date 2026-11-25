# BYTEGRAFT core: notes, 2026-11-05

Spec problems, assumptions, and every check only a cloud run can settle. Nothing here has run on a model. The dry run covers the logic and the contract as read from pinned text. It does not show what Bolmo does.

Files: `infra/pg/bytegraft_models.py`, `bytegraft_items.py`, `bytegraft_score.py`, `bytegraft_fit.py`, `bytegraft_board.py`, `bytegraft_smoke.jsonl`, and `infra/aws_pg/jobs/bytegraft_dryrun_core.py`, `bytegraft_ids.py` (J0a), `bytegraft_env.py` (J0b).

Run: `PYTHONPATH=. <python> -m infra.aws_pg.jobs.bytegraft_dryrun_core --out <dir> --sources <dir>`. `--sources` holds `unigram_freq.csv`, `words_alpha.txt`, `train_words.txt`, `train_rand_words.txt`, `train_sentences.txt` and `cute_data/*.tsv`. Without it, the pool counts and the published label rules are not read, and the run says so.

## How far the dry run can be trusted

A green dry run says little unless the dry run can fail. So each of its rules was broken on purpose, in a scratch copy, one at a time. 78 of 79 faults made it fail. The one survivor is an equivalent change: `re.sub("\n+", ...)` in `olmes_query` has no effect after the line before it, and it stays because it mirrors OLMES. Earlier passes left 18 survivors, and 17 of them were real gaps in the tests, among them the fold's boundary term, weight decay 0, `grad_pass` entering `train()`, and the promotion bar. Each now has a test that fails when the rule breaks. The script is `/private/tmp/claude-501/-Users-abaybektursun-projects-interp-research/a9cc7caa-2b50-4aac-a13f-263acd1bbf87/scratchpad/bg_core_scripts/mutate.py`, not committed.

Templates and rules against published data, read locally: 2,412 published prompts rebuilt exactly, and every label of 15 published files, 15,000 rows, recomputed exactly, Moses included. The pool counts reproduce the five figures in `POOL_COUNTS`.

## Spec problems

| # | where | problem | what the code does |
|---|---|---|---|
| P1 | §3.3 `decode_strict` | "the same at L + 1, requiring the closing quote" does not fit the published format. A spaced answer closes with two bytes: ` "`, as in `" h e l l o "`. Read literally, every right answer on the 10 spaced tasks fails at L + 1 | `closing(item)`: ` "`, so L + 2, after a spaced answer; `"`, so L + 1, after Yes or No. Copying the word still shows: a copied word fails |
| P2 | §3.4 pool | `swap_char` needs two letters that occur once, and the 7 character tasks share one list. 26,035 counts words that cannot serve it, such as `loll` and `tutus` | The pool is 25,801, and length 4 holds 898, not 915. `POOL_COUNTS` holds all five counts, reproduced from the pinned lists |
| P3 | §3.4 "a fifth lacks 45" | After P2, four sets of rounds still fit. A fifth lacks 62 length-4 words, 63 once the probe takes one, and 74 length-5 words, which the spec does not mention (2,121 against 439 per set of rounds) | Supply is asserted per length, so the fifth set raises `SupplyError` until the extension is used |
| P4 | §3.5 shuffled patch | A shuffle within one changed entry is the entry itself. Any patch with at most one changed entry per tensor, `scalar` for one, has a shuffled patch equal to the patch, so the `specific` row cannot pass | No change. The result is exact. §10 should say such a patch reads n/a |
| P5 | §3.6 retained battery | `fold` must read the first 300 and 2,000 of a permutation, and the OLMES CLI has no filter by document index, only `limit` with `random_subsample_seed`. `fold_published` reads whole tasks | `guard_permutation` and `guard_reads` are built and written. Arms need a subset reader, or a stated change to OLMES's own subsample |
| P6 | §7 G-CUTE | OLMES takes no shuffled gold. Also, Yes/No tasks keep about half their score under a shuffle, so the read sits near 8.3 on 12 tasks against a ceiling of 10. At 300 items, SE about 1.2, the check fails about 11% of the time by chance, by simulation | `ffold` on F on 3,000 published items, every fourth of the 12 tasks, SE about 0.4 |
| P7 | §7 G-APPLY | "equal `dev` results": no `dev` exists at round 0 | Reads the smoke set, in the same two fresh processes |
| P8 | §5.2 | "largest predicted effect per GPU-s", and `predicted_effect` holds no GPU-s. `PLAN.md` predictions have no machine form | `predicted_effect.gpu_s` is required. An entry states `prediction` {metric, interval}. `PLAN.md` holds a line `test_entry: <id>` |
| P9 | §4.2 and §3.7 | Rounds 1 and 2 run before the tag, so their scripts cannot be in it when added, and S50 needs class `N` at pre-registration 2 | Class is computed on read. Before the tag of a set of rounds exists, with no LLM entry in the results table, a script reads `N`. Once the tag exists its hash decides |
| P10 | ENGINEERING `fit` | The signature has no anchor model, and the default step needs S for KL(S ‖ θ) | `teacher` is {"F": donor, "S": anchor} |
| P11 | §7 J0b against ENGINEERING | §7 says J0b builds the venv. ENGINEERING and §13.1 give the venv and its entry point to the coordinator. The AMI's default venv has torch 2.12, so J0b cannot run in it | `bytegraft_env` assumes it already runs in the pinned venv, and its `env` step raises on any version mismatch. The coordinator's entry point must run `python -m infra.aws_pg.jobs.bytegraft_env <args>` under that venv, as `ensure_transformers_pin` does. Workers use `sys.executable`, so they stay in it. J0a needs no pin |

## Assumptions

1. **Top-32 KL.** Summed over the teacher's top 32 classes, not renormalized. The spec says "top-32 classes" and no more.
2. **5M tokens.** Budgeted at 6 bytes per token, 30M padded bytes, from the cost basis of `RESEARCH_methods.md` (166.2K bytes/s is 99.7M tokens per GPU-h).
3. **Gain repair is not in `fit`.** It adds stored numbers off the support, so it is a chain step in `gains`. `fit` is values on support only.
4. **CE in `fit`** targets the fused class on θ's own parse, as `joint` does.
5. **Flat `dev`.** The last two reads differ by at most `cfg["flat"]`, default 0.
6. **`f`** = 166.2K bytes/s (Stage 2 at 1B, Nature ED Table 4) over `fit`'s bytes/s on D_c-format documents, batches 32 and 8, counted after padding. Stage 2's data and batches differ, so `f` is an estimate.
7. **Batches in `fit`.** T10 allows equal patch counts. Each row keeps its parse on real bytes, and pad positions take the extra boundaries. J0b's `batch_check` tests this, and if it raises, set `batch_c` and `batch_o` to 1.
8. **Smoke set.** Committed at `infra/pg/bytegraft_smoke.jsonl`, so J0b needs no Moses. Its words and sentences come from Bolmo's training lists, which the pool excludes, so no science set can hold them. F will read high on it. That number means nothing.
9. **Sets of rounds.** `build_season` draws dev, 5 check sets, the held-out set, 1,000 `_rand` strings and 1,000 EXECUTE items per set of rounds. `spend` removes the words and sentences of one set of rounds from the pool. The probe's are drawn first. `spent.json` also lists `_rand` strings and EXECUTE rows, so a later set of rounds reads them fresh. `sentence_pool` needs only a slice of TinyStories `train`: four sets of rounds use 6,400 sentences.
10. **Files by access.** `bank/` is kernel-visible, `scorer/` holds `check` and held-out guards, `sealed/` holds the held-out sets and `spent.json`. The coordinator must not mount the last two.
11. **Mount.** `build_mount` takes every `check` word drawn so far from its caller. It matches whole words in any case, plus the spelled form. A rare word can hit a lesson by chance. That raises, and the lesson is reworded.
12. **`repeat`.** The validator refuses it until J5a, through `accept_repeat`. `layer_order` is a state key, so the hash covers it, and `load_state` refuses it.
13. **`twin`** must receive the patch when it holds `lowrank` or `repeat`. Given only states it cannot find the factors, so the arms code must pass it.
14. **`grad_pass`.** `batch` is {"rows": list of id lists}. `loss_fn(logits, ids, mask)` must read real positions only. `bytegraft_lib` helpers need this form.
15. **`gold_prob`** after a first error reads the model on its own generated prefix, not on gold.
16. **`apply` on `lowrank`** sums rank-1 terms by elementwise F64 operations and casts last. No BLAS, so the result should not depend on the CPU.

## Checks only a cloud run can settle

Each is a loud check in `bytegraft_env`, or `bytegraft_ids` where named. All raise on failure unless marked read-out.

| claim | step |
|---|---|
| Versions: Python 3.12, torch 2.8, numpy below 2, transformers 4.57.3, xlstm 2.0.5, `mlstm_kernels` 2.0.2, lm_eval 0.4.3, datasets 3.x | `env` |
| S and F hold 263 keys, O holds 179, all F32 | `load`, and J0a `keys` |
| `generate` takes plain lists of duck-typed criteria and processors, and calls the processor as (None, logits) | `decode`: any mismatch raises at once |
| One forward per byte at batch 1, so steps = ids + 1, and each returned id folds from its step's argmax | `make_row`, on every item |
| The tokenizer returns BOS plus byte + 4 on every context | `prompt_ids`, on every item |
| The local dolma2 snapshot loads with no hub call | `load` |
| Classes 0, 1, 2, 3 and boundary forms stop with no raise on the real loop | `decode`, head patches forcing 3 and 1. The patch must win the argmax: `special:3` and `eos` must appear |
| `free_inference_cache` is enough for a later plain forward | `ident`: `joint` after `decode` against a fresh process |
| Logits are bitwise across processes, or `FLOAT-DRIFT` | `ident` |
| `apply` hashes equal at 1 and 8 ambient threads, in fresh processes | `apply` |
| `train()` asserts S % 64 == 0 | `grad` |
| A tail position in `eval()` reads exactly zero gradient through the mLSTM weight | `grad`, `tail_gradient` |
| Gradient flows through the mLSTM to body and decoder at the last answer byte, in `train()`, padded | `grad` |
| Autograd matches a finite difference on one decoder mLSTM weight within 10%, in F32 | `grad`. If it fails, first check ε before the kernel |
| `train()` and `eval()` kernels agree within 2 paired SE | `grad` |
| A row in an equal-patch batch matches the row alone, gap at most 0.01, and the raw parse moves logits past that | `grad`, `batch_check`. The limit is my number |
| 20 steps lower CE, realized entries equal the mask, and the fit's patch replays to the fitted weights | `grad`, `fit_checks` |
| O's vocabulary maps to bytes through the GPT-2 table, with specials read as stops | `decode`, `token_decode` |
| BOS on O | `bos` read-out at smoke. A full run picks the OLMES read nearer 23.6 |
| OLMES reproduces F's 57.2 within 3 SE at batch 1, or at batch 32 with the gap saved | `cute` |
| `python -m oe_eval.launch` runs with `--task-args '{"revision": ...}'`, and token models take `model_type: hf` with `add_bos_token`. `--model-args` for token models are in no source | `cute` |
| `greedy_acc` is a mean in [0, 1] under the key `cute` | `cute`. Read from `metrics_metric.py`, not run |
| Shuffled gold reads under 10 | `cute` |
| `decode`, forward and training rates, `f`, and throughput at 1, 2, 4 processes. Under 150 bytes/s, T16's fallback applies | `speed`, read-out |
| S's body against O's: `BODY=O` or `BODY=NEAR` | J0a `body` |
| Master dtype by low 16 bits | J0a `low16`, read-out |
| The retained tasks hold 2,100 documents each. ARC's test split should, from memory | `guard_reads` raises when the documents are read |

Not checked anywhere yet: the agreement of `ffold` at `mask=None` with OLMES item by item, at batch 1. Round 1 reads both on the same items, and matching item ids against `task-*-predictions.jsonl` would close it.

## For the coordinator

- **Venv.** J0a and J0b need torch, numpy, safetensors, transformers, xlstm, `mlstm_kernels`. The full J0b adds the OLMES fork and `datasets`. `fold_published` runs `python -m oe_eval.launch`, and it puts this venv's `bin` first on PATH.
- **The item-set build** also needs `sacremoses` and `sentence_splitter`. J0a and J0b do not.
- **Weights.** `snapshot_path` reads `$HF_HUB_CACHE/models--<org>--<name>/snapshots/<full sha>/`, and a miss raises. Bolmo's snapshots must keep their `*.py` files. The dolma2 snapshot must be present. O's snapshot must hold its tokenizer files.
- **Laptop venv.** I installed `sacremoses` 0.2.0 and `sentence-splitter` 1.4 into `bgvenv`, for the dry run's Moses paths. Both are pure, and they pulled `regex` 2026.9.29, which is compiled, and `joblib`.
