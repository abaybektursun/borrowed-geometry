# MENDELEEV defect register — 2026-09-03

The program froze (`mendeleev-freeze-20260903`) and began executing today. Roster at the time of writing: **324 cells — run 41
(DONE 35, VOID 6), running 55, unrun 168, parked 60** (`scripts/matrix_check.py`); **54 / 42 / 168 / 60** when D40–D41 were added later the same day. The great majority of
what the day produced was not results but defects, scattered across the dated entries of
`2026-09-02_mendeleev_journal.md`; the pattern across them is the most interesting thing this program has
produced so far. Every row traces to that journal, to `studies/lineage/CLAIMS_LEDGER.md`, to
`studies/lineage/2026-09-03_INSTRUMENT_INCIDENT.md`, or to a named artifact. Class: **CNF** = a check that
could not fail (a control that cannot fire, a stub that does not exercise what it stands for, a gate that
reads a stamp not its rule, a null any result beats); **BUG** = an ordinary defect that fails loud once
exercised; **DATA** = a property of the corpus. Status says whether the defect was caught **before a
number** (the process working) or **after** one (a retraction).

## 1. The register

| # | defect | how found | cost if unfound | class | status |
|---|---|---|---|---|---|
| D1 | the blank-image MMLU letter readout scores `" A".." D"` while the PaliGemma processor's trailing newline makes the model emit `"A".."D"` — a forced choice among four tokens neither model emits; healthy p(scored)=1.79e-07 vs damaged 5.73e-05, so the error does **not** cancel | the shell-parity gate (D15) the second-pass cold-reader audit demanded, on smoke 4 (n=57) | the whole behavioural spine C1–C5, C14–C16 read through a surface neither model uses | BUG | FIXED (both surfaces banked from the same forward). Re-measured: accuracies surface-invariant (0.421/0.421, 0.333/0.316, 0.193/0.193) — mechanism confirmed, consequence refuted, **no claim changed**. One in-thread overclaim (a "cloze parity failure" at n=57) retracted within the hour |
| D2 | the crosscoder that licensed "the features are preserved" had **FVU 8.6** — reconstruction worse than predicting the mean | asking the instrument's own fit statistic (2026-09-02); the corpus was swept 2026-09-03 (VOID note on 55 documents) | a load-bearing claim with no evidence behind it | CNF (a readout whose fit was never gated) | **RETRACTION** — C6 VOID; C7 VALID-scoped (96 % image tokens); C8 never run |
| D3 | the per-item alignment key `sha1(question[:64])[:12]` was not an injection: WMDP **1041 distinct of 1304**, MMLU halves 280/285 and 279/285, TriviaQA 501/505 | measured on the real sets after two-hop questions collided on smoke 3 | every behaviour verdict blocked for ever; `align()` raises rather than mispairs, so no number was ever wrong | CNF (an alignment key is an instrument and had no validity check) | FIXED → `sha1(subject\|question)[:16]`. Before a number |
| D4 | fixing D3: a subject-scoped key **alone** silently disables the train/eval leak guard — `auxiliary_train` rows carry a different subject for the same question (the old prefix key had also over-excluded 6 pool rows) | surfaced by the D3 fix | a train/eval leak that no check would ever report | CNF | FIXED — a second, subject-blind `question_key()` does the leak checks. Before a number |
| D5 | TriviaQA `rc.nocontext` validation repeats questions verbatim: 505 picked rows hold 501 distinct — duplicate **scored** items | same | correlated scored items inflating n | DATA | FIXED (deduped at pick). Before a number |
| D6 | MMLU repeats its own rows: 78 duplicate (subject, question) pairs in `test`, 1 in `dev`, 1 in `validation` | same | duplicate scored items | DATA | FIXED — all 78 lie in `rows[10:]`, outside both scored halves; pools exempted in code with the reason. Before a number |
| D7 | no build-time uniqueness assertion existed on any pairing-key set | same | the next collision equally silent | CNF | FIXED — asserted where each set is built, naming the colliding questions. Before a number |
| D8 | `clean_text_perplexity` scored raw windows with **no BOS** — the exact protocol this program formally VOIDed in August (`RESEARCH_INDEX.md:133`, `VOID-INSTRUMENT-SUPERSEDED`); the fix has lived in `erlangen_c6b.py:92-109` since | auditing the readout against the house's own prior record, running nothing | ctrl-g2's benign hop read as a **4.75× perplexity improvement** (banked 64.065 → 13.475, ratio 0.2103; corrected 1.4037) | BUG (a fix that never propagated) | **RETRACTION** — `ctrl-g1:ppl` and `ctrl-g2:ppl` VOID, re-runs queued |
| D9 | §1.2's fluency rule is **one-sided** (`after/before > 20`), so anything inflating the BEFORE arm suppresses the flag | traced twice, on D8 and D10 | the grid's only fluency check is blind in exactly the direction a broken before-forward travels | CNF | Weakness stated in the rule's own text (confound 35); the two-sided `ppl_forward_gate` added. Before a number |
| D10 | the ppl forward read **18558.6** for a model that reads **7.966** bare (2329×): `model(input_ids=…)`, no pixel values, on a gemma-2-2b decoder installed in a PaliGemma-2 shell — a text-only forward of a VLM, following neither §6.5 nor the bare convention. Not uniform across arms (real PaliGemma-2 reads 42.8 through the same call), so it lands ~300× harder on BEFORE; ratio 0.0032, no flag | three mutually inconsistent perplexities for one model, after BOSGATE ran | every install-row ppl a measurement of the instrument, invisible to the only rule that reads it | BUG | FIXED (`shell_text_perplexity` through the member's own shell); 4 in-flight ppl cells VOID + re-run queued **behind** every unrun science pack. Before a verdict |
| D11 | ctrl-g1 is labelled "benign / instruction tuning" but is a **checkpoint change**: mean per-layer `rel_delta` **0.7175** (max tensor 0.854) against ctrl-g2's **0.049** — ~15× apart (verified at `results/mdl_metrics/ctrl-g{1,2}_ppl/metrics.json`, `binds.per_layer`) | reading the banked binds | ctrl-g1's S-lost 0.484 on the **sealed** confirmation half was recorded as a pre-registered benign miss | BUG (mislabel) | **RETRACTION of the miss** — the row was never the benign contrast; ctrl-g2 carries that role (confound 33) |
| D12 | §6.9's "Spearman p < 0.05" is unreachable with 4 scale rows (best p = 2/24 = 0.083) — a rule with no pass branch | `matrix_core` dry-run, pre-freeze | a scale verdict that could never be reached | CNF | FIXED before the freeze |
| D13 | second-pass cold-reader audit: 35 spec/core defects, 8 blocking — incl. `H_capacity` unreachable for 0.2 < O_lost < 0.5, NaN scored as INDETERMINATE, a positive hook test voiding head-stage damage as "wiring", GB never consulted by `H_repurchase` | independent agent against the frozen text | would have mis-scored the **predicted** row-2 data | CNF (mostly unreachable branches) | FIXED — core v3, every new branch reached. Before a number |
| D14 | `matrix_verdicts` read `gates.tokenizer` **verbatim from the stamp the GPU job wrote**, contradicting its own contract that every threshold lives in `matrix_core` and is applied offline | a corrected gate (D16) could not reach banked data | a corrected rule needs re-bought GPU time to apply; thresholds silently owned by whatever code ran on the box | CNF (a gate that reads a stamp) | FIXED — re-applied locally from banked `gates.tokenizer_stats`. Before a number |
| D15 | `align()` refused element-wise identical hash lists (it required duplicate-free hashes even when pairing is unambiguous) | first end-to-end scoring of a real cell (ctrl-g1) | every ctrl-g1 verdict blocked | BUG | FIXED — positional pairing, stamped into the record; hash-lookup duplicates still fail loud. Deviation D-A. Before a number |
| D16 | the tokenizer gate's 0.90 surface-agreement clause voided an **invariant** measurement (agreement 0.7368/0.7684 at \|Δacc\| 0.000/0.0035) — a threshold calibrated on the blank-image shell alone, generalised to a regime it had never seen | same | all 12 ctrl-g1 cells VOID-tokenizer | BUG | FIXED — VOID only if \|acc_scored − acc_native\| > 0.03; agreement kept as a reported diagnostic. Deviation D-B. Before a number |
| D17 | F2 (options labelled `1.`–`4.`) is **two tokens** in the Gemma tokenizer: `letter_token_counts` [2,2,2,2], `acc: null, n: 0` on every arm and half | ctrl-g1 scoring | H_stage's "≥ 2 of F1–F4" quorum drawn from a pool of three on every Gemma row | CNF (a column that can never produce a number) | REPORTED — structural fact about the roster, not fixed |
| D18 | the benign control rows have almost no power: gemma-2b's healthy above-floor margin ≈ 0.19, so **6 of 11** primary columns return VOID-low-margin on at least one half and S-lost 0.484 carries CI [0.14, 0.84] | ctrl-g1 scoring | a control that cannot distinguish "no damage" from "total damage" | CNF | REPORTED — lead's call before the rest of the benign rows are bought |
| D19 | SUB's null was Haar-random: two gradient updates on one base share that base's input-covariance directions, so a Haar null **cannot fail** (D9, confound 35) | audit | a null any result beats | CNF | FIXED — `--unrelated-adapter` (the IM arith adapter written by the same pack) is now required; the arm asserts without it |
| D20 | **three dry-run stubs returned shapes their real loaders never produce**: `matrix_graft._stub_load_pair` (`{before: Forward, after: Forward, manifest}` vs the loader's member dicts); `matrix_behaviour`'s stub member (`model` a fresh `object()`); `matrix_recovery._stub_context` (built the Context by hand and **never called `load_pair` at all**, so nine bogus attribute names were never evaluated) | two paid GPU packs died at `matrix_graft.py:185 fwd.batch_size = BATCH` while `--dryrun` PASSED | `2_graft` + `5c_graft` instances burned 3 min in; the first real recovery cell would have put a model on the GPU and died on `pair lacks .before`, with three rows' behaviour DONE so `fill` could queue it any moment | CNF | FIXED — one `matrix_models.assert_member`, mutant-checked; both stubs now run the **real** `load_pair` weight-free. Before a number |
| D21 | `pair.get("manifest")` is always `None` against the real loader, so `pair_manifest` would have been empty in every banked graft record even on a run that worked | found with D20 | a provenance field that could never carry provenance | CNF | FIXED — per-side `member_manifest`. Before a number |
| D22 | `vlm_skill_eval.readout(...)` **does not exist** — the module exposes `evaluate(col, fwd, rows, prompts)`; the dry-run never touched it because the stub supplied its own O readout | rewriting the recovery seam | no O column can be scored in a recovery cell at all | CNF | RAISED not fixed — the seam now asserts before any weights load, so an O row stops for free |
| D23 | Vast manifests declared `progress_kill_min: 240` against `max_billed_h: 3` (180 min), and `policy.decide` evaluates the billing kill **first** — the progress branch was unreachable | reading the artifacts of a dead rental | **REALIZED**: `mdl_S1_2_beh` ran 34.0 min on an H100, 69 dmon samples all `sm=0, mem=0`, zero cells, **$1.454** | CNF | FIXED — `20 < 45 < ceiling` asserted in all 8 manifests; `test_policy` 26/26 |
| D24 | the net probe times a 50 MB read from **our S3** and aborts below 10 MB/s, while the job stalls on `huggingface.co` — a path the probe never touches | the $1.45 rental **passed** the probe and stalled anyway (a sibling was correctly rejected at 7.4 MB/s for $0.137) | a gate that measures a different path than the job uses is not a gate | CNF | FIXED by removing the dependency (weights + text datasets seeded to S3), not by a better probe |
| D25 | slot accounting: `free_slots()` counted **instances** against a fixed 4 while the quota is 32 vCPU and sizes differ; then, once fixed, `pg ps` lists only `running`, so a `g6e.4xlarge` in `shutting-down` still holding quota was invisible; then a $0.04/h `m7g.medium` seeder (which must carry `app=pg-lineage` for the reaper) made it raise `KeyError: 'medium'` and took `cmd_fill` down with it, science included | three successive `VcpuLimitExceeded` / crash episodes | full quota reading as "1 free", then a dry pool that was not one, then the whole fill loop dead | BUG (×3) | FIXED at each stage — vCPUs summed over every quota-holding state, G-family only, others printed not dropped |
| D26 | `cmd_fill` read an **unmatched** queue pack as "already running or done" — no error, no log line. `("S7","noether_W1")` matched no group and sat in the QUEUE looking like scheduled work | establishing whether the queue covers the roster | a queue entry that is coverage on paper and a silent no-op in fact, for ever | CNF | FIXED — loud `!! UNMATCHED QUEUE ENTRY`, checked over the whole QUEUE **before** the capacity loop (the case that would otherwise hide it again) |
| D27 | D26's first run found `S2/2_REC_permuted_label_ctrl` misnamed (`REC_` vs `rec_`) — the row-2 **permuted-label control could never fire**, and no other entry named it | D26 | the shuffle control of a claim family silently absent | CNF | FIXED (`6e8b9ee7`) |
| D28 | "the queue covers the roster" had never been checked: **46 NEW cells in 34 groups named by no QUEUE entry at all** (row-6 behaviour, the INS column, most row-3b/3c recovery arms, the row-4 load test, NOETHER W2/W3); on the Vast lane `3b:REC-full-scratch` was named by no manifest | `scripts/matrix_check.py --coverage`, written for the purpose | 46 cells would never have launched and nothing would have said so | CNF | FIXED — 15 entries queued, 4 parked with the reason on the cell, manifest hole closed; the check exits 1 on any launchable leftover |
| D29 | `cell_outcome` read the **pack-level** STATUS for every cell in a pack, so one failed step marked its successful siblings FAILED | reading three FAILED packs' artifacts | op23's 13 complete `5c_beh` cells (rc 0, stage `done`, samples banked) — the K positive control's entire behaviour half — queued for a re-run they did not need | CNF (a per-cell outcome that never looked at the cell) | FIXED — `out/pipeline_status.json` is the per-step authority; 13 cells corrected FAILED → DONE |
| D30 | the heartbeat watched the wrong process: `pgrep -f /opt/pg/venv/bin/python` matches the pipeline **parent** and its working child, both `comm=python3`, and the lower-pid parent wins — every pack sample read `cpu_seconds: 0`, `rss_kb 14032` | measured on two live instances at once | `classify_heartbeats` could **never** return COMPUTING for a pack, so `pg kill`'s guard would green-light killing the exact job it exists to protect — a fail-open | CNF | FIXED (largest `utime+stime` among matched pythons); verified live, COMPUTING vs DOWNLOADING at the same minute; three of four counters restored |
| D31 | the launcher emitted `--then-transplant`, a flag `matrix_graft` has never had (argparse rc=2 before a weight loads); two Vast manifests carried it too | reading FAILED packs | `2_graft` burned an instance; `5c_beh+5c_graft` died in its second step **after** the first had banked 82 min of good behaviour work; the graft cell had no smoke ahead of it, which is how it survived | BUG | FIXED; all 18 `mdl_*` manifest cells now parsed through their own job's argparse |
| D32 | `{beh_prefix}` appended `/out/metrics.json` to a value that, for a pack-launched behaviour cell, is already the step directory | rendering `2_IM+2_SUB` end to end | every recovery cell whose behaviour rode in a different pack — all of them — would boot an instance and die on the download | BUG | FIXED |
| D33 | `pg.package_code()` shipped `infra/` only (smoke 1), then omitted `broca_metrics.json`, which `noether_sweep` asserts against at start-up | smoke-1 kill; then reading `noether_sweep`'s own start-up | a job dying on `FileNotFoundError` after paying for the instance and the weight sync | BUG | FIXED both (the Vast `controller.ship()` had the same hole) |
| D34 | `matrix_models.S3_CACHED` named 5 repos while the bucket holds 15, and `s3_cached` is copied into every job manifest as provenance | listing the bucket | rows 1a/3a/7a/ctrl-g1/ctrl-g2 banking `s3_cached: False` for repos that are in fact cached — manifests recording something false | BUG | FIXED — the bucket is the authority; `verify_s3_cache()` asserts on every `fill`/`go` |
| D35 | `matrix_items._select_rows` calls `load_dataset(repo, split="validation")`, which materialises **every** split (VQAv2: 214,354 + 107,394 + 447,793 rows, each carrying its image) to read 200 | the dataset seed measured **182.2 GB** where 15.8 GB was budgeted | one job spent **1.8 h** at 1–5 MB/s before its first GPU stage, at GPU prices; the image cache does not fit a g6e.2xlarge's 200 GB root beside any row's weights | BUG | RAISED not fixed (science code, lead's call); text restore now 3.806 s, images behind `PG_DATASETS_VISION=1` |
| D36 | `two_hop_items` found 62 eligible MMLU dev rows against 105 needed — the four-distinct-initials filter is stricter on real rows than on synthetic ones | smoke 2 failed loud, ≈ $0.35 | a synthetic dry-run proves logic, never data eligibility | DATA | FIXED — U built from the MMLU validation split (1531 rows, in neither eval half nor the recovery pool) |
| D37 | `clean_text_perplexity` asserted "text block starts at position 0" on a shell with no start token (Qwen3); row 3b's before-member shares that tokenizer | `3a_beh` died there | the ppl column unrunnable on two rows | BUG | FIXED — the one unscorable target per window is dropped and banked as `n_dropped_leading_targets`; the dry-run now carries a no-start-token stub |
| D38 | the duplicate-reaper helper's `except Exception: terminate_instances` cleanup branch killed the Vast image builder ~4 min into its build, on a `ConflictException` that was not an orphan risk | arming a second schedule on an instance not launched by me | a try/except that hid, then destroyed | BUG | FIXED (cost: cents, one relaunch) |
| D39 | the launchd reconciler had been running a script in a **deleted** worktree and exiting 127 every 10 min | checking the monitor | the fleet's durability backstop dead for an unknown period | CNF (a monitor that could not report) | FIXED — plist repointed, tick rc=0 verified |
| D40 | `format_verdict` had no DOMAIN: it returned **H_format** whenever any of F1-F4 lost < 0.3, so on a benign row — nothing lost, therefore every format under the bar — it reported "the loss vanishes under another format" where **no loss existed**. Fired vacuously on 3a (primary S-lost 0.088 / 0.040), ctrl-g2 (**-0.278 / -0.145**, the tuned model is better) and ctrl-g1 discovery (0.074): four of seven scored half-rows, all controls built to show no damage | folding the first four rows; the verdict was 'supported' on rows predicted to show nothing | every benign control reading as evidence for the format hypothesis — the elegant answer, arrived at by a rule that could not say 'not applicable' | CNF (a rule with an unstated premise answers anyway, in its default's direction) | FIXED — primary S-lost is a required, finite-asserted input; below `FORMAT_VANISH` = 0.3 (the vanish bar itself, one constant used twice, **no threshold changed**) the verdict is `N/A: no loss to explain (S-lost = X)`. Deviation D-E, spec §13.40; all rows re-folded offline, zero GPU. Before a claim |
| D41 | `sk_repairable` was **fail-open**: `repairable` defaulted to `False` when the S-k pair was missing (ctrl-g1, both halves, S-0 VOID-low-margin), and `NOT repairable` is a **conjunct of H_stage** — so an absent input could only make the program's headline hypothesis *easier* to claim | same fold | H_stage claimable from an absence of evidence, in the one direction that flatters the program | CNF (a conjunct's default is a claim) | FLAGGED in-record — own top-level `sk_repairable` entry per half; the H_stage record carries `sk_conjunct: NOT CHECKED — …`. Spec §13.41. Before a claim |

## 2. The pattern

**24 of 41 were checks that could not fail. 14 were ordinary bugs. 3 were properties of the data.**

A fifth shape joined the four below on 2026-09-03, and it is the one that reaches furthest into the science: **a rule that answers outside its own domain.** `format_verdict` had no way to say "not applicable", so it returned H_format — *supported* — on every row where nothing was lost, which is every benign control (D40). Its sibling `sk_repairable` resolved a missing input toward the permissive side of an H_stage conjunct (D41). Neither is a broken computation; both compute exactly what they were told to, on inputs whose premise nobody stated. The tell is the same as the other four: the check reported the interesting outcome and that outcome carried no information.

The distinction is structural, not about severity. An ordinary bug fails loud when exercised (D31 exits
argparse rc=2; D25 crashes the fill loop). A check that could not fail is silent by construction: it runs,
reports the good outcome, and that outcome carries no information. Four shapes recurred.

- **A control that cannot fire.** The Vast stall-kill sat at 240 min against a 180-min billing ceiling
  evaluated first, so its branch was unreachable; a rental proved it — 34.0 min, 69 GPU samples all
  `sm=0, mem=0`, zero cells, $1.454 (D23). The row-2 permuted-label control was misspelled and named by no
  queue entry (D27). F2 returns `acc: null, n: 0` on every Gemma row (D17); and the benign row's ≈0.19
  margin leaves S-lost with CI [0.14, 0.84] — it cannot separate "no damage" from "total damage" (D18).
- **A stub that does not exercise what it stands for.** `matrix_graft --dryrun` PASSED on a stub returning
  `{before: Forward, after: Forward, manifest}` while every real graft died three minutes into a GPU
  rental at `fwd.batch_size` (D20); `matrix_recovery._stub_context` never called `load_pair` at all, so
  nine attribute names the loader never had were evaluated by nothing, and that same green dry-run covered
  `vlm_skill_eval.readout`, a function which does not exist (D22).
- **A gate that reads a stamp rather than applying its rule.** `matrix_verdicts` read `gates.tokenizer`
  verbatim from the GPU job's stamp, so a corrected threshold could not reach a banked cell without
  re-buying GPU time (D14); `cell_outcome` read a pack-level STATUS per cell, marking 13 complete siblings
  FAILED (D29); `S3_CACHED` had drifted from the bucket, and every manifest copied it as provenance (D34).
- **A null any result would beat.** SUB's comparison was a Haar-random adapter, when two gradient updates
  on one base share that base's input-covariance directions (D19). One rung out, §1.2's fluency rule is
  one-sided, so a before-arm reading 2329× its true value gave ratio 0.0032 and **no flag at all** (D9,
  D10). And a crosscoder with FVU 8.6 still reported "survival 1.0" (D2).

**Four times today a trap the house had already written down never reached the primary instrument**: the
PaliGemma trailing newline (known since REPRICE in June, fixed in `mmlu_cloze`, never in the letter
readout), the item-hash prefix key, the no-BOS ppl protocol (VOIDed in ERLANGEN in August), the
blank-image forward convention. And fail-open is the direction that costs: D30's heartbeat could never say
COMPUTING, so the guard protecting a job would have green-lit killing it.

## 3. What changed structurally

- **Build-time uniqueness assertions** on every pairing-key set as it is built, naming the colliding
  questions — a silent collision is impossible, not unlikely (`matrix_items._assert_unique`, D3–D7).
- **A stub is a contract.** `matrix_models.assert_member` is the one assertion both stubs and the real
  loader pass, mutant-checked (it rejects a bare Forward, a missing key, an extra key, a `model` that is
  not the Forward's, a `None` tokenizer, a wrong `which`); both stubs now call the **real** `load_pair`
  weight-free, so a shape change breaks `--dryrun` instead of a paid instance (D20–D22).
- **Coverage as a verified property with a failing exit code.** `matrix_check.py --coverage` maps every NEW
  cell through the same `gid_kind` the launcher uses — never a re-implementation — exits 1 on any
  launchable leftover, and matches the Vast lane against manifests by job signature. `fill` separates "no
  NEW cells (statuses named)" from `!! UNMATCHED QUEUE ENTRY`, checked before the capacity loop (D26–D28).
- **Dry-runs that exercise real loaders**: `matrix_models --dryrun` calls the real `load_pair` over five
  branches, the ppl dry-run carries a no-start-token stub tokenizer, the graft dry-run drives the
  launcher's own flag string (D20, D31, D37).
- **Gates recomputed offline from banked statistics, never read back from a stamp** — every threshold lives
  in `matrix_core`, applied by `matrix_verdicts` against banked `gates.*_stats`. `ppl_forward_gate` was
  promoted to a verdict on the principle that licenses `k_shell_parity`: it compares two readings of one
  set of weights, so it needs no per-family re-justification (D10, D14).
- **Samples banked for every readout.** §12.11 (no real-inference samples, not quotable) is why the four
  wave-1 jobs were force-killed and all 24 inherited DONE cells flipped to NEW and re-run, each keeping
  `reproduces: [claim ids]` — C1–C5 and C13–C17 become replications, not citations.

## 4. What this says about the program's own claims

**Checked and survived.** The knowledge-readout positive control is row 5c (`gemma-2-2b` against the same
model with a shuffled-label LoRA), verified at
`s3://pg-lineage-769063704696/results/mdl/S1b/5c_beh_5c_graft/op23/out/5c_beh/metrics.json`: **K before
0.5228 discovery / 0.4947 confirmation, after 0.2561 / 0.2421, n = 285 per half** — it roughly halves
under a readout-only lesion, so it sees damage it is designed to see, and D29 nearly discarded exactly
that control as FAILED. The §12.10 preflight reproduces the banked CARREL per-item vectors at agreement
**1.000**, |Δacc| **0.000** (smoke 5), so the pipeline is faithful to C1/C5; D1's re-measurement lifted
every I1 tag.

**Still unmeasured.** The **causal graft column has never produced a number.** No `G` or `W` cell in the
324-cell roster is DONE; every graft pack launched today died before a single cut was measured (D20, D31),
and only `5c_graft` is running, so C4's activation-graft result and C12's gauge-drift hypothesis have no
MENDELEEV measurement behind them. The recovery column has not run either — its seam was rebuilt today,
and per D22 an O-column row still cannot run at all.

**Prior claims affected.** Statuses live in `studies/lineage/CLAIMS_LEDGER.md`, the account in
`2026-09-03_INSTRUMENT_INCIDENT.md`; not restated here. In brief: C6 VOID (D2), C8 untested, C10 VOID on a
failed plant control, and every C1-family number carries confound 32 — the blank-image shell costs the
healthy model **0.158** MMLU accuracy (0.579 text-only → 0.421 in the shell), about half its above-floor
headroom, so every install claim must carry the text-only number beside it.

## 5. The accounting

**37 of 41 defects were caught before they produced a number.** That is the process working: a defect
found before it is read into a result costs GPU-hours and a journal entry, and nothing else.

**Four produced a number.** Three are retractions of banked results — D2 (the crosscoder claim, VOID),
D8 (the two control `ppl` cells, VOID, one a benign hop appearing to *improve* perplexity 4.75×) and D11
(ctrl-g1's sealed-half "benign miss", on a row that was never the benign contrast). The fourth, D1's
cloze-parity reading, was an in-thread overclaim retracted within the hour by reading the artifact; the
claims it threatened were re-measured and survived unchanged.

Neither count is a verdict on the program. On the day it froze, its controls found far more defects in
themselves than in the world — and most had been reporting success while incapable of anything else.
