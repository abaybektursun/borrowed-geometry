# SPEC12 LOWLAYER build notes, stage 1 (builder, 2026-11-03)

The harvest stage and the capture job are built and dry-run green; the clusterer requests are prepared and unanswered. Poles file `studies/reuse/inputs/lowlayer_poles.json`, sha256 `613107792778ba033987c9ebe03172eeb2174157790130c947008da4cdbfc3c2` (manifest `manifest_lowlayer_1d31fbecf393.json`): 128 new poles on 64 neurons, 16 neurons per layer 0 to 3, plus 8 known poles. Branch `research/lowlayer`, commits `520d0cafb` (draw), `1014b7917` (job, steps, dry run; the poles file re-made with its corpus record), `2008e6751` (clusterer requests), and the commit holding this file. Nothing was launched, uploaded, answered or downloaded.

## 1. What was built

| file | what |
|---|---|
| `studies/reuse/scripts/build_lowlayer_poles.py` | the draw, the exclusions, the positions and the known poles → `inputs/lowlayer_poles.json` and its manifest |
| `infra/aws_pg/jobs/reuse_lowlayer.py` | one load: the two captures per position, four gates, `lowlayer/<pole>.npz`, `metrics.json` after every pole |
| `infra/aws_pg/steps/reuse_lowlayer.json` | 16 steps, T_15 first, then T_0 to T_14; `--items` and `--corpus` read from S3 |
| `infra/aws_pg/jobs/reuse_dryrun_lowlayer.py` | the job's code path on CPU with a tiny OLMo 3, a synthetic corpus and a planted bank; every gate fed its failing input |
| `studies/reuse/scripts/prepare_lowlayer_clusters.py` | runs the explain study's `positions` and `prepare-clusters` unchanged, through a harvest view (§5) |
| `studies/reuse/results/lowlayer/clusters/` | `poles.json`, `lowlayer_clusters_manifest.json`, and `explain/` (requests, plans, positions, manifest, an empty `responses/`) |

**The draw.** One `numpy.random.default_rng(12)`. For each layer 0, 1, 2, 3 in that order, one `rng.permutation(11008)`. The layer takes the first 16 neurons in that order that pass two filters:
- not among the 40 ALREADY-CLEAN neurons of layers 0 to 3 (37 of S, 3 of S_gate, read from `bank/w3/o7/draw/S.json` and `S_gate.json`);
- not RARE.

Both poles of each neuron are taken, ordered by layer, then draw order, + before −. The first pole is L00N7551+. No permutation reached an excluded neuron before its 16th pick: 0 skipped as drawn, 0 skipped as RARE, on every layer. The chosen neurons per layer are printed by the script and stored in `draw.chosen`.
- **RARE.** The harvest's W1 rule as `neurons_verdict.is_rare` applies it (`neurons_verdict.py` L267–269, `RARE_DENSITY = 50` at L54): max_abs = 0 or density < 50. It is read from the grid's T_15 `stats/layer_0<L>.npz`, and a neuron is excluded if either pole is RARE.
- **The RARE rule has no room in layers 0 to 3.** No neuron there is RARE. The minimum density is 557 on the grid's T_15 stats and 1,261 on W1's 50M-token T_15 stats.

**Contents of the poles file.**
- Per new pole: the 50 T_15 top positions (`topk tok[n, sign]`, rank order) with a, g, u, the T_15 q999, max_abs and density, and the document id of every position (`doc_offsets.npy`, searchsorted right − 1). Asserted: every slot is filled, no position sits at window position 0, every position is inside the windowed 20,570,112 tokens, and a is in rank order of the pole's sign.
- Known poles: the first two poles of each layer in `poles.json` order (L00N181±, L01N30±, L02N58±, L03N1487±), each with its positions (`positions.npz`, asserted equal to topk) and its `exemplar_a` at all 16 loads.
- For L03N1487+, the one known pole with a SPEC8 third-set case: SPEC8's banked `dating/L03N1487+__c0.npz` and `__c1.npz` at all 16 loads (side, tok, aP; 21 and 15 contexts), each with its sha256.
- The corpus record (tokens.npy sha256 equal to the grid's, doc_offsets sha256) and the sha256 of every bank file read.

Position counts: 6,800 positions in 3,948 distinct windows. Summed over poles, each pole's distinct windows give 5,418.

**The job, per load.** The 8 known poles are captured first, then the 128 new poles. For each pole:
- **(i) a_h, the harvest condition.** Each distinct 2,048-token window of the pole's positions is forwarded once, `[BOS] + tokens[w·2048 : (w+1)·2048]`, in bf16, 8 windows per forward (the harvest's batch). `MLPTap` hooks give the bf16 gate_proj and up_proj outputs, and a = act(g.float()) · u.float() is read at window index `t % 2048`. This is exactly `neurons_harvest.run`'s `on_layer` (harvest worktree L653–658), and a_h is stored as float32.
- **(ii) gP, uP, aP, SPEC8's instrument.** `unite_route.capture` with the 256-token window, BOS first, batch 32, then `reuse_dating.Job.gu`.
- **Where the forward stops.** Both forwards stop after the pole's own layer L (≤ 3).
- **Output.** `lowlayer/<pole>.npz` holds t, pole, tok, doc, a_h, gP, uP and aP. `metrics.json` is rewritten after every pole. It carries per pole s_P(t) = median aP and the median of |aP − sign·a_h| / |sign·a_h|, which is SPEC12 §8's reported window difference.
- **Gates, in run order, each asserted with its failing input asserted to fail.**
  - Known number (i): the 400 known-pole contexts against `exemplar_a` at this load, median |a_h − bank| / |bank| ≤ 0.02. The failing input is the previous load's bank (T_0: the T_1 bank).
  - Known number (ii): L03N1487+'s two cases, J and O* each in its own capture as `reuse_dating.Job.case` does, against SPEC8's aP at this load, median ≤ 0.05. The failing input is the next load's bank (T_15: the T_14 bank).
  - Capture identity: the first new pole's first 20 positions are captured twice by each route. a_h must differ by exactly 0 and aP by under 1e-5. The failing input reads neuron n at layer L + 1 from the second call and must differ by more than 1e-5.
  - At T_15 only: the 6,400 new-pole contexts' a_h against the banked topk.a, ≤ 0.02. The failing input is the same bank in reversed rank order.
  - Completeness: every npz is read back from disk. All 136 poles × 50 positions must be present, with tok and doc equal to the items' and a_h, gP, uP and aP finite.
- **Samples.** `samples/known.json` and `samples/new.json` hold the first two contexts of each known pole and of the first three new poles: rendered text, marked token, a_h, aP and the bank value.
- **Init checks.** The job checks every pole's document ids against the corpus offsets, and `main()` checks the corpus tokens' sha256 against the items' record.

**Room for the failing inputs, from the banks before any forward.**
- Known (i): consecutive loads' `exemplar_a` on the 8 known poles differ by a median of at least 0.40 (T_14 against T_15: 0.43; T_0 against T_1: 1.01).
- Known (ii): SPEC8's L03N1487+ captures differ between adjacent loads by at least 0.28.
- Both lines (0.02, 0.05) are far below those values.

**Offline gate on the real inputs** (scratch, not committed). The job ran on the real items and corpus with a tiny random OLMo 3 of the real width (11,008 neurons, hidden 64, the real tokenizer):
- `Job.__init__` passed the doc-id check on all 136 poles.
- `pole()` ran on two new poles at window 2,048, 47 windows each. a_h agreed with an independent full-window `down_proj` pre-hook read to bf16 rounding (−2.6175e-07 against −2.6263e-07).
- The identity read 0 and 0. Its failing inputs read 0.0014.
- The npz dtypes and shapes are as specified.

## 2. Reused functions

- `infra/pg/unite_route.py`: `capture` L80, `upto_layer` L70, `pole_unit` L33, `pack` L52 (through capture), `HARVEST_WINDOW` L26.
- `infra/pg/neurons_harvest.py` (this worktree's copy; it differs from the harvest worktree's only in `text_tower`'s Qwen3.5 branch): `MLPTap` L161 (`run` L187), `forward` L203, `text_tower` L126, `act_name` L146, `decoder` L418, `context` L423, `load_model` L134, `dump` L66, `utc` L62.
- `infra/aws_pg/jobs/reuse_dating.py`: `Job.gu` L104, `REVISION` L50. `infra/aws_pg/jobs/reuse_ablate.py`: `Job.write` L110, `Job.kw` L114, `Job.t_index` L118.
- `infra/pg/reuse_ablate.py`: `LENGTH` L29, `n_forwarded` L41. `infra/pg/reuse_birth.py`: `memory_start` L134, `memory_gb` L139.
- `infra/aws_pg/jobs/neurons_harvest.py`: `fetch` L23, `fetch_corpus` L35, `download` L44. `infra/pg/neurons_corpus.py`: `load_tok` L196. `infra/pg/diff_harvest.py`: `hf_online_setup` L30.
- Dry run: `infra/aws_pg/jobs/neuron_off_dryrun.py`: `tiny_tokenizer` L55, `VOCAB` L27.
- Harvest rules cited, not imported: `../interp_research-neurons-harvest/infra/pg/neurons_harvest.py` `run` `windows()` L577 (BOS first, windows at multiples of 2,048) and `on_layer` L653–658 (a in fp32 from bf16 g and u; window position 0 kept apart). Also `../interp_research-neurons-explain/infra/pg/neurons_verdict.py` `is_rare` L267 and `RARE_DENSITY` L54.
- Explain study (`../interp_research-neurons-explain`, HEAD `dce6f9810`, run as a subprocess, code unchanged): `neurons_explain.py` `cmd_positions` L801, `check_positions` L827, `cmd_prepare_clusters` L853, `partition_errors` L884, `echo_errors` L900, `cmd_collect_clusters` L912, `validation` L486, `cmd_reject` L513. Also `neurons_llm.py` `_validate` L241, `collect_many` L325, `reject_many` L375.
- `studies/reuse/scripts/sniper_items.py`: the HOME, HV, EX, CORPUS, GRID, S_DIR paths, `sha256` and `parse`.

## 3. Dry run

`/Users/abaybektursun/projects/interp_research-neurons-harvest/.venv/bin/python -m infra.aws_pg.jobs.reuse_dryrun_lowlayer --out <scratch>/dry_lowlayer` takes 16 s on CPU.

Setup:
- A tiny bf16 OLMo 3 (5 layers, hidden 64, 96 neurons), one random model per load.
- 12 windows of 512 tokens.
- A bank planted by a route independent of the job's: the model's own `down_proj` input for the harvest condition, and single-context forwards with gate_proj/up_proj hooks for SPEC8's a_P.
- 16 new poles and 8 known poles, one SPEC8 case.
- The job runs at T_15, T_0, T_1 and T_14.

What it shows:
- Layer 4 never runs.
- The harvest windows forwarded equal the distinct windows per pole plus the identity's.
- a_h equals the reference to within a 0.0023 median relative difference.
- a_P equals sign·a_h to 3.5e-08 where the 512-token prefix fits in 256 tokens, and differs by 0.94 to 5.1 beyond. The two windows are therefore different objects.
- Each gate, fed its failing input, stops the job with its record `pass: false`.

```
T_15 {"known_harvest": 0.0015819338779917598, "known_harvest_failing": 2.7566900423886995, "known_instrument": 0.0, "known_instrument_failing": 1.4207528674312284, "identity_a_h": 0.0, "identity_a_P": 0.0, "identity_failing_a_h": 0.016059818575740792, "identity_failing_a_P": 0.01605981760108867, "a_h_vs_reference_max_median_rel": 0.0021016772826208093, "aP_vs_a_h_prefix_le_256": 3.5144941858819476e-08, "aP_vs_a_h_prefix_gt_256": 0.9358102562281121, "harvest_windows": 159, "layer4_calls": 0, "known_harvest_new_T15": 0.0016126428190026821, "known_harvest_new_T15_failing": 0.22400042718338836}
T_0 {"known_harvest": 0.0017441345411684315, "known_harvest_failing": 0.9941682706230499, "known_instrument": 0.0, "known_instrument_failing": 1.0026490533515395, ...}
T_1 {"known_harvest": 0.0015814131742833701, "known_harvest_failing": 1.468176271460736, "known_instrument": 0.0, "known_instrument_failing": 6.6330792688445674, ...}
T_14 {"known_harvest": 0.001652477380061094, "known_harvest_failing": 1.553351390279949, "known_instrument": 0.0, "known_instrument_failing": 2.530388841847821, ...}
failing input: {"gate": "known_harvest", "message": "known number (harvest condition) failed: 2.7566900423886995", "recorded": {"median_rel_diff": 2.7566900423886995, "tol": 0.02, "pass": false}}
failing input: {"gate": "known_instrument", "message": "known number (SPEC8 instrument) failed: 1.4207528674312284", "recorded": {"median_rel_diff": 1.4207528674312284, "tol": 0.05, "pass": false}}
failing input: {"gate": "known_harvest_new_T15", "message": "known number (harvest condition, new poles at T_15) failed: 0.22400042718338836", "recorded": {"median_rel_diff": 0.22400042718338836, "tol": 0.02, "pass": false}}
failing input: {"gate": "capture_identity", "second_capture": "layer L + 1", "record": {"max_abs_diff": 0.016059818575740792, "tol": 0.0, "pass": false, "failing_input_max_abs_diff": 0.016059818575740792, "failing_input_line": 1e-05, "failing_input_failed": true}}
failing input: {"gate": "completeness", "non_finite": {"L00N10+": ["non-finite a_h, gP, uP or aP"]}, "missing": ["L00N10+"]}
REUSE_DRYRUN_LOWLAYER_OK
```

Known (ii) reads exactly 0.0 in the dry run. The planted reference (one context per forward, no padding) and the job's batched, padded capture read the same bf16 gate/up outputs and do the same float64 arithmetic, and on CPU each row's arithmetic does not depend on the other rows. On the GPU, kernels and batch shapes can differ, so known (ii) may read above 0 there. For scale, SPEC8's per-load known number against the harvest bank read 0 to 0.00025 on the same `unite_route.capture` route (`JOURNAL.md`, the SPEC8 STATUS entry).

## 4. Cost per load

- Harvest condition: 5,418 window forwards of 2,049 tokens (per-pole distinct windows; 40 more for the identity). Each stops at the pole's layer, which gives 27.6 M token-layers. Stopping every pole after layer 3 would give 44.4 M.
- Instrument: 6,800 captures of at most 257 tokens, 1.64 M tokens (2 × 20 more for the identity and 36 for known (ii)).
- Batches: 8 windows per harvest forward (about 16 k tokens), 32 contexts per instrument forward.
- Memory, not measured on a GPU:
  - the bf16 model is 14.6 GB, loaded whole as `reuse_dating` does;
  - one harvest forward holds gate and up outputs of 8 × 2,049 × 11,008 bf16, 0.36 GB each, plus a few tensors of that size;
  - the estimated peak is under 20 GB on the L40S's 48 GB. SPEC8's loads peaked at 19.7 to 21.3 GB with the same model load.
- Throughput: SPEC8 measured 25 k tokens/s for 256-token captures over layers averaging about 9, which is about 225 k token-layers/s.
- Estimate per load:
  - download 120 s (SPEC8: 115 to 121 s);
  - load 5 s;
  - harvest windows about 125 s;
  - instrument 20 to 50 s;
  - gates and samples under 15 s;
  - about 300 s in all, about 5 minutes.
- 16 loads: about 80 minutes plus boot, **1.4 GPU-h [1.1, 2.2]** on a g6e.2xlarge, against SPEC12 §7's 2.5 [1.5, 4.0]. Downloads are about 40 % of the total.

## 5. Clusterer requests, and how the answering must run

**The one change.** `prepare-clusters` checks the harvest's own `poles/positions.npz` (`check_positions` L827–844). The grid's T_15 directory lists only its 640 poles there, so every new pole is refused. The adapter therefore passes a temporary harvest view: symlinks to the grid T_15 `manifest.json`, `topk/` and `stats/`, with no `poles/`. `check_positions` then takes its other branch and compares `positions.npz` with `topk/` for every pole. No line of the explain code changed. It runs from the explain worktree with `PYTHONDONTWRITEBYTECODE=1`, and `git status` there is clean after the run.

**Known number of the route.** The same view and the same two commands on two W4 poles (L00N181+ and L03N1487+, seed 1, a temporary out) reproduce W4's requests for each pole and sample: system, user, schema and model are byte-identical, and the echo ranks are equal. The record is `lowlayer_clusters_manifest.json → known_number`.

**Settings, all W4's.**
- prompt `clusterer.md` v2, sha256 `5d8b55ca…` (checked in `explain/manifest.json`);
- model id `anthropic/claude-sonnet-5-5`, as W4's request lines name it;
- temperature 1.0, max_tokens 16,000;
- two samples per pole;
- opaque ids `clusterer:llc:<k>` in random order.

The batch is `llc`, seed 4114.

**Layout.** Under `studies/reuse/results/lowlayer/clusters/`:
- `poles.json`: the 128 new poles, the `--poles` input;
- `lowlayer_clusters_manifest.json`: the commands, the explain HEAD, the code sha256s, the view's targets with sha256, the counts, the known number;
- `explain/manifest.json`: the explain code's own record of prompts, seeds and batches;
- `explain/positions.npz` and `positions_poles.json`: equal to the poles file's positions (asserted);
- `explain/requests/llc-clusterer-s0.jsonl` and `llc-clusterer-s1.jsonl`: 128 lines each, `{id, role, model, temperature, max_tokens, system, user, schema}`. The user text has a median of 54,144 characters and a maximum of 65,710, and starts `Pole <id>: the <sign> pole of neuron <n> in layer <L> of 32.`;
- `explain/plans/llc-clusterer.jsonl`: id → pole, sample, n_valid = 50, double_negative_ranks. Seven poles have any double-negative rank;
- `explain/responses/`: empty (`.gitkeep`).

**How a Sonnet answering agent reads a request and writes an answer.** The rules are those of the explain study's `infra/pg/neurons_prompts/MANUAL_BACKEND.md`, its 2026-10-21 chunking note, and the hardened chain of the ALREADY-CLEAN journal (2026-10-23 F16, 2026-10-24 F13, F15 and F22).

1. **Chunk.** `python3 -I ../interp_research-drafts/studies/already-clean/runbook/manual_chunks.py <OUT>/explain llc-clusterer-s<k> 5 <chunkdir> <OUT>/explain/plans/llc-clusterer.jsonl pole`, once per sample file, into a fresh directory outside the repo.
   - This writes `chunk_NNN/r<i>/{meta.json, system.txt, user.txt, schema.json}` with at most 5 requests per chunk and never two requests of one pole in one chunk.
   - Samples s0 and s1 of a pole go to different agents.
2. **Agent.** One fresh Sonnet subagent per chunk, at most two at once (user's order).
   - The agent is given only the chunk path, its output path `<chunkdir>/chunk_NNN.out.jsonl`, and MANUAL_BACKEND.md's brief.
   - It never sees `plans/`, other batches, the spec or any other file.
   - It must open every `r<i>/user.txt` with the Read tool in full: no offset or limit, no `head`, `cut` or `cat` excerpts. F15: 200 W4 sample-1 answers were made from excerpts.
   - A Read result that stops early must be re-read with `allow_large`. F22: one 73 kB `user.txt` came back cut without warning.
   - It follows `system.txt` as instructions and answers `user.txt`.
3. **Answer line.** One line per request in the `.out.jsonl`: `{"id": "<request id>", "model": "anthropic/claude-sonnet-5-5", "text": "<one JSON object valid under schema.json, as a string>", "utc": "<YYYY-MM-DDTHH:MM:SSZ, the real time>"}`. No prose and no code fences inside `text`.
   - The object is `{"clusters": [{"c", "name", "echo", "exemplar_ranks"}...], "pairs": [{"a", "b", "relation"}...]}`.
   - Partition check (`partition_errors`): the clusters are numbered 0..m−1, `exemplar_ranks` covers ranks 0..49 exactly once, and `pairs` relates every pair of clusters exactly once.
   - Echo check (`echo_errors`): at most one cluster has `echo: true`, and it holds exactly the double-negative ranks (g < 0 and u < 0, the `g- u-` tag in the context lines); with none, no cluster is echo.
4. **Audit before import.** Run `../interp_research-drafts/studies/already-clean/runbook/chk_calls.py <agent transcript jsonl> <chunk dir>`.
   - It checks that every `user.txt` was opened with Read in full, that the only Write target is the out file, that only Read, Write and Bash (`ls` and `date -u`) were used, and that the out file was Read after it was last written.
   - Then run `chk_full.py <agent transcript jsonl> <chunk dir>`: every line of 20 or more characters of every `user.txt` must appear verbatim in the Read results of that file.
   - A chunk that fails is not imported.
5. **Import.** `python3 -I ../interp_research-drafts/studies/already-clean/runbook/manual_import.py <OUT>/explain llc-clusterer-s<k> <chunkdir>/chunk_NNN.out.jsonl`.
   - It keeps rows with exactly the keys id, model, text and utc, an id that is pending, the request's model, a utc within the last 24 h, and text that parses as a JSON object.
   - It appends them to `responses/llc-clusterer-s<k>.jsonl` with `"backend": "manual"`. Every other row is listed and stays pending.
6. **Reject and re-ask.** From the explain worktree: `python -m infra.pg.neurons_explain reject --out <OUT> --batch llc --roles clusterer --backend manual --max-attempts <cap>`.
   - It applies collect's exact checks (schema, partition, echo) and moves each refused line to `responses/llc-clusterer-s<k>.rejected.jsonl` with the reason, so the id is pending again.
   - The rejection that reaches `<cap>` writes `responses/llc-clusterer-s<k>.declined.jsonl`; that id is never asked again, and `collect-clusters` records it as declined (the pole leaves the dating).
   - Re-chunk the pending ids (step 1 skips answered and declined ids) and repeat 2 to 6. `manual_cycle.sh` does steps 5, 6 and the pending count, but with `--backend mixed`. A purely manual batch takes `--backend manual`; the validator accepts the `backend: manual` rows either way.
7. **Collect.** From the explain worktree: `python -m infra.pg.neurons_explain collect-clusters --out <OUT> --batch llc --backend manual`.
   - It refuses, writing nothing, on any missing, extra, repeated, model-mismatched, non-JSON, schema-invalid, non-partition or wrong-echo answer.
   - When every answer passes, it appends `calls.jsonl` (id, role, model, backend, temperature, prompt_sha256, response_sha256, utc) and writes `clusters.jsonl` (pole, sample, clusters, pairs; or pole, sample, declined), and records `models_by_role` in the manifest.
8. **Answering-model record.** W4 also derived `manual_answering_models.jsonl` from the agents' transcripts (`runbook/manual_answering_models.py <explain dir> <subagents dir> <manual chunk root> <out jsonl>`). The coordinator should keep the transcripts of every chunk, so that record can be made.

## 6. Launch (after the coordinator's dry run and tag `reuse-freeze-12a`)

```
aws s3 cp studies/reuse/inputs/lowlayer_poles.json s3://pg-lineage-769063704696/results/reuse/lowlayer/inputs/lowlayer_poles.json --profile fuelos --region us-east-1
aws s3 cp infra/aws_pg/steps/reuse_lowlayer.json s3://pg-lineage-769063704696/results/reuse/lowlayer/1/steps.json --profile fuelos --region us-east-1
./infra/aws_pg/pg run infra.aws_pg.jobs.pipeline --args ' --steps-s3 s3://pg-lineage-769063704696/results/reuse/lowlayer/1/steps.json' --budget-min 180 --type g6e.2xlarge,g6e.4xlarge --no-weights --s3-prefix results/reuse/lowlayer/1 --detach --json
```

Poll `metrics.json` per step (`status: done`), never `job.log`. The uploaded poles file must have sha256 `6131077927…`; each load records `items_sha256` in its `metrics.json`. The clusterer requests do not depend on the capture, so the answering can run in parallel with it.

## 7. Unsettled points for the coordinator (each needs a dated amendment or a confirmation)

1. **Draw mechanics.** SPEC12 says "default_rng(12) over the layer's 11,008 neurons". Built: one generator, one `permutation(11008)` per layer in layer order, taking the first 16 eligible. The other reading is `draw_neurons`' `rng.choice` over the eligible neurons, which gives other neurons.
2. **RARE per neuron, and which stats.** Built: a neuron is excluded if either pole is RARE, read on the grid's T_15 stats (20.57 M tokens). `draw-s` read W1's 50.5 M-token stats. Neither flags any neuron in layers 0 to 3, so the exclusion cannot fire here.
3. **Known poles.** Each layer's "first two poles in poles.json order" are both poles of one neuron (L00N181, L01N30 (an S_gate neuron), L02N58, L03N1487).
   - SPEC12 speaks of "74 low-layer grid poles"; the grid holds 80 (40 neurons × 2).
   - Only L03N1487+ has SPEC8 third-set cases, so known number (ii) rests on one layer-3 pole and 36 contexts at every load.
   - Picking per layer a pole with a SPEC8 case would test (ii) at every layer, for example L00N1929+, L01N369+, L02N91+ and L03N1487+.
4. **Where the forward stops.** SPEC12 says "the forward stopped after layer 3". Built: stopped after each pole's own layer L ≤ 3. The values at L are the same, and the cost is 38 % fewer token-layers. SPEC8's captures also stopped at L. The identity's second call runs to L + 1.
5. **Failing inputs at the ends of the grid.** Known (i) at T_0 reads the T_1 bank, since there is no previous load. Known (ii) at T_15 reads the T_14 bank, since there is no next load.
6. **The T_15 new-pole known number.** SPEC12 names no failing input for this part. Built: the same topk.a in reversed rank order (0.22 in the dry run).
7. **"Median relative difference".** Built: the median over contexts of |x − bank| / |bank|. This is not `unite_stats.known_ratio` (median |x − b| / max|b|), the parent job's 0.01 line. Some banked exemplar activations at the middle loads are near 0 (minimum |b| 1.5e-5 at T_11). The median is robust to a minority of these, but the per-pole values in `metrics.json` will show large ratios on such poles.
8. **Pipeline order.** Built: T_15 first, as SPEC8's banked `steps.json` ran, then T_0 to T_14. T_15 carries the 6,400-context check against topk.a, so a broken capture shows after one load.
9. **Batches.** 8 windows per harvest forward (the harvest's own batch, so the GEMM shapes match the harvest's) and 32 contexts per instrument forward (`reuse_dating`'s). Memory has not been measured on a GPU (§4).
10. **Samples.** SPEC12 §9 step 4 asks for three new poles' 50 contexts with the marked token and a_h at T_15 against topk.a. The job banks rendered text for the first two contexts of each known pole and of three new poles. All 50 are in the npz as tok, a_h and the items' a, and render offline.
11. **Clusterer seed and batch.** 4114 and `llc`. W4's seeds run 4101 to 4113, one new seed per prepare call; I found no written rule beyond that series.
12. **Clusterer harvest view.** The view is the only departure from running the explain code exactly as W4 did (§5), and it is shown equal on two W4 poles.
13. **Re-ask cap.** `reject --max-attempts` defaults to 3. W4's `manual_cycle.sh` used `CAP` 8. SPEC12 §7 predicts 0.17 re-asks per request. The cap sets when a pole is declined and leaves the dating.
14. **Model string versus serving.** The request lines say `anthropic/claude-sonnet-5-5`, as W4's do, and `manual_import.py` requires the answer's `model` to equal it. The answering agents must actually be Sonnet subagents (the user's 2026-10-21 exception), and the record of which model answered comes from the transcripts (§5 step 8).
15. **The window difference.** In 12.4 % of the 6,800 positions (t mod 2,048 ≤ 255), the 2,048-window prefix fits in 256 tokens. There a_h and a_P see the same tokens and differ only by sign and bf16 rounding. SPEC12 §8's reported per-context difference is therefore partly identity by construction. Stage 2 should report it on the other 87.6 % as well.
16. **GPU budget.** My estimate is 1.4 GPU-h [1.1, 2.2] against SPEC12 §7's 2.5 [1.5, 4.0]. The REUSE study stood at 9.64 GPU-h against a 5.0 cap after SPEC8, so the coordinator decides under the standing instruction.
