# Review of the diff that makes `dist_1`, the host swap (9737895c4 to 458d050cf, worktree `interp_research-bytegraft-tails`, 2026-11-11)

dist_1 may launch after one fix (W1). At an earlier host the S join no longer writes the host's own body's outputs. It writes main's
(S's body is main's), and so does the F join, to first order. The frozen reading ("the join works at this distance") reads the gain
alone, so it can print "works" where the S join gains as much and the skill part is near 0. The gain would then be main's writes, not
F's skill.

The swap itself is right:
- every read of the host goes through `J.models["O"]`, `J.w["O"]` or the hooked module's own weight and norm;
- the revision is loaded from its own snapshot, with no fall-back;
- known answer 18 catches a copy of main;
- each earlier host is freed before the next;
- the distance is computed per tensor on the GPU;
- the cost formula holds.

Weakening item:
- **C1.** "Half of main's gain" is decided on two point values, though the items are the same for every host and a paired interval is
  available.

**State of the worktree when read.** The tip is 458d050cf, but `infra/aws_pg/jobs/bytegraft_join.py` has uncommitted changes. They
are the author's work in progress on `S_rows`; I made no edits. I read every file at 458d050cf (`git show 458d050cf:<path>`), so this
review covers the committed diff only.

Read (read only, nothing run, no dry run):
- `git diff 9737895c4 458d050cf` on the four named files;
- `bytegraft_join.py` at 458d050cf where needed (`:161-170, 188-247, 570-620, 872-985, 1300-1360, 1390-1402, 1520-1530, 1620-1640`);
- `bytegraft_models.py:23-70`;
- `bytegraft_tails.py:160-162`.

Line numbers: `j:` is `bytegraft_join.py` at 458d050cf, `m:` is `bytegraft_models.py`.

Classes: W would make a reported number or verdict wrong; C weakens what a result can carry; N changes no number.

---

## Answers to the questions, in short

1. **The host swap.**
   - **What `as_host` swaps** (j:883-887): `J.models["O"]` and `J.w["O"]`, after asserting the geometry. The memo is cleared.
   - **Every host read follows from it:**
     - `step` and `host` take `O = self.models["O"]` (j:576, 616), so the embeddings, the norms, the body, the final norm and the
       unembedding all come from the swapped host's own forward;
     - in the correction, the host's term is `(z_H ∘ E) w_hᵀ` with `w_h = mod.weight`, the hooked o_proj of the host
       (j:244; `bytegraft_tails.py:160-162`); the donor's term uses `self.w[donor]`, F's or S's own;
     - the landed size and the new `own` size use the hooked layer's own `post_attention_layernorm` (j:239-244);
     - the decodes of `host_decodes` are `Join.decode` (the step path), which reads `self.models["O"]`;
     - `J.w["O"]` is read only by the identity donor, and known answer 19 checks it: a stale main o_proj there would give z_H W_main −
       z_H W_host ≠ 0;
     - nothing in the dist path reads `o` directly. O_plain (`token_decode(o, …)`), `cached_decode` and `forced_logodds` run for main
       only.
   - **The revision is loaded.** `load(revision=commit)` points `snapshot_path` at `snapshots/<commit>`, and a missing directory raises,
     with no hub fall-back (m:50-55, 58-64). A snapshot holding main's files would show as known answer 18 failing (equal state root)
     and distance 0. A snapshot holding another earlier branch's files would not be caught: N2.
   - **Freeing.** `as_host(J, o)`, `del host` and `torch.cuda.empty_cache()` run before the next load (j:975-978). No record keeps a
     tensor: decodes drop `states` and `logits`, `last_record` holds floats, and `host_facts` holds the two state dicts only locally.
2. **The donors.**
   - **Unchanged.** F and S run on their own bodies. The parses, the row rule (rows in both F's and S's parses) and the row map to O's
     token spans are as before.
   - **The tokenizer** is main's snapshot's for every host (j:1349). The notes say the files are equal at every revision (hub oids);
     the job does not assert it (N1). Known answer 17 checks the embedding's shape, which catches only a size change.
   - **What the S join writes at an earlier host.** S's body is main's (asserted for main, j:1352), so the S join writes main's
     attention outputs on S's parse in place of the host's. The notes say so (qualification 3, and "What assumed the host is main").
   - **Is "skill part = joined to F − joined to S" the right name?** Yes. F and S share the byte interface and differ by Bolmo's
     stage 2, so the difference keeps reading F's skill over S. The gain is the term that changes meaning: W1.
3. **Known answers.**
   - **Main only, and why that loses nothing for the earlier hosts:**
     - 1 reproduces O's stored published rows; the step path against generate it also checks is host-independent code;
     - 3 is heads_1's stored readout on main;
     - 4 is O + P0's root;
     - 10 is join_3's stored records;
     - 2 and 5 (part 1) reappear as 19 and 20;
     - 6 (kept against from-scratch donor parses) is donor-side code that does not depend on the host.
   - **The new ones each can fail and stop** through `gates` and `stop` (j:960-967):
     - 17: names and shapes;
     - 18: root differs (its registered failing input is the identical fake host);
     - 19: own heads as donor;
     - 20: empty set.

     19 and 17 have no registered failing input (N3).
   - **Main's reproduction.** It compares O_plain, O (step path), all and S (F's record is stored, not decoded) with join_3's stored
     strict text, strict flag and old flag. It runs on every one of the 200 word-task items and stops at the first difference.
4. **The readings** (`dist_reading`, j:926-934).
   - **The host's gain.** `summarize` over 2,000 within-task draws of all − alone on the word tasks: paired.
   - **Main's gain** enters as its point value only (j:981). The comparison does not resample both: C1.
   - **Can noise meet "half of main's gain"?** Yes, near the line. With 200 items and about 30% discordant pairs, a host's gain has a
     standard error near 0.04, and main's gain has its own. A host with a true gain 0.03 below the line passes on its point about a
     quarter of the time.
   - **Exclusivity.** "Works" (lower end > 0 and point ≥ main/2) and "fails" (point < main/4 or the interval holds 0) cannot both hold.
     Otherwise "partly".
   - **For a weaker host.** The host alone on the word tasks and its first-token accuracy on 50 pair_1 questions are printed, not gated,
     with the note that a low gain at a weaker host means less (j:1629-1632, summary). These guard against reading a weak host's low
     gain as a failure. They do not guard against W1.
5. **The distance** (`host_facts`, j:872-880).
   - **Same tensors for every host.** sqrt(Σ‖W_host − W_main‖² / Σ‖W_main‖²) over the `BODY_KEY` tensors (16 × 11 = 176: q, k, v, o,
     q_norm, k_norm, gate, up, down and the two layer norms), in float64.
   - **Memory.** It runs one tensor at a time on the models' device. The largest transient is three float64 copies of an 8,192 × 2,048
     tensor (about 0.4 GB), never two full extra models. The state root takes one CPU copy of the host (5.9 GB) for a moment.
   - **Peak.** GPU: F, S, main and one host (about 4 × 5.9 GB), plus join_3's activations and donor states, about 25 GB of 46.
     Host: join_3's 17.9 GB plus 5.9 GB.
6. **Cost.**
   - **The formula holds.** With H = 4, s = 1,575 and j = 0.17: 7.5 + 4 × (2 × 1,575 × 0.17 + 0.02 × 1,575)/60 = 37.8, + 0.5 +
     3 × (1 + 2 × 20 × 7.9 × 0.17 / 60) = 5.7, about 51.5 GPU-minutes.
   - **The `--max-minutes 45` stop** multiplies the joined estimate by the number of hosts (j:1525) and gives about 38, so it lets the
     run through; the remaining 13 minutes are loading, main's known answers and the host checks, as the notes state.

---

## Findings that would make a reported number or verdict wrong

### W1. At an earlier host the reading takes the gain alone, but the gain can be main's writes, which the S join also gives (j:926-934, 981-984)

- **What the code does.** Per host, it reads "works / partly / fails" from gain = joined to F − alone against main's gain. The skill
  part (joined to F − joined to S) is recorded but enters no reading.
- **What changes away from main.** At main the S join writes outputs of the host's own body, so the gain and the skill part differ only
  by S's no-skill effect (join_3: S 0.190 against O alone 0.227). At an earlier host, S's and F's corrections both replace the host's
  attention outputs with main-body outputs (S's body is main's; F's is main's plus Bolmo's stage 2). The gain then includes "main's
  attention outputs in a less-trained host", and only the skill part removes it.
- **Input on which the reading is wrong.** The 10% host has alone 0.10, joined to F 0.40, joined to S 0.38, with main's gain 0.35. The
  gain is 0.30, interval above 0, at least half of main's: "the join works at this distance". The skill part is 0.02 with an interval
  holding 0. The sentence, and the next step it decides ("the next host is an unrelated network with a small map"), rest on a gain that
  the no-skill donor gives as well.
- **Fix (smallest).** Apply the same frozen rule to the skill part against main's skill part, and print that reading beside the gain's.
  When the gain's reading is "works" or "partly" and the skill part's interval holds 0, append "(the S join gains as much: main's
  writes, not F's skill)". This is the same pattern as pair_1's "(control moved)". Which sentence decides the next step is the
  coordinator's choice.

---

## Findings that weaken what a result can carry

### C1. "Half of main's gain" is decided on two point values (j:930, 981)

- **What the code does.** It compares the host's point gain with half (and a quarter) of main's point gain.
- **Why a paired interval is possible.** The 200 items, and `task_draws`' indices, are the same for every host. So the per-draw
  difference gain_host − gain_main/2 can be bootstrapped with both gains resampled together.
- **Fix.** Record, per host, the paired intervals of gain_host − gain_main/2 and gain_host − gain_main/4, and print them beside the
  reading, so a reader sees when the line is decided inside noise. The frozen rule stays as written.

---

## Small items

- **N1.** The tokenizer is not asserted equal across revisions; the notes read the hub's oids. If the synced snapshots carry
  `tokenizer.json`, assert each one's bytes equal main's when its host loads.
- **N2.** Known answer 18 shows only that the loaded weights are not main's. The notes have the hub's sha256 of each branch's
  safetensors. Store them in `HOST_REVISIONS` and assert the snapshot's files against them, or at least their sizes and header hash, so
  a mislabelled snapshot cannot pass as another step count.
- **N3.** Known answers 17 and 19 have no registered failing input. For example, a fake host with one tensor renamed (17), and an
  `as_host` that leaves `J.w["O"]` at main's (19).
- **N4.** Record per host the count of items where the host alone's text differs from main alone's: a positive check that the swap
  changed outputs. The permuted fake gives main's tokens alone, so it would read 0 there; on the real hosts it should not.
- **N5.** `o_p0 = M.apply(o_state, p0)` (j:1355) still runs, though O + P0 is not decoded under `f_stored`: about 4 GB of host memory
  for nothing.
- **N6.** After the seed, every job that names `models--allenai--OLMo-2-0425-1B` pulls all four snapshots (23.8 GB). The notes say
  so. Name main's snapshot path in the other jobs' `--weights`, or seed the earlier hosts under a separate key.

---

## What I checked and found correct

- `HOST_REVISIONS`: names to commits and steps, main's commit asserted equal to the pin (j:161-170, 1332).
- The argument checks: main first, known names, no repeats, `--earlier-strict`, joins exactly `all,S`, no `--localize` (j:1306-1310).
- The items: join_3's 480 asserted equal to its metrics ids before the word tasks are kept (200; j:1394-1400). `dec` is built after,
  so it holds the 200.
- `own_size` is taken before the correction from the same `out[0]` and rows (j:188-190, 243). It changes no output, so the
  reproduction of join_3 is unaffected.
- `host_record`: accuracy, gain and skill part with paired intervals; tokens differing from alone; landed over own, the mean over
  layer-steps with own > 0 (j:912-923). For main it reads the main loop's records, for the others `host_decodes`; both are strict step
  paths.
- `run_dist`: per-host records saved, decodes appended with the host's name, sanity score on main's object and on each host
  (j:948-984).
- F's stored record is used and F is not decoded; no O + P0 decode; known answer 7 skipped (`f_stored`).

## What I did not check

- The dry run (not run, by instruction).
- The seeded snapshots (not yet seeded): their files, the tokenizer bytes, the sha256 per branch.
- The uncommitted working-tree changes to `bytegraft_join.py` (`S_rows`); the coordinator will send that diff.

---

## Findings

| # | Where | What is wrong | Smallest fix |
|---|---|---|---|
| W1 | j:926-934, 981-984 | At earlier hosts the reading uses the gain, which main's writes (the S join) can give; the skill part enters no reading | Apply the rule to the skill part too and print it; qualify "works"/"partly" when the skill part's interval holds 0 |
| C1 | j:930, 981 | "Half of main's gain" on point values though a paired interval is available | Record paired intervals of gain_host − gain_main/2 and − gain_main/4 |

Verdict: dist_1 may launch after W1 (a printed second reading and a qualifier, no compute). C1 and N1 to N4 are records and asserts that
could go in with it.
