# Review: the `site` part in `wire` (1d1f69405 against a794c53f2)

Read only, at 1d1f69405, checked out detached in this worktree. No forwards and no dry run. Files read:
- `bytegraft_wire.py`: the diff, plus `run`, `vectors`, `count_items`, `writes`, `NeoXWrites`;
- `bytegraft_join.py`: `Moments`, `ridge`, `map_error`, `choose_ridge`, `dev_prompts`;
- GRAFT step 42 on the study branch (`GRAFT.md:770-807`, at 726f970e3).

Line numbers are in `bytegraft_wire.py` at 1d1f69405 unless named.

What the read decides: on contains_word and then the edit tasks, whether a donor site through a fitted map takes H or Pythia above the
host alone and above both controls (S in F's place; another item's vectors), by count on select, then once on test and fresh.

Blocking defects: none. Non-blocking notes: 6.

## The seven questions

1. **No gold, answer text or label enters the fit or the choice of the ridge weight.**
   - The fit (`fit_sites` :2377-2440) reads `x["context"]` only. The host runs on `[bos] + encode(context)` (`host_sites`). The donors
     parse the prompt alone (`J.start(n, x, False)`), and `_decide` at answer offset 0 appends no answer byte.
   - The prompts (:3239) are question prompts 0-299 plus `BJ.dev_prompts` (join.py:1738-1751: 25 dev items per task of the dev file,
     all twelve tasks, contexts only). Prompts 300-349 are held out and choose the ridge weight. They are questions with no task item.
   - The host's row 0 is left out (:2406).
   - `dev_prompts` leaves out only the published word items' ids and units. So a dev prompt can be a check, select or fit item's own
     context.
     - For such an item the map was fitted on its prompt rows, in sample, and its last prompt row is a deciding row at count time.
     - What the map was fitted to there is the host's own state at that row, which holds no answer. So in-sample fitting can make the map
       predict the host's own vector there a little better; it cannot write the gold.
     - The count's other deciding rows are answer rows, which no fit prompt contains.
     - No leak of the answer, but cleaner without the list items (N2).
2. **Row matching, the algebra and the direction.**
   - In the fit, rows pair host row r with the donor row of the same byte span (`H.row_map` on the prompt's parse, :2405-2410, separately
     for F and for S).
   - In the write, the donor row of deciding row r is `vec["maps"][n][r]`, the same exact-span `row_map` of the view's parse (:2463,
     :2634).
   - So the rule is the same in both, and stricter than "the same last byte".
   - Algebra: `Moments` builds X̃ = [X, 1] with the bias last, and `ridge` solves (X̃ᵀX̃ + λP) A = X̃ᵀY, so X̃ A ≈ Y with
     A ∈ [d_donor + 1, d_host] (join.py:1514-1534). `map_error` measures ‖X̃ A − Y‖ in that same orientation.
   - `site_writes` (:2344-2354) applies `x A[:-1] + A[-1]` for a value. For F − S it applies `(x_F − x_S) A[:-1]` through a map fitted
     from S's site (`site_fit_key` :383-390). Since host ≈ x_S A + b, the predicted change is (x_F − x_S) A: the bias cancels. Correct.
   - The direction is donor width to host width, consistent with the fit.
   - No gate would catch a transposed A at 2048 × 2048 (N1):
     - 27a's self-map is close to the identity, which transposes to itself;
     - 27b's errors are computed in the fit's orientation;
     - 27e uses random maps.
3. **The donor reads and host writes are the named sites, and they are causal.**
   - Donor (`donor_sites` :2326-2341):
     - `resid` l is `hs[l − 1]`, layer l − 1's output, the residual entering l (16 is the final norm's input). `capture` keeps every
       layer's output because `keep_resid` holds all of them.
     - `attn` l is the donor's own `post_attention_layernorm` of its o_proj output (`z[l] @ W[l]ᵀ`), Bolmo's write into the residual.
     - `mlp` l is `post_feedforward_layernorm`'s output, from one more forward (`mlp_blocks`).
   - Host:
     - the fit reads `resid` l2 by a pre-hook on layer l2's input, or the final norm's input when l2 is the layer count, and `attn` l2 at
       `attn_write`: OLMo's `post_attention_layernorm` output, GPT-NeoX's `dense`, Llama's `o_proj` (`host_sites` :2357-2374, `attn_write`
       :624-627);
     - the write goes to the same tensors: `ResidIn`'s pre-hook on layer l2's input (:630-647), `FinalAdd`/`NeoXWrites` at the final
       norm's input, and `DiffHybrid`/`NeoXWrites` where `out` writes (:817-824, :831-834).
     - Fit site and write site are the same by construction.
   - At deciding row r, the donor vector is the donor row whose span equals host token r's span. The donor's patches and states are
     causal over bytes, so it holds bytes up to the end of token r only, and nothing of the token about to be predicted.
   - In `count` the donors parse the prompt plus `bytes(g[:-1])`, as for the weights part (my review of 7831a1a49, item 3). Row r reads
     only bytes up to token r.
4. **The controls.**
   - `"donor": "S"` on an F − S spec sets x to S's own quantity, so x − x_S = 0 exactly and the write is exactly 0. 27c checks first and
     seq equal 0.0.
   - On an F spec it sends S's value through the map fitted from F's site. That is a fair "no skill" input, but outside the map's fitted
     distribution (N4).
   - `"other": true` (count only) takes the donor quantities from the other item's parse at rows matched by `align` around
     `template_bytes`. These are `vectors`' template maps, the same row matching and pairs (`others[which]`) as the weights part's
     other-item control (:2630-2634).
5. **Known answers 27a to 27e** (`site_checks` :2511-2590).
   - **27a.** The host's own site mapped to itself must reach held-out error ≤ 0.01, and the same fit on randomly paired rows must not.
     It can fail, and the input is real (the random pairing runs on the same prompts).
   - **27b.** R's map must beat the mean predictor on held-out rows, and its randomly paired fit must not, within 0.01. It can fail, and
     the input is real. This catches a fit that learned nothing: misaligned rows across prompts, the wrong prompts, a dead site.
   - The ungated check, "a write through the random map moves less", would not catch what 27b misses either. A fit that learned something
     but is applied wrongly (transposed, wrong rows) still moves the host. So leaving it ungated lets nothing extra through.
     - The real exposure is in the application, which 27e covers for placement and nothing covers for orientation (N1).
   - **27c.** S in F's place must score exactly 0, and F must not. Real.
   - **27d.** The H readout against `proc` is recorded, not gated.
   - **27e.** In float64, R, At and Fi through `run` must equal `site_reference` from the layer's definition, and must miss it one layer
     earlier. Real.
     - As on Llama before, the write and the reference touch the same tensors on OLMo, so this checks the layer, the rows and that the
       write happens.
     - It uses fixed random maps, so it says nothing about the fitted map.
6. **A site part composes with weights parts in one forward.**
   - Site writes go into `adds`, `total` or `resid_in`; weights pairs into `WeightsSwap`. Both apply in the same `run` (:817-841).
   - A site write below the weights' layers changes the host stream at the deciding rows. The host's values at the weights' layers are
     then read from that stream, which is how the weights part is defined ("over the host's own values in the joined run").
   - Rows come from the parses, not from any write, so they do not move.
   - Every write is at deciding rows at or after P, so the prefix cache stays valid. `ResidIn` receives the rows shifted by P on the
     cached path.
   - That cached path is not exercised by known answer 8 or by 27e (N3). `count`, the read's measure, runs the full forward.
7. **Specs with no site part.**
   - `score_results`, `count_items` and `run` take the old paths when a spec has no site part.
   - `spec_reason` changes only to allow `other` beside site parts.
   - New at start on H, Pythia and the Llama hosts: known answer 27 and its fits, which add start-up time and can stop a start loudly.
   - Nothing else changes for a spec without a site part.

## Findings

**Blocking defects (a false number would result):** none.

**Non-blocking notes:**

**N1. No gate would catch a transposed map.** Orientation is consistent by reading. Add one check that would fail on a transposed `A`:
apply `site_writes`' own formula to the held-out rows of one fitted key and require the same error as `map_error`. Or fit a host site to
a different host site (resid l → resid l + 1), where the transpose is not the map.

**N2. The fit prompts can include list items' contexts.** They include `dev_prompts`' contexts of every task, which can be check,
select or fit items. No answer enters, but the map is then in sample at those items' prompt rows, including the first deciding row.
Exclude the check, select and fit items of the run's tasks from the site prompts.

**N3. The cached path of site writes is not checked.** `score_site` scores on the cached path (`ResidIn` with rows shifted by P).
Neither known answer 8 nor 27e covers that path. Count runs in full, so the read is unaffected; the fit scores a search climbs are not.
Add one `site` spec to known answer 8's specs.

**N4. The S control on an F spec is off its map's distribution.** On an F spec, `"donor": "S"` sends S's value through F's fitted map.
On an F − S spec it is exactly 0. The other-item control is the informative one; the frozen rule compares each spec with both.

**N5. 27e checks only three host sites.** It checks R, At and Fi (resid at the proportional layer, attn at one layer, the final input).
The other sites share the same code.

**N6. An F-value write is a whole host-state-sized vector.** It is `x A + b`, the host vector the map predicts, so at scale 1 it adds
about one host state at those rows. This is by construction, and the rule's scales of 0.25 to 1 cover it. It is worth remembering when
an F spec "moves" the host: an F − S spec of the same site is the matched comparison.

Verdict: launch.

---

## Check of 3039c1a35 (diff from 1d1f69405)

Read at 3039c1a35, checked out detached. Line numbers are in `bytegraft_wire.py` there. Clear.

1. **(A) My three notes are closed.**
   - N2: `site_dev_prompts` (:2462-2473) leaves out every dev item whose id is a fit item or an item of any list (check, select, test,
     fresh), and every dev item whose context equals one of theirs (`out_ids`, `out_ctx` :3196-3197). The question prompts are not task
     items. So no counted item's prompt can be among the fit prompts, by id or by text.
     - The site maps' key now holds `out_ids`, so the maps behind the first site read (fitted with list prompts) are not reused: they
       are fitted again.
   - N1: known answer 27f (:2584-2599) fits the host's residual to a fixed asymmetric image of itself and applies the fitted map through
     `site_writes` itself on two held-out question prompts. It must reproduce the image within 0.01. The same map with its linear part
     transposed must not. That is the check on the map's direction that was missing.
   - N3: one F − S site spec is in known answer 8's float64 pass (:3253). `score` now passes site specs to `score_site` (:1715), so the
     cached and full paths of a site write are compared.
2. **(B) A right item and its scores.** A right item is a candidate whose `departure` is None, so the host's teacher-forced argmax is
   the gold token at every gold position, and F writes the whole gold greedily (:985-988, :1002-1007).
   - `first` is the gain over the host alone in the log-odds of the gold's first token, against every other token, at the last prompt
     row. A wiring can raise it by making the host surer, or lower it.
   - `seq` and `exact` read the seq view over the gold and the closing.
     - A wiring that takes away one gold token's argmax makes `exact` false at that position (`by_bytes`), unless the token it writes
       instead begins with the whole remaining target.
     - It lowers that position's log-probability in `seq`.
     - Breaking a right item therefore costs score, as intended.
   - `first` alone sees only the first answer token of a right item. A wiring that breaks a later token shows in `seq` and `exact`, not
     in `first`.
3. **Equal weight per item.** `summary` takes the mean over all fit items of both kinds, each with the same weight.
   - `host_alone.exact` is the host alone's by-bytes exact over all fit items. That is the share of right items whose closing the host
     also writes. It is not exactly the share of right items if the host misses some closings, because "right" is judged on the gold
     without its closing.
   - Both greedies start from the start spec's own value: the client's `greedy` scores `[start]` first, and the service's `greedy_path`
     keeps `value_of([start])` as step 0. For the empty start that is 0 on `first` and `seq` and the host alone's level on `exact`.
4. **Right items and the departing items' ids.**
   - Right items come from the same candidates before the reserved tail, under the same `units`, so they are disjoint by id from check,
     select, test and fresh, and by sentence from test and fresh.
   - The departing items are still `good[:FIT_PER_TASK]` from the same loop. So on the four edit tasks with default arguments they keep
     their ids, and earlier wirings are now scored on a superset of their items, given `dev_left_out_for_fresh` = 0 as before.
   - The fit key changed, so the stored fit states are rebuilt once.
5. **Only known answer 3 needed the old set.** It now scores the departing items only, against their own baseline (:3380-3384).
   - Nothing else compares with a number stored under the old fit set:
     - 2a to 2c and 4 compare decoded texts of list or published items;
     - 5's screen is recomputed per fit set (its key holds the fit ids) and compared within the run;
     - 10, 11, 16, 23, 24, 25 and 27 are comparisons within the run;
     - 26c's margin comes from check-list counts.
   - The seq readout's rank correlation with decoded counts (:3413-3415) is saved, not gated. Its `first`, `seq` and `exact` now
     include right items, so its values move.
6. **Counts and decodes use the lists, not the fit items.**
   - Their only contacts with the fit set are known answer 7 (lists outside fit ids) and now the site prompts' exclusion.
   - So a count or decode of a spec without a site part is unchanged.
   - A site spec's count changes because its maps are fitted again without list and fit prompts, which is what (A) asked for.
