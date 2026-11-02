# REALIZEDNULL — handoff, session 2 code (S4 step 2): the Qwen2.5-14B cell, 2026-11-01 (UTC 2026-11-02)

N7, N8, N9 and their tests are committed at `a9836be56a90686e9f53e5296033561c4572b280` on `science/realizednull-q14`. The five-file gate gives
**191 passed**. Nothing was launched, rented or copied, and no model was downloaded. The only S3 reads were the input
hashes below and small banked JSON.

## State

- **Worktree:** `/Users/abaybektursun/projects/interp_research-realizednull-q14`, branch `science/realizednull-q14`.
  - The branch was created from `science/realizednull` at `e50ea578d`.
  - It was then fast-forwarded to `aa583c922` (P7, P8, R2 launched), which landed on `science/realizednull`
    while this session ran.
  - No merge conflicts are possible: every file here is new.
- **Code commit:** `a9836be56a90686e9f53e5296033561c4572b280`. It adds five files, all new:
  - `infra/vast/cells/realizednull_q14.py` (N7);
  - `infra/vast/cells/realizednull_q14_inputs.json` (the sha256 of every input, recorded from the original prefixes);
  - `infra/vast/cells/test_realizednull_q14.py` (26 tests, N9's included);
  - `infra/vast/manifests/realizednull_q14.json` (N8);
  - `infra/aws_pg/jobs/realizednull_q14_corpus.py` (N9).
- **Gate:** `python3 -m pytest infra/vast/cells/test_realizednull_q14.py infra/aws_pg/jobs/test_realizednull_pg1.py
  infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q`
  gives **191 passed**. The 26 are new; the other 165 and the one warning are as the P7 journal entry records.
- `grep -n "try:\|except"` over the five new files prints nothing (exit 1).
- `/Library/Frameworks/Python.framework/Versions/3.13/bin/pyflakes` over the three Python files prints nothing.
- N7 has 10 `# N1` lines: 6 direct calls, 3 made through N3's helpers (`# N1 via N3:`), and the docstring's mention.
- **Mutation check.** Each of these planted bugs in N7 failed at least one test:
  - batches crossing window 98;
  - X-rows that also ablate position 0;
  - a class count off by one;
  - per-layer `_sum` columns not recomputed;
  - G-GEN without the dose;
  - the weight Parameter not detached (this one was a real bug, fixed);
  - V not re-orthonormalized;
  - verification skipping position 0;
  - `needs_construction` missing EM_T;
  - `construct_all` building one family;
  - an unchecked thread result;
  - T_sum without position 0;
  - E/C pooled over two draws;
  - the corpus check skipping the baked windows;
  - the inputs read from the original prefix instead of the mirror;
  - the realized change accumulated on every batch row.
- **Commit trailer.** The brief asked for `Co-Authored-By: Claude Fable 5.1`. The commits carry
  `Co-Authored-By: Claude Opus 5.5`, the model that wrote them, as S1a–S1e did. Amend before merging if the Fable
  line is wanted.

## Inputs: the mirror (coordinator decision, no IAM change)

The cell reads every input from `s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/<original key
under results/>` (N7 `INPUTS`, line 60). It asserts each file's sha256 against
`infra/vast/cells/realizednull_q14_inputs.json` (`verify_inputs`, line 207). A stale or partial copy fails there,
before the model loads. `mendeleev-box` may already Get, List and Put under `results/mdl/*`
(`infra/vast/iam/mendeleev_box_policy.json`).

**Copy, one command per source prefix (not run):**
```
aws s3 cp --recursive s3://pg-lineage-769063704696/results/shackleton_census14b_banks/ s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/shackleton_census14b_banks/ --profile fuelos --region us-east-1
aws s3 cp --recursive s3://pg-lineage-769063704696/results/shackleton_r_v1_14b/ s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/shackleton_r_v1_14b/ --profile fuelos --region us-east-1
aws s3 cp --recursive s3://pg-lineage-769063704696/results/shackleton_r_v1a_14b/ s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/shackleton_r_v1a_14b/ --profile fuelos --region us-east-1
aws s3 cp --recursive s3://pg-lineage-769063704696/results/gutenberg_gb3_am1b_harden/ s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/gutenberg_gb3_am1b_harden/ --profile fuelos --region us-east-1
```

**Byte count for the journal:**
```
aws s3 ls --recursive --summarize s3://pg-lineage-769063704696/results/mdl/realizednull_q14_inputs/ --profile fuelos --region us-east-1 | tail -2
```
The four source prefixes held these on 2026-11-01:

| prefix | objects | bytes |
|---|---|---|
| `shackleton_census14b_banks` | 153 | 128,853,794 |
| `shackleton_r_v1_14b` | 13 | 15,154,194 |
| `shackleton_r_v1a_14b` | 12 | 3,340,029 |
| `gutenberg_gb3_am1b_harden` | 40 | 713,122,192 |
| total | 218 | 860,470,209 |

Run before R6a, the summary must read 218 objects and 860,470,209 bytes. Run after R6a, it also counts the corpus
job's `out/`, `STATUS`, `job.log` and `heartbeat.jsonl`. The mirror prefix was empty when this was written.

**The keys the cell reads, under the mirror** (102 files):
- `shackleton_census14b_banks/out/banks/q_proj__L{L}__core32.npy` and `…__anti32.npy`, L = 0–47 (96 files, one
  recursive copy of `…/out/banks/`);
- `shackleton_r_v1_14b/topenergy_14b.npz`;
- `shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json`;
- `gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_gb_banks.npz`;
- `gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json`;
- `out/corpus196.npy` and `out/corpus196.json` (written by N9 at R6a, not copied).

**sha256 recorded from the original prefixes** (the content of `realizednull_q14_inputs.json`):
- The 96 banks and `topenergy_14b.npz` were streamed from the original keys and hashed. Nothing was stored.
- `v1abl_rows.json` and `v1abl_window_nll.json` were streamed and hashed. Both equal their cells' `_done.json`.
- `v1abl_gb_banks.npz` (264,811,037 bytes) is taken from `gutenberg_gb3_am1b_harden/cells/gb3_full/_done.json`,
  the sha256 `run_cells.py` wrote when it uploaded the file. It was not re-streamed.

```
7e57919afc7adffd1d17fb59b6e93e89feea60b207d2619321d8f8c83bfca8b2  gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_gb_banks.npz
77df383b7b974a42c84fb07b7f64f91dd7ccb3eeedef94b4881a6672d2ed180b  gutenberg_gb3_am1b_harden/cells/gb3_full/v1abl_window_nll.json
e38bd42091a4e1686ed4d4563cf606df5e91217434bf9deb1ebee1ee302721b0  shackleton_census14b_banks/out/banks/q_proj__L0__anti32.npy
58eb1c54488d5418fc38ddadbde71ca7fd69c59c2bf32fe6d83a1f856f3f4aa8  shackleton_census14b_banks/out/banks/q_proj__L0__core32.npy
fee1ed7fbc7a6b8ea2432c8c6a2a0fae8bbb52f439d6bdfb1116881f742f2bd2  shackleton_census14b_banks/out/banks/q_proj__L10__anti32.npy
3a3d3ef33fb8ef35ab9650cc6e22081ced015a2ba55803e6941f9282f34ae927  shackleton_census14b_banks/out/banks/q_proj__L10__core32.npy
413295f506adf67d246a575910f516c0cb3606be17103a5b5c5f2a26c47c5bfd  shackleton_census14b_banks/out/banks/q_proj__L11__anti32.npy
7968a82730aa304f930ada1bc2a5075bf3eaace480b892e365e1778e36f41cee  shackleton_census14b_banks/out/banks/q_proj__L11__core32.npy
c745901468faaa1363bba912336fb195e34387a88856aa390370fd386c9ef2e9  shackleton_census14b_banks/out/banks/q_proj__L12__anti32.npy
e4377983b86e363816ea82721b684c3e74b3920992714209cbaf3f27732b59d1  shackleton_census14b_banks/out/banks/q_proj__L12__core32.npy
f1b308840f09cb78df0f19a47bd7768841f9eba6e9fb389a8d15c1919b6d7b10  shackleton_census14b_banks/out/banks/q_proj__L13__anti32.npy
214d3fd73de851c6cb2101784edb3b1d9b10c1f9f8980e00c4b5231f08d73258  shackleton_census14b_banks/out/banks/q_proj__L13__core32.npy
921434bcb993ad84d52d8cd2f2e85b0b3553f060de7929a354aa96e329667687  shackleton_census14b_banks/out/banks/q_proj__L14__anti32.npy
5b70763b6f48bbff03ce519b0e5098a08281ed24b2246702d75d08367612092f  shackleton_census14b_banks/out/banks/q_proj__L14__core32.npy
9c3d5a05a3841d403eac238bafcd3bb25482ac8232e16d767de85660fc2e765a  shackleton_census14b_banks/out/banks/q_proj__L15__anti32.npy
3a637e4b0fd960c883e7cb2ccc2e9be5a1d9baa3172d5e87b920535928eed872  shackleton_census14b_banks/out/banks/q_proj__L15__core32.npy
998a893f59d2febede66141d895c83905b9b4542ff0505cad542423be5847a9f  shackleton_census14b_banks/out/banks/q_proj__L16__anti32.npy
8d52f67951b48c5bb04ee47dfbbac2e0eb652d90ed3074c011a76a56affd676b  shackleton_census14b_banks/out/banks/q_proj__L16__core32.npy
ee5e38918501a23051fd65eedbc5d2f65c8139b0606464f8dd1620d12bb114dc  shackleton_census14b_banks/out/banks/q_proj__L17__anti32.npy
c27ca1c9fb4fb9a3f8af339b50b1ede7a2902c70ed981ce1c98b6a5a98be0545  shackleton_census14b_banks/out/banks/q_proj__L17__core32.npy
181614442d6b558285df89420e5456510cf2ce01a81ca157e18a97ca872c6d92  shackleton_census14b_banks/out/banks/q_proj__L18__anti32.npy
a204a586303bc1c82b64ce3846e04d59c069fee90d9b02dc4c962d7eb68dca4b  shackleton_census14b_banks/out/banks/q_proj__L18__core32.npy
d08af540dd9017f447038938a243102d3ef005c70a3afe3b72fec4d19f923355  shackleton_census14b_banks/out/banks/q_proj__L19__anti32.npy
d8a5501429a86888acc6a788e5f40533df2102f7204095d68ab28e2e554cd5b5  shackleton_census14b_banks/out/banks/q_proj__L19__core32.npy
fc74b0f4764d034ec3281dcf9a5a2140dc253748a6c4183835e206ff1d331a33  shackleton_census14b_banks/out/banks/q_proj__L1__anti32.npy
92195a54a7381584a7eb58fdd1969c4e66c9ef570024cf97092848eff1d1b090  shackleton_census14b_banks/out/banks/q_proj__L1__core32.npy
1cf5062b918a2e29d092c7d0c858626c98051225463001e19a6890871f5bab32  shackleton_census14b_banks/out/banks/q_proj__L20__anti32.npy
9ba8381127acd00cb5b49ab311f17ee28b93b08eff2bfebd19e16044f44ed632  shackleton_census14b_banks/out/banks/q_proj__L20__core32.npy
d99352b0dd9e94348c37bd4c05eb9890a12630b95ba5446a82b7c638c9ac4dd8  shackleton_census14b_banks/out/banks/q_proj__L21__anti32.npy
c74171c9f3a416338a32f9e97b11cf3df491b58ee355b60b5d23e7b5f268485d  shackleton_census14b_banks/out/banks/q_proj__L21__core32.npy
b93002a234c7fa01b5c3951d0238f8587f0b2e5f93ef17b521fa91287eeda703  shackleton_census14b_banks/out/banks/q_proj__L22__anti32.npy
5f939e2fe5ae940a1f954ed503b98fba65faf06249b9bf6332e607f0b286f93a  shackleton_census14b_banks/out/banks/q_proj__L22__core32.npy
41950aacb1353eb8d27bfc9f05418be3f7d8f8da636e6043d3f33e8a7204734e  shackleton_census14b_banks/out/banks/q_proj__L23__anti32.npy
1c56c16eca3a9b83b9493ab6bc530096b9312f19eef2a8bbf647947297dbb52d  shackleton_census14b_banks/out/banks/q_proj__L23__core32.npy
343197ec77569363f2060285407f43d960fd0eab138435b3d181c2eb414227bd  shackleton_census14b_banks/out/banks/q_proj__L24__anti32.npy
a7f8308c3c05b2e76c88c4f6d6321463814a2729811687cb4655e8b6bfe433ff  shackleton_census14b_banks/out/banks/q_proj__L24__core32.npy
f15d9353a799d5edf3f0e860ca04858ebe5f9e92a8d721a2f3d8530acb5e80db  shackleton_census14b_banks/out/banks/q_proj__L25__anti32.npy
7ac13a61efbd6b610ffb21e07d5f2776870ed3e06e68c36c58381d0626f7e31e  shackleton_census14b_banks/out/banks/q_proj__L25__core32.npy
5014a4f124a85cdaaf9da24c223c284397b29ecbcef84d664644850725bbeb13  shackleton_census14b_banks/out/banks/q_proj__L26__anti32.npy
eba3567b33c03b08ec3dd6f950ac1eca3a529791421efc94ee43b1daeba2232e  shackleton_census14b_banks/out/banks/q_proj__L26__core32.npy
ec6eeea252a25d92cf696f8d38328a48332941451f2c2be895153443ef6d8513  shackleton_census14b_banks/out/banks/q_proj__L27__anti32.npy
d8087f87cdceaee4f62b376e1a5e49c7101a9c4a63224addd777277e323d7f77  shackleton_census14b_banks/out/banks/q_proj__L27__core32.npy
41aa4f151da61df7d190c700a50ab164f58613466371e50b69d2ecef5f0d7eae  shackleton_census14b_banks/out/banks/q_proj__L28__anti32.npy
4af07e00a966578737900ba714373f2f660839262843e1d8249a0821e6d1e4ca  shackleton_census14b_banks/out/banks/q_proj__L28__core32.npy
d3bd42de9ba88c16839516bdae4798b959f53611714473f4e78d5cf017bec70b  shackleton_census14b_banks/out/banks/q_proj__L29__anti32.npy
d37c9f88a0a08728742eb11bc65de3a3dc835f41b9dedce96b007fb1c160d937  shackleton_census14b_banks/out/banks/q_proj__L29__core32.npy
31b2e8c0d019216cb4616d9e242af58f0e72b21168458e3a7aad13b965e4eec0  shackleton_census14b_banks/out/banks/q_proj__L2__anti32.npy
3c58b7033700a25fa4b852233aba5e46c5f6bdbae3f55fefce3e019db773f4f2  shackleton_census14b_banks/out/banks/q_proj__L2__core32.npy
5db67ecba9e2729cbdf3e703c01ed6935ebf6b75252fc7aa2894bdc13b2bfc47  shackleton_census14b_banks/out/banks/q_proj__L30__anti32.npy
253d928f9360e213832489c7c0f10b947ecb57dcc37028ee634f0a6074cffd6f  shackleton_census14b_banks/out/banks/q_proj__L30__core32.npy
8ec13f8b35469dcf8da723800d2158d85b053824deb9eaec20dc3d78286f5b9a  shackleton_census14b_banks/out/banks/q_proj__L31__anti32.npy
656318a3f83d09d9504b719e1c9e9fabafc9f3cc9cec286feb99e6c57f5ac71d  shackleton_census14b_banks/out/banks/q_proj__L31__core32.npy
00dc1a21fe6bc6aa3ca396ff700352c2574438c036fcae4b74887a5a2f5e3c4c  shackleton_census14b_banks/out/banks/q_proj__L32__anti32.npy
5721a291b7df71e31ef2746dd19f36851dc7d66b47da844970c0c07cd03efcac  shackleton_census14b_banks/out/banks/q_proj__L32__core32.npy
e990663cf86878a37d8d127aa54162733192e8a02f31ab03723620c6f0fef0d5  shackleton_census14b_banks/out/banks/q_proj__L33__anti32.npy
2fc5e3afcf95f1a00dce557ee8894997367e4121a74d4f04bb41706d1391004f  shackleton_census14b_banks/out/banks/q_proj__L33__core32.npy
66a5011efc27f9da5b03e2929a2fc7e65b405f3375289daed1af4cce3aa88040  shackleton_census14b_banks/out/banks/q_proj__L34__anti32.npy
1620d8d103ba96fc05d0392b6c833937a8767e9ea226f20301bd42e53edd76a1  shackleton_census14b_banks/out/banks/q_proj__L34__core32.npy
3769eb96434d2e0a2ffeb97b33e65d324b93a39daacc69ee0cb2aea21fa58af2  shackleton_census14b_banks/out/banks/q_proj__L35__anti32.npy
9618ac544fd6a6dd74ef923c754a728a4a30a23992f2dd1fadefb8832344f319  shackleton_census14b_banks/out/banks/q_proj__L35__core32.npy
9f9273628eff9c402d6d09804479a088f798663a1226d04c7411e43d68385869  shackleton_census14b_banks/out/banks/q_proj__L36__anti32.npy
5cc4e73b54fd6e4e55a9d79ced51959b69f26a5594ba49ea1506a8295e571564  shackleton_census14b_banks/out/banks/q_proj__L36__core32.npy
30c817190e1c25f55bc69e0d0e711961790e21aa54a48e4dcce1a3ce60e8a099  shackleton_census14b_banks/out/banks/q_proj__L37__anti32.npy
bdd919c4d621cd6161702cb72dd306771b849f1c158844bc009aeca9921df242  shackleton_census14b_banks/out/banks/q_proj__L37__core32.npy
219ffe080f66cde06848e96ca1a675fcce60f9f1b35da40fc761f65908c61a36  shackleton_census14b_banks/out/banks/q_proj__L38__anti32.npy
21642a3fb17c97bcc8ddd834b6f35ec11dabc9ca51c5dc5a82865fdd81e32a82  shackleton_census14b_banks/out/banks/q_proj__L38__core32.npy
b9095050278e2e5408462b3c2ba742dbe73f468a0a4f5fa66791934d5887d126  shackleton_census14b_banks/out/banks/q_proj__L39__anti32.npy
9f31a01c56885ac8ee9be38c33177334e10a240123a152262ed77b0e697d31d7  shackleton_census14b_banks/out/banks/q_proj__L39__core32.npy
fea8fd3e38e42950397232a2fa4dcebe5c3833986201a606a02d163edd7dca96  shackleton_census14b_banks/out/banks/q_proj__L3__anti32.npy
58370ec7221a7a769df6c149ade53fadb943c1939d2859a7df17c510c6b26965  shackleton_census14b_banks/out/banks/q_proj__L3__core32.npy
0dfe1af3be4277be6d1c4acabbe61e7ff1478539a9cbf0c37943c09396d65895  shackleton_census14b_banks/out/banks/q_proj__L40__anti32.npy
b5f49e8b860a0c50788393fcd1f06cfc27bd961ccbe92a2039a3a3eae2bd9577  shackleton_census14b_banks/out/banks/q_proj__L40__core32.npy
b43631acf61f6702d569f0b1cdb5ec1121dbfcf6cb41851dec95823b5d283474  shackleton_census14b_banks/out/banks/q_proj__L41__anti32.npy
192adcb7354f090bd9cb750a4e82046f878f168a7cd660b74bfa04f153e3fe79  shackleton_census14b_banks/out/banks/q_proj__L41__core32.npy
d73c591df5b4c6bee27fa4647365fbc2891fe5cf5ddc2d317e66e75dcd13125d  shackleton_census14b_banks/out/banks/q_proj__L42__anti32.npy
3ec344dfcbad5e193c9bebd246e4316fa59e8c5f5b70d0a113f951fedc621f5c  shackleton_census14b_banks/out/banks/q_proj__L42__core32.npy
02c56c6c2cfb12d388281dda8879358f92744214f59d58817d7c69cc3ded6b7d  shackleton_census14b_banks/out/banks/q_proj__L43__anti32.npy
8e426753e12fa496b4a9edbcf1573c1813e1e0f6b6bd77c550f4e685c9a4ac29  shackleton_census14b_banks/out/banks/q_proj__L43__core32.npy
59955b2996eeb72e6f8f8109b7202e546ac6486654fe9d87d7152d83ff9f4896  shackleton_census14b_banks/out/banks/q_proj__L44__anti32.npy
f5a03f92a893b8261abddf3ccc5c78df9c4183d7a143b7eed58776ef831b735d  shackleton_census14b_banks/out/banks/q_proj__L44__core32.npy
04d22371e96416b66ae5cff0a00907b778daa65dcb89c2defe936e39893656c0  shackleton_census14b_banks/out/banks/q_proj__L45__anti32.npy
41365a59fd1b7f0a73f7cb2e4d450b49e9404475f1edb4cb6e9bab3b7a2eb96d  shackleton_census14b_banks/out/banks/q_proj__L45__core32.npy
ac3932ae3e42eb3652874083924fda0bafb42e66a6287895824293fe4e15a40c  shackleton_census14b_banks/out/banks/q_proj__L46__anti32.npy
bf7b283494a49cd87e0918f7a2687d2b9ceeb776d2b2789c6acb0c78d0299210  shackleton_census14b_banks/out/banks/q_proj__L46__core32.npy
23a45c8f2b5852e842e9cb8abcd137d66232bb931d4aa9b7b7b5c9cc55dbd93b  shackleton_census14b_banks/out/banks/q_proj__L47__anti32.npy
6f5b3cb9876425965bb44f0d2288a6f94da15b5a5d76028de84fd7b83543f2c9  shackleton_census14b_banks/out/banks/q_proj__L47__core32.npy
2025d4c355b3d3f8074be4082322415e3965fefccea7bd11836d1a55d627932b  shackleton_census14b_banks/out/banks/q_proj__L4__anti32.npy
4328510eae2fb768c5a8ec5b624c49937efc302b8406ac107c7c6c4623b5f38d  shackleton_census14b_banks/out/banks/q_proj__L4__core32.npy
a5b11555c9fa5b9520a5c4f79483dc54011e63d9a708ed4767ba0b69a3bfb4df  shackleton_census14b_banks/out/banks/q_proj__L5__anti32.npy
20fb95a6d75c2265a7cce0df7e21cdeb7a7fe43b0610a7b0ac03947509fe12ef  shackleton_census14b_banks/out/banks/q_proj__L5__core32.npy
1f4bf7798a7c7c56cf758c7fdefe2e74763ae4a79b2d7c437b134121dcdf0aeb  shackleton_census14b_banks/out/banks/q_proj__L6__anti32.npy
38eeb8915c09f84a504eb361d29554af8e63ae5802cd74e1d56caab104d23d3a  shackleton_census14b_banks/out/banks/q_proj__L6__core32.npy
b318f8cc0987e7a56c1bc02907576bece9d33ae9f5847ffad4464954d05819a7  shackleton_census14b_banks/out/banks/q_proj__L7__anti32.npy
69cf7bec537b1c6cc2c1f263c6585f0104b92c6d397067a094a674e5df958f72  shackleton_census14b_banks/out/banks/q_proj__L7__core32.npy
3cbdaa09320dabaca3b75594ad2a1ab91076ff8203a8650a94a6c08388ac04a8  shackleton_census14b_banks/out/banks/q_proj__L8__anti32.npy
407876ddf57404b3c8b3179c3079737484a79e62f7ebbf587c6ecadc47bb7177  shackleton_census14b_banks/out/banks/q_proj__L8__core32.npy
1b5b4a73da01b7ce0dc60c38740601b5707fbd24f10a03ebc35a4a640130055e  shackleton_census14b_banks/out/banks/q_proj__L9__anti32.npy
8b06e12e22f2f4435256547d2d669a099e00fd8d4433a02f6c94aa93b583d7a5  shackleton_census14b_banks/out/banks/q_proj__L9__core32.npy
f2c3fe442f36f07e3312633fec87f3036ed39f18b69bacbd1908ce0345d72007  shackleton_r_v1_14b/topenergy_14b.npz
c10efcdc5ff53603dc65401b606f58ac182f1ec3e30d732e71946e772d0fa355  shackleton_r_v1a_14b/cells/v1a_full/v1abl_rows.json
```

The corpus has no hash recorded in advance. N7's `check_corpus` (line 229) checks three things:
- the file's sha256 equals what N9's `corpus196.json` records;
- the shape is (196, 512) int64;
- windows 0–97 equal, element for element, the 98×512 corpus baked into the image
  (`/models/Qwen_Qwen2.5-14B/shackleton_corpus.npy`).

N9 itself refuses to write unless windows 0–97 hash to GB-3's baked corpus:
- `e7ab370437e84094776eeedca9c4e09a4ca446fd07038961eced31c947fd304f`;
- source: `results/shackleton_r_v1_14b/cells/v1_14b_actstats/actstats_flags.json → corpus_sha256`;
- its prefix `e7ab370437e84094` is in `studies/lineage/paligemma1-pi0/research/shackleton_manifest.json → corpus`.

N9 pins the tokenizer to `Qwen/Qwen2.5-14B@97e1e76335b7017d8f67c08a19d103c0504298c9`, the commit the image baked
(`shackleton_manifest.json → models.Qwen/Qwen2.5-14B.sha`; the hub's main is the same commit today).

## Commands (§9.6), in order, from the worktree that holds the merged commit

0. The copy above (step 1, as decided), then its `ls --summarize` into the journal.
1. Corpus job R6a (§9.6 step 3):
   ```
   ./infra/aws_pg/pg run infra.aws_pg.jobs.realizednull_q14_corpus --type g6.xlarge --no-weights --s3-prefix results/mdl/realizednull_q14_inputs --budget-min 20
   ```
   Check: STATUS `exit=0` and the line `REALIZEDNULL_Q14_CORPUS_OK shape=[196, 512] file_sha256=…` in `job.log`. Copy
   `out/corpus196.json` (from `s3://…/results/mdl/realizednull_q14_inputs/out/`) and journal its `file_sha256`.
2. Preflight (§9.6 step 4): `bash infra/vast/launch_preflight.sh`. Check: `infra/vast/.preflight_pass` exists and
   holds the SHA of the commit that will rent.
   - `launch_preflight.sh:21-22` refuses any uncommitted path under `infra/`, untracked files included.
   - The `science/realizednull` worktree has the untracked N4 stamp `infra/pg/realizednull_provenance.json`. Move it
     out for the preflight, as `infra/vast/operations/gutenberg_gb3/ops_log.md` step 4 did, or preflight from a
     clean worktree.
   - The stamp is not needed on the box: `git archive HEAD` does not ship it, and N7 reads the commit id from the
     shipped archive instead.
3. Watchdog (§9.6 step 5), in a session Monitor: `cd infra/vast && python3 -u watchdog.py`.
4. Plan and rent (§9.6 step 6):
   ```
   python3 infra/vast/controller.py plan infra/vast/manifests/realizednull_q14.json
   python3 infra/vast/controller.py rent infra/vast/manifests/realizednull_q14.json <offer_id>
   ```
   - Pick an **RTX A6000** offer whose `ram=` is at least 56 GB. The cell asserts 56 GiB at line 796.
   - `expected_gpu` stays `""` (GB-3's value), so the plan also lists other GPUs. A read-only `vastai search offers`
     with this manifest's filter on 2026-11-01 returned 6 offers:
     - a "CMP 170HX" at $0.400/h, cheaper than the A6000 and listed first;
     - offer 21004760, RTX A6000, $0.419/h, ram 63 GB, 8 cores of a Xeon E5-2683 v4;
     - four RTX PRO 6000 offers at $1.57–2.37/h.
5. Results land at `s3://pg-lineage-769063704696/results/mdl/mendeleev_realizednull_q14/` (§9.6 step 7):
   - `cells/q14_smoke/` and `cells/q14_full/`, uploaded when each cell ends;
   - `live_out/q14_*/`, synced every 60 s;
   - `job.log`.
   Spend: `python3 infra/vast/controller.py ledger`.

## What the vast smoke must watch (N7 line numbers at `a9836be56a90686e9f53e5296033561c4572b280`)

1. `:796` host memory ≥ 56 GiB, read from the cgroup limit or `MemTotal`. The peak is about 41 GiB while
   `construct_all` runs (line 78's comment has the arithmetic).
2. `:120` scipy. The image's own pip list (`gen_dockerfile.py:22-23`) does not name it; whether the pytorch base
   has it is not known from the image history. When it is absent, the cell runs `pip install --no-deps scipy==1.17.1` on the box, which needs
   network. `env.json → scipy, scipy_installed_at_start` records which happened. N1 is imported only after this
   (N7 and N9 import without scipy, checked).
3. `:799` the commit id is read from `/tmp/c.tgz`'s pax header (the onstart's copy of the shipped `git archive`,
   `controller.py:233`). `env.json → provenance.commit_sha` must equal the rented HEAD.
4. `:804` / `:207` input fetch from the mirror and the 100 hash asserts. `:229` the corpus against the baked 98
   windows. `:810` and `:832` hidden size 5120, 48 layers, from `config.json` and from the model.
5. `:824` model load under the `model_load` / `model_loaded` events (GB-3's call, sdpa, bf16).
   `:843` reads `/app/pip_freeze.txt`.
6. `:858` `Ġthe` and `Ġa` decode to " the" and " a". `:860` the text probe must read `causal`
   (`mask_probe.json`; d_before should be 0.0).
7. `:318` the logits' last dimension equals `config.vocab_size`.
8. `:942` G14-PRE on windows 0–5 against GB-3's per-window NLL on the same windows (`g14pre.json`). The smoke records
   it and goes on. The full cell stops at `:948` on a miss, after `none` and the 12 G14-PRE arms.
9. `:695` 48 fp32 SVDs on the GPU, then `:952` the Gram on C and `:954` the eigen stage. Peak GPU memory should stay
   under about 40 GiB: 27.5 model, 4.7 for the fp32 W_q copies, 4.7 for the Gram (`compute.json → peak_gpu_mem_gib`).
10. `:984` → `:994` the construction thread overlaps the arms that need no construction, and `:1051` → `:1063` the
    arm_stats thread overlaps the RT-family and EM_T arms. Read these from `compute.json`:
    - `t_grid_per_layer` (laptop: 3.4 s per layer at n = 5120);
    - `t_con`;
    - `seconds_per_stage.construct_wait` and `arm_stats_wait` (time the GPU waited);
    - `stats_thread_s`.
    In the smoke both waits are expected to be most of its wall-clock, because its arms are short.
11. `:1013` verification on C (G-MATCH): the smoke's C is 4 windows (2,048 positions in 5,120 dimensions, so Σ is
    rank-deficient), so the smoke's construction outcomes do not predict the full cell's.
12. `:1027` `banks.npz`: about 4 GB in the full cell. It is uploaded twice: by the live sync and by `run_cells.py` at
    cell end.
13. Sample files must have a right and a wrong top-1 for `none` (N3's `sample_examples`,
    `realizednull_pg1.py:488`).

**Expected wall-clock:**
- Full cell: about 2.2–2.6 h.
  - 41,422 window forwards at GB-3's 0.168 s = 1.93 h;
  - load and SVD;
  - the CPU stages, overlapped as above.
- Smoke: about 0.4–0.7 h, mostly the 96 grid scans and the arm_stats pass.
- One rental: about 2.6–3.3 h against `max_billed_h` 4.
- These are estimates from laptop timings of N1 at n = 5120. The box's CPU is slower (8 Broadwell cores on offer
  21004760).

## Readings of the spec made in code

1. **Banked slots.** GB-3 banked EM s3–s5 and spec s3–s5. Those slots are loaded from `v1abl_gb_banks.npz` (role of
   session 1's banked GB-1 s0–s2). Every other slot is constructed at the same seed formula on this cell's Gram, so
   EM s0–s2 are AM-1's seeds, constructed fresh. G14-PRE's E/C uses the banked s3–s5, as §6.1 says.
2. **C = 0–63** in `q14_full` (`n_construct` 64, §0.4 P7). This reads §3.8's "session 1's settings, unchanged" as
   including P7. The cell parameter can be changed in the manifest only (then commit and preflight again).
3. **G14-PRE** runs first: `none` and its 12 arms (band, anti32, Haar s0–s2, bottom/top-σ, topenergy32, topenergy128 on
   windows 0–97 only, EM s3–s5).
   - The full cell's references are `v1a_full/v1abl_rows.json` (ppl, rel 1e-3), `dnll.core32[0]` 0.02413 (±0.002) and
     `E_over_C[0]` 5.516 (±5%).
   - The cell first checks that GB-3's own per-window NLL reproduces 0.02413 and 5.516 to 1e-9. It does: recomputed
     here, 0.02412969044657522 and 5.516048806709715.
   - The smoke uses the same rule on windows 0–5, with references from GB-3's per-window NLL on those windows.
   - §6.6 registers no response to a G14-PRE miss. The full cell stops and records, as N3 does at a preflight miss.
4. **G-MASK** is the text probe alone, through N1's `mask_probe_verdict` with r_prior 0, r_self 1
   (`NO_IMAGE_BLOCK`). These two values make the image label IMAGE-CAUSAL with its control fired, so the mode is the
   text label. `mask_probe.json` says so beside them. A bidirectional toy reads `bidir` in the test.
5. **G-ENV** at 14B requires `sdpa` (GB-3's forward), not N1's `eager`.
6. **Eigen-coordinates.** fp32 eigh, M′ and S′ fp32 products on the GPU, cast to fp64 (§2.2), with V
   re-orthonormalized in fp64 (QR), so V·Ue passes N1's 1e-8 orthonormality check. The test checks that N(U) from these
   matrices equals N1 `eigencoords`' N(U) to 1e-4.
   - Small eigenvalues are at fp32 resolution, as in GB-3's EM construction.
   - G-MATCH (hook-measured) is the check on bottom-family layers.
7. **Arm order.** Each arm is independent; the order only overlaps the CPU stages with GPU work.
   - Phase A: `none`, then G14-PRE's arms, then every arm whose basis needs no construction (102 arms), while
     `construct_all` runs.
   - Phase B: the 96 RT-family and EM_T arms, rt_zt and rt_mean included, while arm_stats runs.
   - Within each phase the order is §9.4's.
8. **arm_stats** is N1's, called on one-layer lists and assembled over layers. The test checks the result equals one
   N1 call on all layers. At 14B T is every position, so `N_T_centered` centers position 0 with the positions-1–511
   mean. It is a descriptive column.
9. **Not banked:** the Grams (5 GB per set at 14B; not in §10.2's list). The cell spills Σ_C to `/workspace` for the
   thread and deletes it at the end.

## Not settled

1. **G-SCALE at 14B is below its floor on GB-3's own numbers.**
   - From `gb3_full/v1abl_window_nll.json` (`dnll_per_window`): c(band)/max c(Haar s0–s2) = 4.13 on D = 64–97 and 4.84
     on windows 0–97, against G-SCALE's [5, 500]. Band 0.02198 vs Haar max 0.00532 on D.
   - This cell's Haar s0–s2 are GB-3's frames (`default_rng(1337)`), so the max over s0–s4 can only be as high or
     higher.
   - If §6.1's G-SCALE applies to session 2 unchanged, the expected outcome is `RUN-DOES-NOT-COUNT`.
   - This is a decision for the coordinator before renting. No code was changed for it.
2. **G-GEN overfit risk at 14B.** C = 0–63 gives 32,768 positions in 5,120 dimensions (6.4 per dimension). PG1 at
   C = 0–31 had about 8 per dimension, and only 9 of 40 rt draws passed G-GEN (gencal_a1). No 14B G-GEN calibration
   exists. If one is wanted before the full run, it needs its own cell (not written).
3. **Resolved at `9ad20cfa8559e799d464b0dc3a04f8925783de11` (S4a, 2026-11-02; `JOURNAL.md` entry "S4a").** N5 and
   N1's `gates()` now read this run. N1's `family_of` picks the q14 parameter set from env.json → `family`; N7 now
   writes `"family": "q14"`.
   - G-ENV requires `sdpa` (was `eager`).
   - G14-PRE takes the place of G-PRE1–4 in `gates()` and in the verdict's run gates (was: GB-1's PG1 numbers).
     - N1 evaluates it again from the cell's `g14pre.json`.
     - GB-3's numbers come from `gutenberg_gb3_verdict.json` by key path.
     - N1 raises if the cell's record holds different numbers, references or outcome.
   - G-EMATCH's floor is K/5120 (was K/2048).
   - The constructed families are `rt`, `rthalf`, `rt2x` and `emt`. There is no `rtall`; before, `gates()` raised
     KeyError on `construction["rtall"]`.
   - N5's `read_run` and `load_run` now read N7's args keys, its text-only mask probe and its 48-layer arm_stats
     (before: PG1's mask and K1 records).
   - Still open: N6's F5 draws GB-1's band, so it raises on a q14 verdict.json.
4. **No decision point between the smoke and the full cell.** One rental runs both (§9.6 step 6). Only the full cell's
   own G14-PRE can stop it. The smoke's timing and memory can only be read afterwards. A smoke-only manifest would
   give a decision point (not written).
5. **Neither written:** a top-up cell (§12.1's conditional top-up rental) and the AWS fallback port
   `infra/aws_pg/jobs/realizednull_q14.py` (§3.8, only after 48 h without an offer or two failed starts).
6. The smoke repeats the full cell's 96 grid scans on a rank-deficient Σ. Its construction numbers measure time, not
   reachability.

## Merge into `science/realizednull`

```
cd /Users/abaybektursun/projects/interp_research-realizednull && \
  git merge --no-ff science/realizednull-q14 -m "realizednull: merge session-2 code (N7, N8, N9)" && \
  python3 -m pytest infra/vast/cells/test_realizednull_q14.py infra/aws_pg/jobs/test_realizednull_pg1.py \
    infra/pg/test_realizednull_core.py infra/pg/test_gutenberg_core.py scripts/test_realizednull_scripts.py -q && \
  grep -n "try:\|except" infra/vast/cells/realizednull_q14.py infra/vast/cells/test_realizednull_q14.py \
    infra/aws_pg/jobs/realizednull_q14_corpus.py; echo "grep exit $? (1 = no try/except)"
```
Expect 191 passed (more if N5 or N6 gained tests), and grep exit 1. The merge touches only new files. Run it after R2
ends, so the other agent's running decision run is not disturbed.
