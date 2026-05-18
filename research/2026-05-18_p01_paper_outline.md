# Mini-paper outline — "Named Heads Transfer to Robot-Domain Inputs"

**Status**: outline draft after [R1] P0.1 success
**Target venue**: short workshop paper OR letter / extended abstract
**Length target**: 4-6 pages
**Authors**: Abay Bektursun (independent)

---

## One-sentence thesis

The paper's dual-measurement protocol identifies attention heads via English text-probing + non-language task ablation — and **these same named heads dominate copy-relevant attention on robot-domain English inputs**, demonstrating that the load-bearing language-modeling primitives are domain-stable.

---

## Why this is publishable on its own

1. **Direct extension of paper's mechanism claim** to a new input distribution
2. **L26.28 rises to rank 1** on robot text (climbed from rank 4 on general English) — surprising + clean
3. **Hypergeometric P ≈ 0.0013 holds** under domain shift — same statistical signal
4. **Independent of full VLA training** — single cheap probe makes the claim
5. **Foundations the "Frugal VLA" program** — explains why frozen substrate is justified for robotics

Distinguishes itself from the bigger Frugal VLA paper by being:
- Single-probe, single-result (clean scope)
- Mechanistic, not application
- Establishes priority on the cross-domain head-naming claim

---

## Structure (5 sections)

### 1. Introduction (~0.5 page)

- Paper showed dual-measurement names heads on general English + 4 supervised non-language tasks
- Open question: does the same head set carry copy-relevant attention on **distributionally novel English** (robot-domain text)?
- Why it matters: VLAs (vision-language-action models) increasingly built on frozen LM substrates (π0, GR00T). If language-modeling-derived heads carry primitives stable across English sub-domains, that's predictive of cross-modality robustness.
- Contribution: dual-measurement protocol extended to robot-domain English text. 4 named heads from paper retain TxtCopy top-38 ranking; L26.28 strengthens to rank 1.

### 2. Setup (~0.5 page)

- Inherit substrate (Gemma 4 31B L24-L29, 192 heads)
- Inherit protocol (TxtCopy / Induction / PrevToken from paper's text_probe_v2)
- New: 100 unique robot-domain English sentences:
  - Manipulation verbs: pick, place, grasp, lift, push, rotate, slide
  - Robot anatomy: gripper, joint, wrist, end-effector, sensor
  - Spatial/numeric: position, coordinate, angle, force, velocity
  - Same within-sentence repetition pattern as paper's English corpus (stress-tests TxtCopy)
- Comparison baseline: paper's `L24_29_v2.json` (95 English sentences)

### 3. Results (~2 pages)

**Main result (table)**: named-head rank delta

| Head | Eng rank | Robot rank | Δ |
|---|---:|---:|---:|
| **L26.28** | 4 | **1** | -3 (climbed) |
| L27.28 | 19 | 20 | +1 |
| L27.2 | 31 | 30 | -1 |
| L27.3 | 29 | 36 | +7 |

**Slice-level coincidence**: 4/4 named heads in robot top-38 (paper's pre-spec threshold) → hypergeometric P ≈ 0.0013 (identical to paper's V1 statistic).

**Top-10 robot heads** are dominated by paper's slice (8/10 in English top-13). The TxtCopy geometry is preserved across domains; specific top-1 reorders but the named set as a whole is enriched.

**Figure 1** (scatter): English TxtCopy ratio vs Robot TxtCopy ratio per head, 192 points, named heads circled. Upper-right cluster = domain-stable copying heads. L26.28 in extreme upper-right.

**Figure 2** (bar chart): per-named-head rank shift with confidence bars.

### 4. Discussion (~1 page)

**Why L26.28 strengthens**: copy primitive may be MORE pronounced when input distribution has strong within-sentence repetition (robot text has heavy structured repetition: "Pick block A then pick block B"). General English has more diverse sentence structures, diluting the copy signal.

**Why L27.x partially drops**: L27.2 (paper's AR head) + L27.3 (paper's CA R90 head) showed smaller rank shifts on robot text, consistent with paper's "L27 as task-routing layer" framing — these heads were more task-specific in the original paper, hence more sensitive to domain shift.

**Implications for VLA design**:
1. The L24-L29 substrate transfers naturally to robot-domain inputs
2. Foundation models built on frozen pretrained substrates can rely on language-modeling-derived copy primitives for vision-language-action tasks
3. Justifies the borrowed-geometry approach for robotics (frozen substrate + thin interface) without retraining

**Limitations**:
- Text-only probe (no actual vision-action signal)
- Single substrate (Gemma 4 31B) — cross-model atlas needed for generality
- Within-domain rank shift mechanism not isolated (correlation with sentence repetition structure not formally tested)

### 5. Related work + conclusion (~1 page)

- Cite: Olsson 2022 (induction heads, language-modeling mechanism)
- Cite: Wang 2022 IOI (head-level circuit characterization)
- Cite: Pi KI (production VLA on frozen substrate)
- Cite: paper itself for dual-measurement protocol

**Conclusion**: paper's named heads identified on general English remain dominant under robot-domain shift, with L26.28 specifically strengthening. Computational primitives crystallized by language pretraining are stable across English sub-domains. This is the cheapest test of substrate-transfer-to-robotics and yields the cleanest positive result yet.

---

## Figures needed

1. **Fig 1 — Scatter**: Robot TxtCopy ratio vs English TxtCopy ratio, 192 points, named heads circled.
2. **Fig 2 — Per-head rank shift bar chart**: 4 named heads, eng vs robot rank.
3. **Fig 3 — Robot-text top-10 heatmap**: visualize attention patterns of top-3 robot heads on 1-2 example sentences.

---

## Compute already spent

- $0.50 (probe)
- $0 (analysis)
- $0 (write-up)

Total marginal cost to publish: ~0 GPU + writing time.

---

## Risk of getting scooped

Low. The dual-measurement protocol is paper-specific. Anyone reproducing it would need to first replicate paper's named heads (compute-significant). Robot-text extension is incremental + obvious only AFTER paper publishes the protocol.

**Time-to-publish target**: 1-2 weeks if pushed, this could be on arxiv as a short paper.

---

## Next decision

Defer write-up until P1.1 + P-Baseline complete. If those are also positive, integrate into single paper rather than separate publication. If P-Baseline fails, write up P0.1 + P1.1 as standalone mechanistic finding.

For now: capture momentum in this outline. Revisit after foundational results in.
