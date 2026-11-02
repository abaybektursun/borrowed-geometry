# REUSE SPEC B (attention heads) and SPEC A (output side) review, 2026-11-01 (Opus executed, Fable 5.1 reviews)

Read-only on the banks. Own recount `../scripts/review/fable_heads_recount.py`, output `ab_primary/recount_fable.txt`, from `falls/*.npz`, sharing no code with `verdict_heads.py` beyond `second_review.boot`; seed 1 against the script's seed 0.

**Verdict.** SPEC B's room gate fails: the median head ceiling at the birth checkpoints is 0.872 and the two-neuron null's weighted 95th percentile at those checkpoints is 1.175, room −0.302 against the 0.200 line (failing input, labels shuffled, −0.736). Under SPEC B §2 ("instrument artifact: any gate of §5 fails") R1h, R2h and R5h are not read; the script prints them anyway (F4), and they are carried here as reported numbers only. SPEC A stopped at the sniper: its positive control failed at every r (the own readers' share of the total downstream change 0.002 to 0.010 against a 0.25 floor), so no primary forward was spent on it. Every other gate of both instruments passed on the real model, and the recount agrees with the verdict to 1e-4 on every number.

## 1. Snapshot

Freeze `dfc9a22e` (tags `reuse-heads-freeze-1`, `reuse-output-freeze-1`, 21:19 CST) → sniper `i-0a7f1e6100a22d960`, 03:18:43Z to 03:28:23Z, 0.161 GPU-h, h frozen at 10, SPEC A stopped → primary (heads only) `i-097a247b244d8944b`, 03:31:06Z to 04:18:19Z, 0.787 GPU-h, nine loads → executor's samples entry, `verdict_heads.py` once (exit 1, room), four failing inputs (exit 1 each, targets failing) → this review. Program GPU 2.681 of 5.0; API $0 for both specs. Operations: `infra/aws_pg/operations/2026-11-01_reuse_specs_ab_runs.md`.

## 2. Verified, recount against `ab_primary/verdict_heads.json`

| quantity | verdict | recount |
|---|---|---|
| jobs read; live at birth; cancelled; live at T_15; live under both instruments | 150; 139; 11; 148; 138 | same |
| ceiling reads at birth; median I_ceil | 138; 0.872 | 138; 0.8722 |
| head null at birth (B1 weights); 95th percentile | 0.273 [0.177, 0.362]; 1.175 | 0.2732 [0.178, 0.359]; 1.1746 |
| room; shuffled | −0.302; −0.736 | −0.3024; −0.7358 |
| positive control: own fall; random | 0.411; 0.013 | 0.4113; 0.0133 |
| R1h median I_head at birth | 0.693 [0.605, 0.764], 139 jobs, 95 neurons | 0.6926 [0.603, 0.769] |
| R2h cross − foreign; cross − activity-matched | 0.139 [0.090, 0.172]; 0.228 [0.189, 0.252] | 0.1392 [0.094, 0.181]; 0.2279 [0.189, 0.252] |
| R5h paired I_head − I_MLP | 0.396 [0.328, 0.446], 138 | 0.3961 [0.332, 0.446] |
| I_head at T_15; s_head | 0.779; 0.50 | 0.7787; 0.50 |

Per-load gates (`verdict_heads.json → gates`): known number ≤ 1.3e-3, completeness ≤ 1.3e-3, head check 2.9e-4 to 1.9e-3 against wrong-layer inputs 0.093 to 0.238, identity exactly 0 on 1,379 to 2,353 contexts per load; cancel share 11 of 150.

## 3. Findings

**F1. The two-neuron null has no room at the head level, and the reason is its upper tail, not its median.** Pooled over the 448 (pair, load) reads, the planted head I has median 0.225, upper quartile 0.558 and 95th percentile 1.65; 14% of reads exceed 0.8. Yet the two sides' top-10 head sets overlap by only 0.10 (3% of reads at 0.5 or more), so the tail is not two neurons sharing heads. In a planted sum `a_A + λ a_B`, side J's contexts are those where A's term dominates, and the cross arm ablates B's heads there; a head ablation that removes B's own term moves the sum by λ a_B, which on J's contexts is small for MLP drivers (null 0.031) but not for heads, whose mean replacement is a larger and broader perturbation. So the construction that served as the null for MLP drivers does not transfer to heads as frozen; the frozen rule stops, and R1h is not read.

**F2. What the readable controls say, reported and not ruled.** Positive control: the job's own 10 heads cut its activation by 0.411 at birth (random-matched heads 0.013), so the instrument has a positive control. Cross − foreign 0.139 [0.090, 0.172] and cross − activity-matched 0.228 [0.189, 0.252], both intervals above 0, against absolute birth falls own 0.420, cross 0.256, foreign 0.100, activity-matched 0.030, random 0.013 over live jobs. I_head at birth 0.693 against I_MLP 0.226 on the same jobs (paired difference 0.396 [0.328, 0.446]); s_head(J, O*) 0.50 against the MLP drivers' 0.14; 443 distinct heads appear in the 150 own sets and the most used head in 27 of them. Read together with F1, the one sentence that survives is descriptive: at h 10 the two jobs of a neuron share half their top heads and the new job's activation depends on the old job's heads far more than on another neuron's or on activity-matched heads, but whether that exceeds what two unrelated neurons would show cannot be decided with this null.

**F3. SPEC A stopped at its own gate (sniper, 2026-11-01 21:40 CST).** Own readers' share of the total downstream change 0.002, 0.005, 0.010 at r 10, 20, 50 (floor 0.25); set-normalised effects at r 10 own 0.096, cross 0.126, random 0.078, foreign 0.078; room 0.089, −0.096, 0.187. Holding P moves its first-order readers by a tenth of their activation and random downstream neurons by an eighth less: the pole's held-out effect is diffuse across the 341,000 downstream neurons, and the share-of-total floor was mis-scaled for a sum over that many. No primary forward was spent.

**F4. Script defect, recorded, not patched.** `verdict_heads.py` prints R1h, R2h, R5h and the §1 outcome row without reading the room gate, and exits 1 only for the gate. SPEC B §2's last row makes the rules not read when any §5 gate fails; the script should stamp them. The executor's journal entry records the printed values; this review carries them under F2 as reported items. A fix is a next-spec item (the same holds for `verdict_output.py`).

**F5. Predictions (SPEC B §6).** Own head fall 0.35 → 0.411. Head null at birth 0.05 → 0.273 (p95 1.175): the largest miss, and the one that decided the study. Head ceiling 0.55 → 0.872. Median I_head 0.15 [0.08, 0.22] → 0.693, refuted. R1h not refuted → not read (room). R2h specific against foreign and not against the activity-matched control → both contrasts above 0, refuted. R5h heads below MLP by 0.08 → 0.396 above, refuted. H(J) in the four layers below L for over half the jobs → 81 of 139, landed. The coordinator expected heads to behave like MLP neurons as inputs; at h 10 they are shared across a neuron's jobs and the two-neuron null is not usable.

**F6. Timing of the SPEC A predictions.** Its §6 was written before any data; none of its rows was reached. Recorded as not reached, not as refuted.

## 4. Disposition and next

SPEC B: cannot separate at h 10 with the two-neuron null; the frozen rules are not read. SPEC A: stopped at the positive control. Next, if the program continues on the input side at the head level: a null built from a real pole of a different neuron read on J's contexts (the foreign control, which had room: fall 0.100 against cross 0.256), registered as the null rather than as a control, and a head ablation that removes a head's output only at the positions that reach the marked token; on the output side, readers defined by realised effect on a held-out half of the contexts and gated on own against random E. Both are new instruments and new pre-registrations. The REUSE result on MLP drivers stands as closed; these two studies add that its input-side reuse is an MLP-driver fact that the attention-head channel, as measured here, cannot confirm or deny, and that the pole's output-side effect is not concentrated on its first-order readers.
