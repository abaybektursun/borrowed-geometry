# Personal Tadalafil Pharmacogenomics, Human Clinical Evidence, & CellGemma Domain Analysis

*Compiled 2026-12-02 (read-only local profile verification against `/Users/abaybektursun/projects/fitness/` + peer-reviewed clinical PK/RCT literature + live `google/cellgemma-e4b` Stage-0 data).*

---

## 1. Verified Personal Baseline (Labs, Vitals, & Raw 23andMe v5 Genotypes)

- **Fed Morning Baseline (`2026-07-08` / `2026-07-13 09:27`):** Total T `736.0 ng/dL`, Free T `82.0 pg/mL`, Bioavailable T `161.5 ng/dL`, SHBG `45.0 nmol/L`, Albumin `4.3–4.8 g/dL`, Leptin `0.4 ng/mL`, IGF-1 `143.0 ng/mL`, hsCRP `0.3 mg/L`, HOMA-IR `0.41`, Trig/HDL `26 / 67` (`0.39`), Hgb/Hct `15.3 / 47.4%`, Ferritin `105.0`. *(Note: the `2026-08-20 12:04` draw showing Total T `416` / Leptin `0.3` occurred ~40h into a 5-day fast at midday.)*
- **Unmeasured Baselines:** Estradiol (LC-MS/MS E2) = `0` records; resting blood pressure = `0` records.
- **Vitals & Fitness:** Whoop 2026 (`n=333`) RHR `56.8 ± 3.8 bpm`, RMSSD `68.8 ± 13.2 ms` (last 30d dip to `59.6 ms` during late-Nov URI); Apple Watch SDNN `62.7 ± 13.0 ms`; Apple Watch `VO2max` `53.61 mL/kg/min` (`2026-11-20`); 1 logged PDE5i dose (`Mirodenafil 50 mg` on `2026-07-30`, 0 logged `Tadalafil`/`Sildenafil`).
- **Verified Raw GRCh37 23andMe v5 Genotypes:**
  - `NOS3 rs2070744`: **TT** (wild-type intact eNOS promoter; `rs1799983` absent on v5 chip).
  - `CYP3A4`: **`*1/*1` Normal Metabolizer** (`rs2740574 TT`, `rs35599367 GG`, `rs2242480 CC`) -> standard population tadalafil clearance (`CL/F = 2.48 L/h`).
  - `CYP3A5`: **`*3/*3` Non-Expressor** (`rs776746 CC` raw GRCh37; **note:** local `abay.liftover_reject.vcf.gz` dropped `rs776746` due to GRCh37/38 REF flip `C->T`, causing `pharmcat` to misreport `*1/*1` — minimal impact on CYP3A4-cleared tadalafil, important for CYP3A5 substrates).
  - `CYP19A1 rs700518`: **TT** (`AA` coding, `Val80Val` — lower-estradiol / higher-T:E2 homozygote).
  - `ACE rs4343 AA` + `rs4341 CC` (`ACE I/I` proxy, endurance & favorable PDE5i hemodynamic profile); `ACTN3 rs1815739 CT` (`RX`); `PPARGC1A rs8192678 TT` (`Ser482Ser`); `GNB3 rs5443 CT` (intermediate PDE5i responder); `VEGFA rs2010963 GG`.
  - Immune axis (`immune_variants.json`): `IL6 rs1800795 GG` (high IL-6), `TNF rs1800629 AG` (TNF2 high TNF-alpha), `IL10 rs1800896/872 TT` (low IL-10 brake), `IFNL4 rs12979860 CC` (strong IFN-lambda), `IL4 rs2243250 CT`.

---

## 2. Steady-State Human PK & Mapping to CellGemma / Tahoe-100M Rungs

From Forgue et al. 2006 (*Br J Clin Pharmacol*), Wrishko et al. 2009 (*J Sex Med*), and FDA NDA 21-368 (`MW = 389.41`, `t1/2 = 17.5 h`, steady state by Day 5, `94%` albumin bound -> `fu = 0.06`, `PDE5A IC50 = 1.8 nM`, `PDE11A IC50 = 11–73 nM`, `PDE6 IC50 = 5,100 nM`):

| Regimen / Rung | Free Unbound Conc | `PDE5A` Occ (`1.8 nM`) | `PDE11A` Occ (`37 nM`) | Interpretability |
| :--- | :--- | :---: | :---: | :--- |
| **2.5 mg QD (SS)** | `6.5 nM` avg (`7.7–12.0 nM` peak) | `74–87%` | `8–37%` | Low-dose chronic human plasma |
| **5.0 mg QD (SS)** | **`12.9 nM` avg (`16.2–24.1 nM` peak)** | **`85–93%`** | `15–54%` | Standard daily human plasma |
| **Tahoe `0.05 uM`** | `50 nM` nominal (`~20–40 nM` free in 10% FBS) | `96.5%` | `57.5%` | **Only clinically anchored CellGemma rung** (`~1–3x` 5 mg QD peak) |
| **Tahoe `0.50 uM`** | `500 nM` (`21–39x` above 5 mg QD free plasma) | `99.6%` | `93.1%` | Supraphysiological (`PDE11A` saturated, incipient `PDE6`) |
| **Tahoe `5.00 uM`** | `5,000 nM` (`208–386x` above 5 mg QD free plasma) | `100%` | `99.3%` | Off-target `PDE6` (`5.1 uM`) & ABC-transporter stress |

---

## 3. Human Clinical RCT Effect Sizes vs Abay's Headroom

| Domain | Peer-Reviewed Human Evidence | Headroom Given Abay's Profile |
| :--- | :--- | :--- |
| **HRV / Autonomic Tone** | Yıldız & Kunak 2026 (*Sexual Med*, `N=82`, 5–10 mg QD): `SDNN +10.0 ms` (`+23.6%`, `p<0.01`), `HF +9.9%` (`p<0.001`), `LF/HF -16.9%`; higher baseline T and lower BMI predicted larger parasympathetic gain. | **Moderate:** matches high T (`736`) + BMI `23.8`; baseline SDNN (`62.7 ms`) & RMSSD (`68.8 ms`) already strong, recent URI dip (`59.6 ms`) gives tracking range. |
| **Estradiol & `T:E2`** | Greco et al. 2006 (*J Sex Med*, `N=20`, 12 mo): Total/Free T NS in non-MetS men; **E2 `-16.6%` (`p=0.042`)**, `T:E2 +24.0%` (`p=0.05`), concentrated in lean men. | **Key variable to measure:** `CYP19A1 rs700518 TT` + `Leptin 0.4` + missing baseline E2 -> capture sensitive LC-MS/MS E2 before any trial. |
| **Chronic `IL-6` / Endothelial** | Santi et al. 2015/2016 meta-analyses: **`IL-6 SMD -0.64`** (`p=0.002`) only at `>=12 wk`; `P-selectin SMD -0.57` (`p=0.02`); `hsCRP` & `TNF-alpha` NS. Rosano 2005 (`N=32`): FMD `+5.1%`, `ET-1 -12%`. | **Targeted to provoked spikes:** resting `hsCRP 0.3` is at floor, yet `IL6 GG` / `TNF AG` / `IL10 ATA` amplify stress-induced cytokine spikes. |
| **Lean Mass / MPS** | Aversa et al. 2017 (*Endocrine*, `N=43`, 5 mg QD vs 20 mg PRN × 2 mo): DXA abdominal lean mass increased in 5 mg QD only (`p<0.01`), reversed on washout. Sheffield-Moore 2013 (sildenafil 25 mg × 8d, `N=11`): resting FSR `+100%` (`p=0.004`). | **Exploratory:** zero controlled resistance-training hypertrophy RCTs exist in trained lifters. |
| **Normoxic `VO2max`, Leg Flow, `HOMA-IR`** | Di Luigi 2008 (`N=14`): `VO2max` & thresholds null. Nyberg 2015: leg blood flow `+0%` in young healthy men (`+6–9%` in older men). MAKROTAD 2023: clamp insulin sensitivity neutral (`HbA1c -0.23%` in T2D). Ceci 2015 (`20 mg` repeated + exhaustive exercise): resting `GSH/GSSG -36%`, `CK +75%` (untested at 2.5–5 mg). | **Near-zero headroom:** `VO2max 53.6`, `HOMA-IR 0.41`, `NOS3 TT`, `ACE I/I` sit near ceiling. |
| **Blood Pressure** | Kloner 2003 / FDA 5 mg QD: `-1 to -3 mmHg SBP`, `-1 to -2 mmHg DBP` in normotensive men, neutral resting HR. | **Unmeasured:** log baseline supine/standing BP first. |

---

## 4. Why CellGemma (`Tahoe-100M` A549) Cannot Simulate Vascular Tadalafil Physiology

- **Missing vascular machinery in A549:** `NOS3` is `<0.1–1 nTPM`, `PRKG1` (PKG-I) is near-undetectable, `STK11/LKB1` is LOF, and `KEAP1` is LOF (constitutive `NRF2`). Although A549 expresses moderate `PDE5A` (`~9.8 nTPM`) and `GUCY1A1` (`~8.5 nTPM`), it lacks the two-cell endothelial->VSMC NO-cGMP-PKG cascade, autonomic baroreflex, and skeletal-muscle `nNOSmu`/myogenesis machinery.
- **Confirmed by live Stage-0 `google/cellgemma-e4b` output (`0.5 uM`, A549):** CellGemma genuinely reads `Tadalafil`'s SMILES (`96.1%` top-50 stability on `SMILES-only`, `3.65%` Name/SMILES RelP ratio, `74.6%` PLE L1 share), yet predicts generic ribosomal/housekeeping genes (`USP3, RPS27A, FTL, NPM1, RPS6`) with zero top-5 overlap against in-domain `Sildenafil` (`GPI, TRIO, MSN, PLEC, PPP1R15A`).
- **Role in `CW1`:** `Tadalafil` vs `Sildenafil` vs `Mirodenafil` serves inside Mode B as an exact in-domain drug-class concordance and concentration-ladder (`0.05 -> 0.5 -> 5.0 uM`) test case, while personal clinical decisions rely on human PK/RCTs, local genotypes, and missing baselines (LC-MS/MS E2, resting BP).

---

## 5. Live Stage-2 Mode B and Stage-0 PDE5i Disk Audit (`Tadalafil`, `Sildenafil`, `Mirodenafil`)

All numbers below come directly from `results/cellgemma_workspace/stage12_v1/stage2/stage2_mode_b_compounds.jsonl` (Stage 2 Mode B, `n = 29` compounds, `q95 = 8.815`), `results/cellgemma_workspace/stage0_v1/stage0_shortcut_rows.jsonl` (Stage 0, `n = 16` Tahoe drugs), and `results/cellgemma_workspace/stage3_v1/stage3_summary.json` (Stage 3 swap audit).

| Compound | Group / Datasets | SMILES/Name Ratio | Jaccard (SMILES vs Both) | Conserved / Cancer Ratio (Top Pathway) | Dose Curvature (deg) | Conformal OOD Score (`p`, Abstain) | PLE L1 Share | Top-5 Up Genes (`A549`, `0.5 uM`) |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`Tadalafil`** | `in_domain_small_molecule` (`tahoe,l1000`) | `27.47` (Stage-0 val `Name/SMILES` = `0.0365`, flip `3.9%`) | `0.961` | `1.328` (`mtor_translation` `1.381`, `nfkb_inflammation` `1.340`) | `130.8` (`step_ratio = 2.026`, `norm = 0.343`) | `4.543` (`p = 0.357`, `false`) | `0.745` | `USP3, RPS27A, FTL, NPM1, RPS6` (Stage 0) |
| **`Mirodenafil`** | `zeroshot_smiles_candidate` (`none`) | `7.34` | `0.639` | `1.078` (`nrf2_antioxidant` `1.063`, `nfkb_inflammation` `0.985`) | `113.8` (`step_ratio = 1.246`, `norm = 0.230`) | `4.268` (`p = 0.429`, `false`) | `0.697` | N/A (not logged in Mode B JSONL) |
| **`Sildenafil`** | `in_domain` (`tahoe`; Stage 0 & 3 only) | `21.30` (Stage-0 inverse of val `Name/SMILES` `0.0469`; flip `11.3%` S0, `18.2%` -> `7.7%` S3) | `0.961` | N/A (not in Stage-2 Mode B 29-row panel) | N/A (not in Stage-2 Mode B panel) | N/A (not in Stage-2 Mode B panel) | `0.733` | `GPI, TRIO, MSN, PLEC, PPP1R15A` (Stage 0) |

- **SMILES Causality Confirmed Across All Three PDE5is:** `Tadalafil` (`27.47x`, `Jaccard = 0.961`), `Sildenafil` (`21.30x` inverse Stage-0 ratio, `Jaccard = 0.961`, `Name-only` Jaccard `0.000`), and zero-shot `Mirodenafil` (`7.34x`, `Jaccard = 0.639`) all route through chemical SMILES tokens inside `google/cellgemma-e4b`.
- **In-Domain vs Zero-Shot Pathway Separation:** `Tadalafil` reached a higher `conserved_to_cancer_cycle_ratio` (`1.328`, matching the `1.328` in-domain small-molecule median) and steeper dose curvature (`130.8 deg`, `step_ratio_hi_over_lo = 2.026`) than zero-shot `Mirodenafil` (`1.078`, `113.8 deg`, `step_ratio = 1.246`).
- **Zero Top-5 Gene Concordance Confirms A549 Domain Limit:** `Tadalafil` (`USP3, RPS27A, FTL, NPM1, RPS6`) and `Sildenafil` (`GPI, TRIO, MSN, PLEC, PPP1R15A`) share `0/5` top-5 upregulated genes in A549 (`0.5 uM`) despite sharing `PDE5A` as their primary human target, consistent with missing endothelial `NOS3` and `PRKG1` signaling in A549 cells.

