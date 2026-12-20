# Visual Representations of Lumbar Radiographs and Mortality in NHANES II

[Español](README.md) · English

## Background and Objective

This project began as an attempt to quantify abdominal aortic calcification on lateral lumbar spine radiographs from NHANES II and evaluate its prognostic value. An initial exploratory stage using general-purpose self-supervised visual representations (**DINOv3**) was discontinued and left unpublished because downstream performance was mediocre. Replacing that encoder with a frozen biomedical representation model (**EmbeddingGemma Biomed**) yielded substantially stronger signal for apparent aging and longitudinal mortality, even without calcification annotations.

Following that observation, the study addressed two questions under strictly nested validation grouped by primary sampling units (PSUs):

1. What prognostic and disease-burden information is carried by frozen **EmbeddingGemma Biomed** representations without any aortic calcification annotations, evaluated across both the full radiograph and anatomical views rectified using a ResNet-18 vertebral localizer.
2. Whether adding weak single-reader calcification supervision (Kauppila 0–24 scores or spatial marks along the anterior prevertebral band) improves discrimination, fixed-budget screening yield, or vascular specificity compared with frozen embeddings alone.

The results show that frozen representations capture health and mortality risk information that is not fully absorbed by recorded demographic and clinical covariates, but they do not demonstrate consistent operational superiority for 10% fixed-budget screening over a full clinical profile, nor specificity restricted to the aortic wall. Furthermore, adding single-reader annotations (Kauppila scores or spatial marks) produces no statistically demonstrable gain in C-index, AUC, or 10% case capture over frozen embeddings alone. The conclusion is limited to that finding: frozen biomedical representations contain additional clinical information that warrants further study and validation in contemporary cohorts.

## Cohort and Data

Lateral lumbar spine radiographs from **NHANES II (1976–1980)** were linked to the NCHS mortality follow-up through December 31, 1992 ([cohort_summary.csv](results/prognosis/cohort_summary.csv)).

- **Prognostic cohort (`all_adults`, `n = 5,814`, 64 PSUs across 32 strata):** 1,567 all-cause deaths (1,006 within 10 years), 744 circulatory deaths (ICD-9 390–459), and 546 vascular composite deaths (ICD-9 410–414, 430–438, and 440–448).
- **Complete-case clinical cohort (`clinical_all`, `n = 4,900`, 62 active PSUs):** participants with the expanded clinical profile (age, age², sex, original survey race indicator, current and former smoking, diabetes, systolic and diastolic blood pressure, history of hypertension, total cholesterol, HDL cholesterol, prior myocardial infarction, and prior stroke); 1,275 all-cause, 607 circulatory, and 448 vascular deaths.
- **Screening subcohort aged 50–64 without prior myocardial infarction or stroke:** `age_sex_50_64` (`n = 2,269`; 10-year deaths: 267 all-cause, 94 circulatory, 71 vascular) and its complete-case clinical subset `clinical_50_64` (`n = 1,911`; 213, 78, and 58 10-year deaths).
- **Cross-sectional phenotypes (`n = 4,272`):** `clinical_all` participants with valid simultaneous readings for ischemic injury on ECG (247 positive) and presumptive emphysema on chest radiograph (318 positive).
- **Disjoint set for weak-supervision ablation (`n = 348`):** separate radiographs with single-reader annotations (Kauppila 0–24 scores and point marks of suspected calcification, 40 with manual masks), excluded entirely from the 5,814-participant prognostic cohort.

## Methods

Full mathematical details are provided in [docs/methods.en.md](docs/methods.en.md). In brief:

1. **Vertebral localization and anatomical views (`src/aac/vision/localizer.py`, `src/aac/geometry.py`).** A five-seed ensemble of ResNet-18 networks with a feature-pyramid decoder predicts the 20 vertebral corners of L1–L5. From the anterior L1–L4 border, the pipeline rectifies the prevertebral anterior band (`anterior_band`, `448 × 160`), vertebral band (`vertebral_band`, `448 × 160`), full radiograph (`full_xray`, `336 × 280`), and an aortic-occluded version with Gaussian blur (`41 × 41`, σ = 15) over the prevertebral polygon (`aorta_blurred`), plus three equal-area shifted blur controls.
2. **Annotation-free frozen representations (`src/aac/vision/extract.py`).** Each view is encoded with frozen **EmbeddingGemma Biomed** (`768` dimensions per view; `2,304` when concatenating full radiograph, anterior band, and vertebral band in `three_view`).
3. **Nested prognostic evaluation (`src/aac/prognosis/`).** Within each of five outer PSU-grouped folds, Stage 1 is refit from scratch via 15 symmetric fits (`5 + C(5,2)`), using ridge regression with exact unique-participant weighted `PRESS` to predict chronological age (age gap) and martingale residuals for all-cause and circulatory mortality. An `age_gap_only` model using only apparent age gap (no mortality labels in Stage 1) is also evaluated. Thresholded screening metrics use exact analytical tie-averaging, and paired uncertainty is estimated with 64-replicate PSU jackknife and 64-replicate Hadamard BRR refitting both stages.
4. **Annotation-free anatomical specificity (`src/aac/specificity/residual.py`).** Apparent age is estimated separately per view without mortality labels, decorrelated from age and sex (`G_full_xray`, `G_aorta_blurred`, `G_anterior_band`, `G_vertebral_band`), and used to construct the prevertebral-occlusion-sensitive apparent age residual (`R_prevertebral_occlusion`, residual of `G_full_xray` on `G_aorta_blurred`). Associations are contrasted across causes of death (`n = 4,900`) and ECG injury versus chest emphysema (`n = 4,272`).
5. **Additive weak-supervision ablation and direct multimodal fusion (`src/aac/prognosis/ablation.py`, `src/aac/prognosis/fusion.py`).** Two supervised predictors are trained on the disjoint 348-radiograph set—ridge regression over 8 aortic zones predicting `log1p(Kauppila 0–24)` and an axial-attention convolutional head on the `28 × 10` token grid—and added strictly additively (preserving all 3 projections) to `full_xray` and `three_view`. Finally, two-stage projections (`1` and `3` dimensions) are compared directly against joint `768`-dimensional `full_xray` fusion via differentiated Cox-Ridge and logistic regression.

## Primary Results (Without Calcification Annotations)

### Vertebral Localization and Chronological Age Prediction

The ResNet-18 localizer achieved `min IoU ≥ 0.5` across L1–L4 on `34/40` validation radiographs (median `0.7686`) and `33/40` test radiographs (median `0.7754`; [localizer_metrics.csv](results/vision/localizer_metrics.csv)).

In out-of-fold chronological age prediction across all 5,814 adults ([age_prediction.csv](results/prognosis/age_prediction.csv)), `three_view` reached `R² = 0.689` (`MAE = 5.23` years), `full_xray` `0.679` (`5.32` years), `aorta_blurred` `0.612` (`5.87` years), `anterior_band` `0.488` (`6.78` years), and `vertebral_band` `0.437` (`7.05` years).

### Full Follow-Up Survival (`n = 4,900`)

In the complete-case clinical cohort (`clinical_all`, out-of-fold Cox models with 64-replicate PSU jackknife CIs refitting both stages; [survival_contrasts.csv](results/prognosis/survival_contrasts.csv)):

| Model (annotation-free) | All-cause C | ΔC all-cause (95% CI) | Circulatory C | ΔC circ. (95% CI) | Vascular C | ΔC vasc. (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (clinical) | 0.7630 | — | 0.8017 | — | 0.8067 | — |
| `age_gap_only` (no mortality in Stage 1) | 0.7673 | +0.00433 (+0.00070 to +0.00796) | 0.8065 | +0.00484 (−0.00022 to +0.00990) | 0.8112 | +0.00446 (−0.00115 to +0.01007) |
| `vertebral_band` | 0.7642 | +0.00121 (−0.00186 to +0.00427) | 0.8027 | +0.00096 (−0.00457 to +0.00649) | 0.8072 | +0.00046 (−0.00601 to +0.00693) |
| `anterior_band` | 0.7665 | +0.00353 (+0.00056 to +0.00650) | 0.8054 | +0.00368 (−0.00047 to +0.00783) | 0.8089 | +0.00213 (−0.00267 to +0.00693) |
| `aorta_blurred` | 0.7687 | +0.00568 (−0.00010 to +0.01147) | 0.8074 | +0.00570 (−0.00032 to +0.01172) | 0.8110 | +0.00431 (−0.00207 to +0.01069) |
| `full_xray` | 0.7699 | +0.00693 (+0.00262 to +0.01124) | 0.8086 | +0.00696 (+0.00097 to +0.01294) | 0.8140 | +0.00730 (+0.00004 to +0.01457) |
| `three_view` | 0.7700 | +0.00703 (+0.00298 to +0.01109) | 0.8088 | +0.00712 (+0.00159 to +0.01265) | 0.8132 | +0.00650 (−0.00026 to +0.01326) |

The full radiograph (`full_xray`) and three-view concatenation (`three_view`) yield nearly identical gains (`ΔC ≈ +0.007` across all three endpoints). Even apparent age gap alone (`age_gap_only`), trained without mortality labels in Stage 1, recovers roughly two-thirds of the overall gain (`+0.00433` all-cause). In direct view contrasts, `full_xray` versus `aorta_blurred` yields small differences whose confidence intervals include zero (`+0.00125`, CI `−0.00260` to `+0.00510` all-cause; `+0.00299`, `−0.00278` to `+0.00876` vascular), indicating that a substantial share of prognostic information lies outside the prevertebral aortic polygon.

### Fixed-Budget 10% Screening (Ages 50–64)

In `age_sex_50_64` (`n = 2,269`, `227` alerts allocated across outer folds; [screening.csv](results/prognosis/screening.csv) and [brr.csv](results/prognosis/brr.csv)):

| Model (annotation-free) | All-cause deaths (of 267) | All-cause AUC | Circulatory (of 94) | Circ. AUC | Vascular composite (of 71) | Vasc. AUC |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (age & sex) | 53.08 | 0.6447 | 18.61 | 0.5845 | 17.61 | 0.5732 |
| `age_gap_only` | 58 | 0.6800 | 21 | 0.6548 | 16 | 0.6686 |
| `aorta_blurred` | 65 | 0.6923 | 23 | 0.6777 | 18 | 0.6847 |
| `full_xray` | 68 | 0.7000 | 21 | 0.6581 | 14 | 0.6727 |
| `three_view` | 69 | 0.6963 | 17 | 0.6671 | 13 | 0.6632 |

Fractional counts for `baseline` reflect exact tie-averaging at the 10% cutoff induced by discrete integer age. Although `full_xray` clearly increases AUC over age and sex (`+0.0553`, BRR CI `+0.0207` to `+0.0898` all-cause; `+0.0736`, `−0.0057` to `+0.1530` circulatory; `+0.0995`, `+0.0125` to `+0.1865` vascular), BRR confidence intervals for 10% fixed-budget case gain cross zero for all three endpoints (`+6.57`, CI `−1.05` to `+14.20` all-cause; `+1.05`, `−4.71` to `+6.82` circulatory; `−1.59`, `−8.30` to `+5.12` vascular per 1,000 radiographs). Across 30 alternative PSU splits ([stability.csv](results/prognosis/stability.csv)), mean 10% gain for `full_xray` was `+7.02` per 1,000 for all-cause (`30/30` positive), `+1.87` for circulatory (`30/30`), and `−0.12` for vascular (`14/30`).

![Difference in cases identified per 1,000 radiographs at 10% in adults aged 50–64](docs/alerts_50_64.en.svg)

In `clinical_50_64` (`n = 1,911`, `191` alerts), `full_xray` raised all-cause AUC from `0.6912` to `0.7266` (`ΔAUC +0.0354`, BRR CI `+0.0094` to `+0.0614`), whereas 10% hits moved from `57` to `61` for all-cause (`+2.09` per 1,000; CI `−4.28` to `+8.47`), from `23` to `27` for circulatory (`+2.09`; `−2.75` to `+6.94`), and from `22` to `22` for vascular (`0.00`; `−3.02` to `+3.02`). Across 30 alternative splits, mean gains were `+3.23` (`30/30`), `+1.34` (`25/30`), and `+0.99` (`24/30`) per 1,000. No view demonstrates a robust operational gain at 10% over the full clinical profile.

### Cardiovascular prevention scenario

At a 10% review budget, both strategies identified 22 of 58 vascular deaths. Only 19 appeared on both lists. Assuming 50% additional treatment uptake and a 12% relative reduction, the estimated difference was 0.000 vascular deaths prevented per 1,000 (conditional range −0.181 to +0.181). This hypothetical calculation does not establish clinical benefit.

[Offline simulator in Spanish](docs/simulador.html) · [Methods and assumptions in Spanish](analysis/README.md) · [Results](analysis/scenarios.csv)

### Anatomical Specificity Without Annotations or Mortality Labels

Clinical-adjusted associations of apparent age gaps constructed without mortality or calcification labels ([age_gap_specificity.csv](results/specificity/age_gap_specificity.csv)):

| Signal (per +1 SD) | Vascular HR (`n=4,900`) | Respiratory HR (`n=4,900`) | All-cause HR (`n=4,900`) | ECG injury OR (`n=4,272`) | Chest emphysema OR (`n=4,272`) |
|---|---:|---:|---:|---:|---:|
| `G_full_xray` | 1.279 (1.161–1.410) | 1.628 (1.308–2.027) | 1.218 (1.135–1.306) | 1.159 (0.982–1.368) | 1.250 (1.095–1.427) |
| `G_aorta_blurred` | 1.190 (1.086–1.304) | 1.347 (1.136–1.596) | 1.149 (1.077–1.225) | 1.051 (0.913–1.211) | 1.220 (1.068–1.392) |
| `G_anterior_band` | 1.229 (1.102–1.371) | 1.407 (1.155–1.714) | 1.187 (1.113–1.266) | 1.265 (1.049–1.524) | 1.248 (1.104–1.411) |
| `G_vertebral_band` | 1.230 (1.104–1.369) | 1.456 (1.178–1.798) | 1.144 (1.063–1.230) | 1.106 (0.968–1.264) | 1.464 (1.274–1.682) |
| `R_prevertebral_occlusion` (adj. for `G_aorta_blurred`) | 1.172 (1.067–1.288) | 1.435 (1.154–1.783) | 1.137 (1.068–1.211) | 1.194 (1.022–1.395) | 1.103 (0.976–1.246) |

The global age gap (`G_full_xray`) is more strongly associated with respiratory than with vascular mortality (vascular/respiratory ratio `0.786`, CI `0.634–0.974`, `p = 0.029`), and the vertebral band (`G_vertebral_band`) tracks chest-radiograph emphysema strongly (`OR 1.464`, `p = 3.6 × 10⁻⁶`) without a clear association with ECG ischemic injury (`OR 1.106`, `p = 0.13`; ratio `0.756`, `p = 0.003`). Residualizing against the prevertebral-occluded view (`R_prevertebral_occlusion`) recovers an association with ECG injury (`OR 1.194`, `p = 0.027`) and attenuates emphysema (`OR 1.103`, `p = 0.11`), while respiratory mortality remains strongly elevated (`HR 1.435`, `p = 0.0019`). The radiograph signal therefore reflects combined systemic and cardiopulmonary burden rather than purely aortic disease.

### Direct Multimodal Fusion (`0` vs `1` vs `3` vs `768` Dimensions)

To test whether compressing the `full_xray` embedding to `1` or `3` scalars discards useful prognostic information, four visual representation levels were compared on top of the same clinical covariates (`clinical_all`, `n = 4,900`, 64-replicate PSU jackknife refitting both stages; [multimodal_fusion.csv](results/prognosis/multimodal_fusion.csv)). In `direct_768d`, the 14 clinical covariates remain unpenalized while all `768` visual features are jointly L2-regularized via Cox-Ridge with inner PSU-grouped partial-likelihood CV:

| Model (`full_xray`) | Visual dims | All-cause C | ΔC all-cause vs clinical (95% CI) | Circulatory C | Vascular C | ΔC vascular vs clinical (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_0d` (clinical) | 0 | 0.7630 | — | 0.8017 | 0.8067 | — |
| `age_gap_1d` (age gap alone) | 1 | 0.7667 | +0.00372 (+0.00089 to +0.00655) | 0.8056 | 0.8103 | +0.00361 (−0.00077 to +0.00800) |
| `projected_3d` (3 projections) | 3 | 0.7699 | +0.00693 (+0.00262 to +0.01124) | 0.8086 | 0.8140 | +0.00730 (+0.00004 to +0.01456) |
| `direct_768d` (direct Cox-Ridge) | 768 | 0.7687 | +0.00574 (+0.00063 to +0.01085) | 0.8078 | 0.8119 | +0.00521 (−0.00195 to +0.01238) |

Direct `768`-dimensional fusion improves on clinical covariates for all-cause and circulatory mortality (`+0.00614`, CI `+0.00047` to `+0.01180`), but does not outperform the `3`-dimensional projection (`direct_768d` vs `projected_3d`: `−0.00119`, CI `−0.00378` to `+0.00140` all-cause; `−0.00082`, `−0.00379` to `+0.00216` circulatory; `−0.00209`, `−0.00574` to `+0.00155` vascular). In the lower-event screening subcohort (`clinical_50_64`, `n = 1,911`, 58–213 deaths; [multimodal_fusion_screening.csv](results/prognosis/multimodal_fusion_screening.csv)), direct `768`-dimensional regularization shrinks back toward the clinical baseline (`AUC` of `0.7173`, `0.7211`, and `0.7336`, vs `0.7266`, `0.7475`, and `0.7711` for `projected_3d`). At this sample size, the low-dimensional Stage-1 projection trained across the full cohort (`n = 5,814`, including dense continuous age supervision) retains more signal than direct `768`-dimensional fitting.

## Ablation: Weak Single-Reader Supervision

To test whether manual annotations add prognostic value over frozen embeddings, two predictors were trained on the disjoint 348 single-reader radiographs: (i) ridge regression over 8 aortic zones predicting **Kauppila 0–24** (`kauppila_24`; 5-fold development CV: `R² = 0.691`, `MAE = 1.33` points, `ρ = 0.809`, and correlation `ρ = 0.842` with `focal_score` across `n = 5,814`; [kauppila_dev_cv.csv](results/vision/kauppila_dev_cv.csv)); and (ii) the `28 × 10` axial-attention spatial head trained on point marks and 40 masks (`spatial_marks_28x10`; `AP280 = 0.329`, `ρ = 0.826`; [spatial_head_ablation.csv](results/vision/spatial_head_ablation.csv)).

### Additive Impact on Survival (`n = 4,900`) and 10% Screening

In full follow-up on `clinical_all` (64-replicate PSU jackknife refitting both stages, strictly preserving all 3 projections of each view; [ablation_weak_supervision.csv](results/prognosis/ablation_weak_supervision.csv)):

| Model | All-cause C | Circulatory C | Vascular C | ΔC vascular vs `baseline` (95% CI) |
|---|---:|---:|---:|---:|
| `baseline` (clinical) | 0.7630 | 0.8017 | 0.8067 | — |
| `kauppila_24` (alone) | 0.7668 | 0.8050 | 0.8109 | +0.00421 (+0.00052 to +0.00791) |
| `spatial_marks_28x10` (alone) | 0.7668 | 0.8052 | 0.8118 | +0.00508 (+0.00056 to +0.00960) |
| `full_xray` (annotation-free) | 0.7699 | 0.8086 | 0.8140 | +0.00730 (+0.00004 to +0.01456) |
| `three_view` (annotation-free) | 0.7700 | 0.8088 | 0.8132 | +0.00650 (−0.00026 to +0.01326) |
| `kauppila_plus_full_xray` (additive) | 0.7699 | 0.8082 | 0.8137 | +0.00698 (+0.00023 to +0.01372) |
| `spatial_plus_full_xray` (additive) | 0.7699 | 0.8084 | 0.8140 | +0.00722 (+0.00054 to +0.01391) |
| `kauppila_plus_three_view` (additive) | 0.7703 | 0.8087 | 0.8133 | +0.00654 (+0.00006 to +0.01302) |
| `spatial_plus_three_view` (additive) | 0.7703 | 0.8088 | 0.8136 | +0.00692 (+0.00066 to +0.01317) |

Strictly additive gains from adding annotations on top of frozen embeddings are virtually zero and all 95% confidence intervals include zero:

- On top of `full_xray`: `+Kauppila` shifts C-index by `−0.00002` (`−0.00101` to `+0.00097`) all-cause, `−0.00042` (`−0.00159` to `+0.00074`) circulatory, and `−0.00032` (`−0.00164` to `+0.00099`) vascular; `+28×10 marks` shifts it by `−0.00001`, `−0.00023`, and `−0.00008`.
- On top of `three_view`: `+Kauppila` shifts C-index by `+0.00033` (`−0.00083` to `+0.00148`) all-cause, `−0.00007` (`−0.00160` to `+0.00147`) circulatory, and `+0.00004` (`−0.00165` to `+0.00173`) vascular; `+28×10 marks` shifts it by `+0.00028`, `−0.00002`, and `+0.00042` (`−0.00212` to `+0.00297`).

The same pattern holds in 10% screening ([ablation_screening_10pct.csv](results/prognosis/ablation_screening_10pct.csv)): in `clinical_50_64`, `full_xray` achieves `AUC = 0.7266` (`61` all-cause hits) and `0.7711` (`22` vascular hits), compared with `0.7258` (`61`) and `0.7726` (`22`) for `kauppila_plus_full_xray`, or `0.7243` (`62`) and `0.7665` (`21`) for `spatial_plus_full_xray`.

### Spatial Dependence and Residual Profile Comparison

Occlusion tests confirm that the spatial head relies on the prevertebral region ([mask_recoverability.csv](results/specificity/mask_recoverability.csv)): out-of-fold `R²` for recovering `focal_score` drops from `0.676` on `full_xray` to `0.158` on `aorta_blurred`, versus `0.510` on `vertebral_shift`, `0.656` on `anterior_shift`, and `0.663` on `random_shift`. Yet when each signal is residualized against `G_aorta_blurred` and adjusted for clinical covariates ([residual_signal_comparison.csv](results/specificity/residual_signal_comparison.csv)), all three display a very similar non-specific vascular and respiratory profile:

| Residual (adj. for clinical & `G_aorta_blurred`) | Vascular HR (`n=4,900`) | Respiratory HR (`n=4,900`) | ECG injury OR (`n=4,272`) | Chest emphysema OR (`n=4,272`) |
|---|---:|---:|---:|---:|
| `R_prevertebral_occlusion` (annotation-free) | 1.172 (1.067–1.288) | 1.435 (1.154–1.783) | 1.194 (1.022–1.395) | 1.103 (0.976–1.246) |
| `R_spatial_marks` (`28 × 10` marks) | 1.145 (1.049–1.249) | 1.374 (1.160–1.628) | 1.289 (1.114–1.492) | 1.268 (1.128–1.425) |
| `R_kauppila_24` (Kauppila 0–24) | 1.162 (1.058–1.275) | 1.416 (1.169–1.714) | 1.362 (1.171–1.583) | 1.301 (1.139–1.487) |

In the full-refit jackknife evaluation of the spatial-marks residual ([alerts.csv](results/specificity/alerts.csv) and [jackknife_refit.csv](results/specificity/jackknife_refit.csv)), adding `R_spatial_marks` on top of clinical covariates and `G_aorta_blurred` yielded `ΔC = +0.00387` (`−0.00053` to `+0.00827`) and moved vascular hits within 490 global alerts from `124` to `125` (identical to clinical covariates alone).

## Limitations

1. **Historical cohort and lack of external validation:** NHANES II (1976–1980) predates modern cardiovascular prevention, excludes women younger than 50 from lumbar radiographs, and has not yet been externally validated in an independent cohort with mortality follow-up and standardized radiologic scoring (such as NHANES 2013–2014 DXA, whose images and linkages require restricted access).
2. **Scope of uncertainty estimation:** BRR and jackknife intervals refit both statistical stages while holding fixed the five outer folds, the frozen encoder, the ResNet-18 localizer, and the supervised ablation predictors; no adjustment for multiple comparisons is applied.
3. **Ablation annotations:** Both Kauppila scores and spatial marks on the 348 development radiographs come from a single reader without independent radiological adjudication.
4. **Descriptive scope:** Primary analyses describe the unweighted linked sample, and retrospective identification of deaths does not estimate the causal benefit of a preventive clinical intervention.

## Structure and Reproduction

```text
src/aac/
├── geometry.py          # Anterior and vertebral band rectification (L1-L4)
├── survey.py            # Breslow Cox, PSU variance, competing risks, and tie-aware metrics
├── vision/              # ResNet-18 localizer, view extraction, controls, and spatial head
├── prognosis/           # Nested validation (weighted PRESS), screening, BRR, survival, ablation, and 768d fusion
├── specificity/         # Per-view age gaps, prevertebral occlusion, ECG, chest X-ray, and controls
├── run.py               # End-to-end runner on private NHANES II data
└── verify.py            # Public integrity verifier for aggregate tables
```

Public verification without participant-level data (see [docs/reproduction.en.md](docs/reproduction.en.md)):

```bash
python -m pip install -e ".[dev]"
python -m aac
python -m aac.verify results
python -m unittest discover -s tests -v
```

This repository distributes only source code, documentation, and 20 aggregate tables with no individual identifiers (`results/SHA256SUMS`).

**External data and model sources:** [NHANES II](https://wwwn.cdc.gov/nchs/nhanes/nhanes2/Default.aspx) · [NCHS Lumbar Radiographs](https://wwwn.cdc.gov/Nchs/data/nhanes2/NH2_Xray.htm) · [1992 Mortality Follow-Up](https://www.cdc.gov/nchs/data/series/sr_01/sr01_038.pdf) · [EmbeddingGemma Biomed](https://huggingface.co/google/embeddinggemma-biomed).
