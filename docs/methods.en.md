# Methods

[Español](methods.md) · English

## 1. Study Origin, Cohort, and Endpoints

This study originated as an attempt to extract abdominal aortic calcification signal from lateral lumbar radiographs using general-purpose self-supervised visual representations (**DINOv3**), which were discontinued prior to publication due to mediocre downstream performance. Moving to frozen **EmbeddingGemma Biomed** representations showed that the radiograph contains informative signal for apparent aging and longitudinal mortality without requiring calcification labels. Accordingly, the primary analysis evaluates strictly annotation-free frozen representations, and single-reader annotations (Kauppila 0–24 scores and spatial marks) are evaluated separately as an explicit added-value ablation.

Lateral lumbar spine radiographs from **NHANES II (1976–1980)**—acquired in men aged 25–74 and women aged 50–74 (recorded up to age 75 after linkage)—were linked to NCHS mortality follow-up through December 31, 1992. The 348 manually annotated radiographs (used solely for the supervised ablation) were kept strictly disjoint from the 5,814 adults with known vital status in the prognostic cohort.

Analyses are structured across four subsets:

- **`all_adults` (`n = 5,814`, 64 PSUs across 32 strata):** complete prognostic cohort; demographic reference with centered age, age², and sex.
- **`clinical_all` (`n = 4,900`, 62 active PSUs across 32 strata):** complete cases with the expanded clinical profile (age, age², sex, original survey race indicator, current and former smoking, diabetes, systolic and diastolic blood pressure, history of hypertension, total cholesterol, HDL cholesterol, prior myocardial infarction, and prior stroke).
- **`age_sex_50_64` (`n = 2,269`, 64 PSUs):** adults aged 50–64 with no recorded prior myocardial infarction or stroke; demographic reference with sex, age, age², slope hinge at age 60, and sex interactions.
- **`clinical_50_64` (`n = 1,911`):** complete cases of the 50–64 subcohort with the expanded clinical profile (excluding prior infarction/stroke by eligibility).

Mortality endpoints are defined from ICD-9 underlying cause of death: all-cause (`all_cause`), circulatory (`circulatory`, 390–459), vascular composite (`vascular`, 410–414, 430–438, and 440–448; comprising ischemic heart disease, cerebrovascular disease including hemorrhagic stroke, and peripheral/aortic arterial disease), ischemic heart disease (`ihd`, 410–414), respiratory (`respiratory`, 460–519), and cancer (`cancer`, 140–239). All surviving participants exceed 10 years of follow-up (day 3,652), enabling binary 10-year endpoints (`all_cause_10y`, `circulatory_10y`, `vascular_10y`) where deaths from other causes within the horizon are treated as non-events for the specific cause.

## 2. Vertebral Localization and Anatomical Views

The 20 vertebral corners of L1–L5 are predicted using an ensemble of five ResNet-18 networks with a bilinear feature-pyramid decoder (`src/aac/vision/localizer.py`). Each radiograph is resized to $464 \times 384$ across three channels (intensity clipped at the 1st and 99.5th percentiles, plus two CLAHE normalizations with clip limits 2 and 4). The $116 \times 96$ output maps are trained against Gaussian targets with weighted binary cross-entropy ($\text{pos\_weight} = 35$), masking invisible corners. At inference, probabilities are averaged across the five seeds and each corner is decoded via the centroid within a $7 \times 7$ window around the peak.

Using the interpolated anterior border of L1–L4, with median vertebral width $w$ and median height $h$ (`src/aac/geometry.py`), two $448 \times 160$-pixel strips are rectified with vertical padding $0.25h$:

- **Anterior band (`anterior_band`):** $[-1.35w,\; +0.12w]$ relative to the anterior vertebral border.
- **Vertebral band (`vertebral_band`):** $[+0.05w,\; +1.25w]$ over the vertebral bodies.

In addition, the pipeline builds the CLAHE full radiograph resized to $336 \times 280$ (`full_xray`) and an occluded version applying Gaussian blur (`aorta_blurred`, $41 \times 41$ kernel, $\sigma = 15$) over the prevertebral polygon $[-1.45w,\; +0.05w]$. For spatial control checks, three equal-area blur perturbations shift the polygon anteriorly (`anterior_shift`), posteriorly over the vertebral bodies (`vertebral_shift`), and to the minimum-overlap position among 32 random shifts (`random_shift`).

All views are encoded with frozen **EmbeddingGemma Biomed** (revision `a25d1dc4e8aa30d1c18f0dec5562e8fdeb08ef56`), producing 768-dimensional global embeddings per view (`three_view` concatenates `full_xray`, `anterior_band`, and `vertebral_band` into 2,304 dimensions) as well as spatial activations over the anterior band.

## 3. Nested Validation and Regularization Selection

To prevent outcomes in a held-out primary sampling unit (PSU) from influencing predictors derived from image embeddings, all Stage-1 regressions are nested inside five outer PSU-grouped folds (`src/aac/prognosis/nested.py`). For each outer fold $j \in \{0,\dots,4\}$:

- Test predictions on outer fold $j$ are fit strictly on $f \neq j$.
- Training features for each inner fold $h \neq j$ are fit strictly on $(f \neq j) \land (f \neq h)$.

By symmetry of excluded fold pairs, each cohort and replicate performs $5 + \binom{5}{2} = 15$ Stage-1 fits. Each fit recomputes from scratch: (i) baseline Cox models on age, age², and sex to obtain martingale residuals for all-cause and circulatory mortality; (ii) weighted standardization of the evaluated view's embeddings; and (iii) ridge regressions for chronological age ($\lambda \in \{300, 800, 2000\} \cdot p/768$) and each martingale residual ($\lambda \in \{1500, 4000, 10000\} \cdot p/768$).

**Exact unique-participant weighted PRESS under resampling:** when BRR or jackknife assigns PSU multiplicities $w_i \in \{0, 1, 2, \dots\}$, expanding duplicated rows would contaminate standard leave-one-out selection because a duplicate twin would remain in training. `weighted_ridge_press` solves the weighted system over distinct participants with $w_i > 0$ ($N_w = \sum_i w_i$) and computes the exact residual when all copies of participant $i$ are removed simultaneously:

$$e_i^{(-i)} = \frac{r_i}{1 - h_i}, \qquad h_i = \frac{w_i}{N_w} + w_i\, a_i^\top \bigl(A^\top W A + \lambda I\bigr)^{-1} a_i,$$

minimizing $\frac{1}{N_w} \sum_i w_i \bigl(e_i^{(-i)}\bigr)^2$. This identity is verified numerically against brute-force refitting in both primal ($m \ge p$) and dual ($m < p$) form in `tests/test_press_and_nested.py`.

## 4. Primary Prognostic Evaluation (Annotation-Free)

On top of the same baseline covariates $X$ (`baseline`), frozen views without any calcification annotations are compared:

- **`age_gap_only`:** adds only the apparent age gap ($\widehat{A} - A$) predicted from `three_view`, using no mortality labels in Stage 1.
- **`vertebral_band`, `anterior_band`, `aorta_blurred`, `full_xray`, `three_view`:** add the apparent age gap and predicted all-cause and circulatory martingale residuals derived from each view's frozen embeddings.

**Survival (`src/aac/prognosis/survival.py`):** on `clinical_all` (`n = 4,900`), out-of-fold cause-specific Cox models are evaluated via Harrell's concordance awarding $0.5$ to exact ties (`c_index`). Uncertainty for contrasts against baseline and across views (`full_xray` vs `aorta_blurred`, `anterior_band` vs `vertebral_band`, `three_view` vs `age_gap_only`) is estimated with a 64-replicate paired PSU jackknife refitting both stages ($t_{0.975;\,32}$).

**Fixed-budget screening (`src/aac/prognosis/screen.py`):** on `age_sex_50_64` (`n = 2,269`) and `clinical_50_64` (`n = 1,911`), each 10-year endpoint is modeled with L2-penalized logistic regression ($\lambda = 2$, unpenalized intercept) per outer fold. Across budgets from 5% to 30% (primary: 10%), fold quotas are allocated via largest-remainder apportionment (Hamilton), and expected case capture uses exact analytical tie-averaging at the boundary (`tie_averaged_hits`). Uncertainty is estimated with 64-replicate orthogonal Hadamard BRR across the 32 strata ($t_{0.975;\,32}$) refitting both stages, and split sensitivity is assessed over 30 alternative random PSU partitions (`stability.csv`).

## 5. Annotation-Free Anatomical Specificity

To examine what each anatomical region captures without mortality or calcification labels (`src/aac/specificity/residual.py`), chronological age is estimated separately from `full_xray`, `aorta_blurred`, `anterior_band`, and `vertebral_band` via ridge regression ($\alpha = 1,200$) with 5 outer and 4 inner PSU-grouped folds. Let $g_v = (\widehat{A}_v - A)/10$ and $d = (1, a, a^2, s, as)$. Within each training fold, the apparent age gap is decorrelated from age and sex:

$$G_v = g_v - d^\top \hat{\gamma}_v.$$

With $e = (d, G_{\text{blur}}, G_{\text{blur}}^2, a\, G_{\text{blur}}, s\, G_{\text{blur}})$, the prevertebral-occlusion-sensitive apparent age residual is defined as:

$$R_{\text{prevertebral\_occlusion}} = G_{\text{full\_xray}} - e^\top \hat{\delta}.$$

This quantity measures the residual difference between the two representations without attributing it causally to the aortic wall alone. On `clinical_all` (`n = 4,900`) and on the common ECG and chest-radiograph subset (`n = 4,272`; ECG ischemic injury in `nh2ecg.dat` position 62 and presumptive emphysema in `5252.txt` position 635, codes 2 or 4 vs 9), clinical-adjusted HRs and ORs per standard deviation are computed with Taylor-linearized variance across the 32 strata (`age_gap_specificity.csv`).

## 6. Direct Multimodal Fusion (`0` vs `1` vs `3` vs `768` Dimensions)

To compare two-stage compression against direct fusion of the full `full_xray` embedding (`src/aac/prognosis/fusion.py`), differentiated Cox-Ridge models are fit on `clinical_all` (`n = 4,900`): the 14 clinical covariates receive minimal penalty ($\lambda_{\text{clin}} = 10^{-6}$) while the 768 standardized visual dimensions share an L2 penalty $\lambda \in \{300, 1{,}000, 3{,}000, 10{,}000, 30{,}000, 100{,}000\}$ chosen strictly inside each outer fold via inner PSU-grouped CV maximizing Verweij–Van Houwelingen partial log-likelihood ($\ell_{\text{tr}}(\hat{\beta}_{-k}) - \ell_{-k}(\hat{\beta}_{-k})$). Optimization uses exact $O(np)$ Breslow gradients via L-BFGS-B (verified against the Newton solver `cox_fit` in `tests/test_survey_and_ties.py`), evaluated under the same 64-PSU jackknife (`multimodal_fusion.csv`). On `clinical_50_64` (`n = 1,911`), the logistic analogue uses $\lambda_{\text{clin}} = 2$ and selects $\lambda_{\text{visual}}$ by inner PSU-grouped log-loss (`multimodal_fusion_screening.csv`).

## 7. Strictly Additive Weak Single-Reader Supervision Ablation

Two weakly supervised predictors are trained on the disjoint 348 development radiographs (`src/aac/prognosis/ablation.py`, `src/aac/vision/spatial_head.py`):

1. **Kauppila 0–24 (`kauppila_24`):** ridge regression (`RidgeCV`) on 8 aortic zones ($4 \times 2$ block averages of the $28 \times 10 \times 768$ EmbeddingGemma Biomed grid, $6,144$ features) predicting $\log(1 + \text{Kauppila})$, evaluated by 5-fold development CV (`kauppila_dev_cv.csv`) and applied to all 5,814 adults.
2. **Spatial marks (`spatial_marks_28x10`):** an axial-attention convolutional head over the $28 \times 10 \times 768$ grid trained on point marks (348 radiographs) and 40 masks ($112 \times 40$), producing `focal_score` and `extent_score`, alongside a native $84 \times 30$ resolution ablation (`spatial_head_ablation.csv`).

Both predictors are benchmarked alone and added strictly additively (preserving all 3 projections) to both `full_xray` and `three_view` in the same 64-replicate paired jackknife on `clinical_all` (`ablation_weak_supervision.csv`), in 10% screening at ages 50–64 (`ablation_screening_10pct.csv`), in occlusion recoverability (`mask_recoverability.csv`, 2,000 paired-PSU resamples), and in side-by-side residual comparison against `R_prevertebral_occlusion` (`residual_signal_comparison.csv`, `alerts.csv`, `jackknife_refit.csv`). Geometry note: training on the 348 development images preserved the original crops tied to manual annotations to avoid shifting marks, whereas inference on the 5,814-adult prognostic cohort used the five-seed ResNet-18 localizer.

## 8. Limitations

- NHANES II is a historical cohort (1976–1980) of digitized film radiographs predating contemporary cardiovascular prevention and excluding women under 50 from lumbar imaging; external validation with mortality follow-up has not yet been performed.
- BRR and jackknife intervals refit both statistical stages while keeping fixed the five outer folds, frozen EmbeddingGemma Biomed encoder, ResNet-18 localizer, and development-set ablation predictors; no multiple-testing correction is applied.
- Kauppila scores and spatial marks in the ablation come from a single reader without independent adjudication.
- Analyses describe the unweighted linked sample and do not estimate the causal effect of downstream clinical interventions.
