# Classification Experiment Log (K-01)

Metric: ROC AUC on out-of-fold probabilities. Validation: repeated stratified 5-fold, 3 repeats, seeds 0, 1, 2 (15 folds). Every preprocessing statistic is fitted on the training fold only. Raw fold scores for every run are in `classification_results.jsonl`, and `python -m src.kaggle.summary cls <ref>` prints paired fold differences.

**Noise rule.** Fold std is about 0.0013. Two runs share the same 15 splits, so a change counts as real only when the paired mean difference exceeds 2 standard errors of the paired differences (`*` in the summary). Typical 2 SE is 0.0002 to 0.0005.

## Cycle 0: EDA (`output/eda/`)

- Classes are balanced (50.2% phishing). Imbalance handling is not needed.
- `indeks_google` alone gives AUC 0.856. The next best are `jumlah_hyperlink` (0.82 inverted), `peringkat_halaman`, and `rasio_digit_url`.
- NaN rates are equal across classes (for example `jumlah_hyperlink` 2.7% vs 3.1%), so missingness carries little signal.
- `usia_domain = -1` (1,211 rows) has a phishing rate of 0.546 against 0.494 elsewhere, a weak signal. `durasi_registrasi_domain = -1` covers 31 rows.
- No exact duplicates, no label conflicts on the full feature vector, and no test row equal to a train row. The URL block alone has 28 near-duplicate rows, 10 of them with conflicting labels. That is too few to matter.
- Train/test shift is tiny: max KS 0.026 (`kata_terpanjang_mentah`), and test means are slightly higher on page-content columns.
- Neither the `id` (as a hex integer) nor the row order carries signal (AUC 0.500 and 0.513).
- Many count columns have skew above 5, which motivates log1p for the linear models.

## Cycle 1: baselines

| Run | CV AUC | std | gap | Decision |
| --- | --- | --- | --- | --- |
| LR, scaled raw | 0.97939 | 0.0011 | +0.0037 | reference |
| LR, log1p skewed + scale + NaN indicators + median | 0.98199 | 0.0014 | +0.0030 | keep log1p (+0.0026) |
| Gaussian NB raw | 0.81390 | 0.0110 | +0.0002 | heavy tails break the Gaussian assumption |
| Gaussian NB log1p | 0.90535 | 0.0082 | +0.0049 | better, but still weak |
| Categorical NB on 10 quantile bins | 0.94760 | 0.0057 | +0.0017 | best NB, since bins remove the distribution assumption |
| C4.5 pruned (cf 0.25, Laplace leaves) | 0.96736 | 0.0049 | +0.0249 | large gap, one tree is high variance |
| C4.4 (unpruned + Laplace) | 0.96709 | 0.0038 | +0.0324 | no gain over pruning |

LR is clearly ahead, so later cycles focus on it. C4.5 and NB are tuned briefly at the end for the notebook comparison.

## Cycle 2: LR cleaning and penalty

Hypotheses: NaN indicators, the sentinel, clipping, the log threshold, and alpha matter for LR.

| Run | CV | paired vs `lr_log` | Decision |
| --- | --- | --- | --- |
| alpha 1e-3 / 1e-5 / no penalty | 0.98218 / 0.98195 / 0.98194 | within noise | alpha barely matters without extra features |
| no NaN indicators | 0.98219 | within noise | consistent with the EDA. Kept anyway because it is harmless |
| sentinel -1 kept as a value | 0.98130 | -0.0007, significant | map -1 to NaN + indicator |
| winsorize 0.1% | 0.98203 | noise | not used |
| log threshold skew > 0.5 | 0.98193 | noise | keep 1.0 |

## Cycle 3: nonlinearity for LR (GAM-style features)

Hypothesis: the gap between LR (0.982) and what the features allow is caused by nonmonotone per-feature effects, so per-feature basis expansions should help.

| Run | CV | gap | Decision |
| --- | --- | --- | --- |
| raw + 5 quantile-bin one-hots | 0.98527 | +0.0053 | strong gain |
| raw + 10 bins, alpha 1e-4 | 0.98605 | +0.0072 | more bins overfit at low alpha |
| raw + 10 bins, alpha 1e-3 | **0.98701** | +0.0053 | new reference |
| 10 bins, alpha 3e-3 / 1e-2 | 0.98711 / 0.98644 | | optimum near 1e-3 to 3e-3 |
| 7 / 15 / 20 bins | 0.98697 / 0.98666 / 0.98611 | | 10 is enough |
| bins only (no raw) | 0.97452 | | artifact: binary columns have no bins and were dropped. Not a real negative |
| elastic net / L1 on bins10 | 0.98712 / 0.98701 | | sparsity does not help |
| cubic splines, 5 / 8 knots | 0.98676 / 0.98720 | | same level as bins |

GD convergence was checked: the FISTA objective matches the scikit-learn lbfgs optimum to 7 digits (0.1452963 vs 0.1452963), so differences come from features, not the optimizer.

## Cycle 4: reference repos, thermometer coding, interactions, PCA

The user supplied five Lab AI Task 2 repos (different competition: loan approval, macro F1). Their top scores came from external data, ID-order leakage, and pseudo-labels, all forbidden here. The transferable idea is the thermometer code `x > q_i` (Kurt-Mikhael/Task2_AI_13524065). With L2 it penalizes jumps between adjacent bins, which acts as a smoothness prior instead of one free weight per bin. The `id` was checked for leakage (none).

| Run | CV | paired vs bins10 a1e-3 | Decision |
| --- | --- | --- | --- |
| thermo 10 bins, a1e-3 | 0.98735 | +0.00034 * | smoothness prior helps |
| thermo 32 bins, a3e-3 | 0.98753 | +0.00053 * | finer bins + L2 smoothing |
| thermo 24 / 32 / 48, a2e-3 | 0.98728 / 0.98754 / 0.98745 | | flat beyond 32 |
| bins10 + pairwise products of top-8 / 15 / 25 univariate features | 0.98723 / 0.98700 / 0.98750 | not significant | interactions alone are noisy |
| raw + pairs top-15 (no bins) | 0.98400 | -0.0030 | interactions do not replace marginal shapes |
| PCA 20 / 99% variance on raw, PCA 50 on GAM matrix | 0.97309 / 0.98185 / 0.98026 | all significantly worse | PCA rejected: AUC depends on a few directions that PCA mixes away |
| thermo32 + pairs top-15, a3e-3 | **0.98806** | +0.0011 | interactions help once marginal shapes are smooth |
| thermo32 + pairs top-25, a5e-3 | 0.98800 | | |

## Cycle 5: interaction grid on thermometer features

Base: thermometer 32 bins + pairwise products of the top-k univariate features (top-k picked inside each training fold).

| k \ alpha | 2e-3 | 3e-3 | 5e-3 |
| --- | --- | --- | --- |
| 10 | 0.98789 | | 0.98783 (gap 0.0047) |
| 15 | 0.98801 | **0.98806** | 0.98805 |
| 20 | 0.98750 | | 0.98786 |
| 25 | | | 0.98800 |

Flat in both directions. k = 15 with alpha 3e-3 to 5e-3 is the top. Larger k raises the train-val gap without lifting CV.

## Cycle 6: last LR ideas on the best setting (thermo32 + pairs15, alpha 3e-3)

| Run | CV | Decision |
| --- | --- | --- |
| `indeks_google` x every raw column (separate slopes for indexed sites) | 0.98802 | noise, rejected |
| keep top-60 features (fold-internal univariate AUC) | 0.98804 | noise. Selection is unnecessary because L2 handles weak features |
| keep top-40 features | 0.98625 | significantly worse, rejected |
| drop conflicting near-duplicate rows from training folds | 0.98803 | noise (10 rows). Not used |
| no NaN indicators | 0.98809 | noise. Kept, since the indicators cost nothing and protect against a test-time NaN shift |
| no log1p on the raw part | 0.98724 | worse. Log stays |

## Cycle 7: C4.5 and Naive Bayes tuning (for the comparison, and to make sure LR is really the best family)

| Run | CV | gap |
| --- | --- | --- |
| C4.5 cf 0.5, leaf 5 | **0.96943** | +0.021 |
| C4.5 leaf 5 / 10 / 20 | 0.96752 / 0.96458 / 0.95608 | |
| C4.5 cf 0.10 / depth 8 / no MDL | 0.96691 / 0.95323 / 0.96777 | |
| C4.5 without Laplace leaves | 0.91874 | +0.076. Laplace is essential for ranking |
| NB categorical, 5 / 10 / 20 bins | 0.93677 / **0.94760** / 0.93921 | |
| NB 10 bins, Laplace alpha 5 / top-40 / top-20 features | 0.94744 / 0.94722 / 0.94454 | |
| Gaussian NB log1p, top-20 | 0.94106 | |

The best tree is 0.019 AUC below LR and the best NB is 0.040 below. A single C4.5 tree cannot represent smooth additive effects without very deep splits, and NB double-counts the many correlated URL-length features. LR with smooth per-feature shapes is the right family for this data.

## Plateau check

Best: `lr_thermo32_pairs15_a3e-3`, CV 0.98806. The 12 runs after it (cycles 5 and 6) give no paired gain above 2 SE. Every idea category in the brief has been tried: NaN handling, sentinels, log, outliers, duplicates and conflicts, feature selection, PCA, basis expansion (bins, thermometer, splines), interactions, penalties (L1, L2, elastic net, alpha), C4.5 (pruning cf, min samples, depth, MDL, Laplace), and NB (Gaussian vs discretized, bins, smoothing, selection). Classification is at its plateau.

## Final choice

Convergence check on the full training set showed that 3,000 iterations stopped slightly short of the optimum for the two finalists (objective 4e-6 above the scikit-learn lbfgs optimum, max test prediction difference 0.007). With `n_iter = 20000`, GD stops on its tolerance after 3,700 to 4,400 iterations and matches the lbfgs objective to 9 digits. Both finalists were re-run converged (`final_cls_1`, `final_cls_2`), and their CV values did not change.

| Submission | Configuration | CV AUC | std | gap | Reason |
| --- | --- | --- | --- | --- | --- |
| `classification_1.csv` | LR L2 alpha 3e-3, thermometer 32 bins + products of the top-15 features, sentinel → NaN, NaN indicators, log1p, median, z-score | **0.98806** | 0.0015 | +0.0062 | best CV |
| `classification_2.csv` | LR L2 alpha 2e-3, thermometer 32 bins, purely additive (no interactions) | 0.98754 | 0.0013 | +0.0054 | best additive model: fewer parameters, smaller gap, a hedge if test URLs combine features differently |

Paired difference (1 − 2): +0.00052, with 2 SE 0.00045.

## Round 2

Same 15 folds as round 1. A change is real only when the paired difference exceeds 2 SE. Reference at the start: `final_cls_1` (0.98806).

### R2 error analysis (OOF, seed 0, best round 1 model)

- OOF AUC 0.9883, log loss 0.136. Log loss splits almost evenly between `indeks_google = 1` (52%, within-segment AUC 0.977) and `= 0` (48%, AUC 0.963). No single NaN column or the `usia_domain` sentinel has a clearly worse loss (0.13 to 0.16).
- 19 of the 20 worst rows are confident mistakes that go against `indeks_google` (phishing rows with `indeks_google = 0`, legitimate rows with `indeks_google = 1`; the flag has a phishing rate of 0.83 when 1 and 0.12 when 0), with p below 0.02 or above 0.98. A per-feature model cannot fix these without hurting the many rows that follow the usual pattern.
- A gap in the preprocessing: thermometer bins were only built for columns with more than 32 distinct values. 24 count columns with 3 to 32 values (`peringkat_halaman`, `jumlah_titik`, `jumlah_garis_miring`, `jumlah_css_eksternal`, ...) entered the model as a single linear term. With `bins = 10` in round 1 the columns with 11 to 32 values did have bins, so moving to 32 bins silently removed their shape.

### R2 cycle 1: shapes for low-cardinality columns (`bins_min_unique`)

Hypothesis: count columns with few distinct values have nonmonotone effects. Quantile edges collapse to the distinct values, so the thermometer becomes one step per level.

| Run | CV | paired vs `final_cls_1` | gap | Decision |
| --- | --- | --- | --- | --- |
| thermo32 + pairs15, bins for columns with > 2 distinct values | 0.98861 | +0.00055 ± 0.00010 * | +0.0063 | real gain |
| same, columns with > 10 distinct values | **0.98863** | +0.00058 ± 0.00011 * | +0.0062 | new reference (`r2_thp15_mu10`) |
| additive thermo32, > 2 distinct values, alpha 2e-3 | 0.98827 | +0.00073 ± 0.00012 * vs `final_cls_2` | +0.0055 | real gain for the additive model |

Std and gap are unchanged, so the gain is not bought with variance.

### R2 cycle 2: pairs chosen by a score test (GA2M FAST)

Hypothesis: the top-15 univariate columns are not the columns that interact. Rank every one of the 3,240 pairwise products by Rao's score test on the residuals of the model without pairs (Lou et al., KDD 2013), all inside the training fold.

| Run | CV | paired vs `r2_thp15_mu10` | gap | Decision |
| --- | --- | --- | --- | --- |
| 30 score-test pairs | 0.98893 | +0.00029 ± 0.00058 | +0.0060 | not significant |
| 60 score-test pairs | 0.98901 | +0.00038 ± 0.00061 | +0.0065 | not significant |
| 105 score-test pairs | 0.98888 | +0.00025 ± 0.00072 | +0.0074 | not significant |
| 200 score-test pairs, alpha 5e-3 | 0.98835 | -0.00029 ± 0.00065 | +0.0083 | worse, larger gap |

The mean moves up, but the paired differences vary much more across folds than in cycle 1: the selected pairs change from fold to fold. Rejected under the 2 SE rule.

### R2 cycle 3: retuning on the new base

Paired against `r2_thp15_mu10` (0.98863):

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| alpha 2e-3 | 0.98854 | -0.00010 ± 0.00006 - | +0.0069 | worse |
| alpha 5e-3 | 0.98865 | +0.00001 ± 0.00008 | +0.0054 | noise |
| 24 bins | 0.98840 | -0.00024 ± 0.00012 - | +0.0060 | worse |
| 48 bins | 0.98869 | +0.00006 ± 0.00011 | +0.0066 | noise |
| top-20 pairs, alpha 4e-3 | 0.98834 | -0.00029 ± 0.00029 | +0.0069 | noise / worse |
| uniform-width edges | 0.98863 | -0.00000 ± 0.00018 | +0.0063 | noise. Quantile and uniform edges give the same fit |
| elastic net, l1_ratio 0.2 | 0.98844 | -0.00019 ± 0.00019 | +0.0047 | noise. Sparse jumps do not help |
| additive thermo, > 10 distinct values, alpha 3e-3 | 0.98830 | +0.00003 ± 0.00008 vs `r2_th_mu2` | +0.0048 | same as `r2_th_mu2` |

The optimum is flat: 32 bins, alpha 3e-3 to 5e-3, top-15 pairs.

### R2 cycle 4: near-duplicates (data check, no run)

Round 1 found 28 near-duplicate rows in the URL block. A clearly different variant is the page-content block (`jumlah_hyperlink` to `anchor_aman`) or all columns but three. Both have zero repeated rows, because the continuous columns are jittered. Nothing to exploit, so the direction is closed.

### R2 cycle 5: interactions with `indeks_google` (bin x flag, NaN x flag)

Round 1 tested flag x raw slopes (noise). The error analysis shows the worst mistakes go against the flag, so the variant here gives each thermometer column a second copy for `indeks_google = 1`, a separate shape per group.

| Run | CV | paired vs `r2_thp15_mu10` | gap | Decision |
| --- | --- | --- | --- | --- |
| flag x thermometer block, alpha 3e-3 | 0.98884 | +0.00020 ± 0.00017 * | +0.0071 | borderline, see confirmation below |
| same, alpha 1e-2 | 0.98868 | +0.00004 ± 0.00022 | +0.0050 | noise |
| flag x NaN indicators | 0.98861 | -0.00002 ± 0.00002 | +0.0062 | noise. Missingness carries no signal in either group |

Confirmation at other penalties (same 15 folds):

| Run | CV | paired vs alpha-matched base | gap |
| --- | --- | --- | --- |
| flag x thermometer + pairs15, alpha 2e-3 | 0.98865 | +0.00002 ± 0.00020 vs `r2_thp15_mu10` | +0.0080 |
| flag x thermometer + pairs15, alpha 5e-3 | **0.98890** | +0.00025 ± 0.00017 * vs `r2_thp15_mu10_a5e-3` | +0.0062 |
| flag x thermometer + pairs15, alpha 7e-3 | 0.98884 | -0.00006 ± 0.00006 vs alpha 5e-3 | +0.0056 |

With alpha 5e-3 the gain holds (2.9 SE) and the gap is the same as the base, so the separate shapes are real once they get enough smoothing. Plain flag x raw slopes (round 1) were too crude to show it.

### R2 cycle 6: additive model with index-specific shapes (no pairs)

Hypothesis: the pairs mostly stood in for the two index groups needing different shapes. Once the shapes are split by `indeks_google`, the generic pairs may be unnecessary.

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| additive + flag x thermometer, alpha 5e-3 | 0.98894 | +0.00065 ± 0.00019 * vs additive `r2_thadd_mu10`; +0.00005 ± 0.00038 vs flag x thermometer + pairs | +0.0050 | pairs are no longer needed |
| same, alpha 3e-3 | **0.98899** | +0.00005 ± 0.00009 vs alpha 5e-3 | +0.0059 | new best (`r2_split_add_a3e-3`) |
| same, alpha 1e-2 | 0.98854 | -0.00045 ± 0.00020 - | +0.0039 | too smooth |
| second flag `domain_di_judul` also split | 0.98903 | +0.00003 ± 0.00017 | +0.0060 | noise |

`r2_split_add_a3e-3` vs round 1: +0.00094 ± 0.00044 against `final_cls_1`, +0.00146 ± 0.00018 against `final_cls_2`. Std drops from 0.0015 to 0.0012.

### R2 cycle 7: plateau runs on the best base (paired vs `r2_split_add_a3e-3`)

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| + 30 score-test pairs | 0.98934 | +0.00034 ± 0.00033 (barely > 2 SE) | +0.0071 | borderline, confirm below |
| + 20 score-test pairs | 0.98920 | +0.00021 ± 0.00029 | +0.0069 | noise (6 of 15 folds worse) |
| + 45 score-test pairs, alpha 4e-3 | 0.98936 | +0.00037 ± 0.00037 (= 2 SE) | +0.0070 | not above 2 SE |
| bins for every non-binary column | 0.98894 | -0.00005 ± 0.00004 | +0.0060 | noise |
| 48 bins | 0.98910 | +0.00011 ± 0.00015 | +0.0064 | noise |
| split by `alamat_ip` instead (control) | 0.98843 | -0.00056 ± 0.00022 - | +0.0051 | worse: the gain is specific to `indeks_google` |
| elastic net l1_ratio 0.2 | 0.98868 | -0.00032 ± 0.00020 - | +0.0038 | worse |
| no log1p on the raw part | 0.98863 | -0.00036 ± 0.00014 - | +0.0062 | worse: log still matters next to the thermometer |

Score-test pairs on top of the best base move the mean up by about 0.0003 at every size, but only one of three sizes passes 2 SE, 3 to 6 folds go the other way, and the gap rises by 0.001. That is not a confirmed gain, so the pairs do not go into submission 1.

## Round 2 plateau check

After `r2_split_add_a3e-3`, 11 runs (alpha 5e-3 and 1e-2, second flag, three score-test pair sizes, mu2, 48 bins, `alamat_ip` control, elastic net, no log) give no confirmed paired gain above 2 SE. Every direction in the round 2 brief was tried: bins per feature (low-cardinality shapes, 24/32/48 bins), quantile vs uniform edges, bin x flag and NaN x flag interactions, top-k pairs + alpha and score-test pairs, elastic net on the thermometer basis, and near-duplicates (none in the content block). The error-analysis ideas (index-specific shapes, interaction ranking) were tried too. Classification is at its plateau.

## Round 2 final choice

Both models converge on the full training set (GD stops on tolerance after about 4,400 of 20,000 iterations). Shift check against test.csv: max KS over the 1,207 to 1,237 matrix columns is 0.026 / 0.034, `indeks_google` mean 0.536 (train) vs 0.524 (test), predicted mean 0.502 vs 0.491.

| Submission | Configuration | CV AUC | std | gap | Reason |
| --- | --- | --- | --- | --- | --- |
| `classification_1.csv` | LR L2 alpha 3e-3. Thermometer 32 bins for every column with more than 10 distinct values, plus a second copy of the whole thermometer block for `indeks_google = 1`. Sentinel → NaN, NaN indicators, log1p, median, z-score | **0.98899** | 0.0012 | +0.0059 | best confirmed model, additive and simple. +0.00094 ± 0.00044 over round 1 submission 1 |
| `classification_2.csv` | same + 30 pairwise products ranked by a score test inside the training data | 0.98934 | 0.0011 | +0.0071 | highest CV mean. Hedge if interactions matter on test. +0.00128 ± 0.00047 over round 1 submission 1, not a confirmed gain over the new submission 1 |

Both CSVs were uploaded by the user after the choice was made. Public leaderboard (30% of test, about 1,023 rows): submission 1 0.98569, submission 2 0.98834 (round 1: 0.98454 / 0.98474). The order matches CV. The gap between the two (0.0027) is larger than in CV (0.0004) but within the public AUC noise of about ±0.003, so it does not change the choice, and no further submission is made from it.
