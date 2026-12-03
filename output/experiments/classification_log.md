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

## Round 3

Same 15 folds as rounds 1 and 2. A change is real only when the paired difference exceeds 2 SE. References at the start: `r2_split_add_a3e-3` (0.98899, submission 1) and `r2_spa_sc30` (0.98934, submission 2).

### R3 error analysis (OOF, seed 0, round 2 submission 1)

- OOF AUC 0.9891, log loss 0.132. Log loss still splits about evenly between `indeks_google = 1` (53%, within-segment AUC 0.977) and `= 0` (47%, AUC 0.969).
- 36 of the 40 worst rows (90%) are confident predictions against `indeks_google`, with p down to 0.004 and up to 0.9994. These look like label noise or rows that no per-feature model can rank correctly.
- After the index split, the highest-loss segments are `formulir_login = 1` (557 rows, log loss 0.172, phishing rate 0.47) and `judul_kosong = 1` (1,051 rows, 0.139). Candidates for a second flag split.
- Ten columns have NaN (incl. the two sentinel columns), filled with the training median so far. Several are well predicted by the complete columns: `panjang_url` R² 0.90, `rasio_digit_url` 0.71, `jumlah_garis_miring` 0.57, `jumlah_titik` 0.48, `usia_domain` 0.45. The NaN rate is the same in both classes, so a good imputation should recover the hidden value's signal instead of a constant.
- The score-test pairs of round 2 raised the mean by about 0.0003 at every size but varied too much across folds to pass 2 SE.

### R3 cycle 1: a separate penalty per block (column scaling)

Hypothesis: one L2 strength for raw slopes, shared shapes, and index-specific shapes is a compromise. Multiplying a block by s is the same as a penalty alpha / s² on that block (`block_scale`).

| Run | CV | paired vs `r2_split_add_a3e-3` | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| index-specific copy, 2x L2 | 0.98896 | -0.00004 ± 0.00006 | 0.0013 | +0.0055 | noise |
| index-specific copy, 0.5x L2 | 0.98885 | -0.00014 ± 0.00006 - | 0.0011 | +0.0065 | worse |
| shared thermometer, 2x L2 | 0.98884 | -0.00016 ± 0.00008 - | 0.0012 | +0.0053 | worse |
| shared thermometer, 0.5x L2 | 0.98892 | -0.00008 ± 0.00009 | 0.0012 | +0.0067 | noise |
| raw slopes, 1/9 of the L2 | 0.98870 | -0.00029 ± 0.00013 - | 0.0012 | +0.0062 | worse |

The round 2 penalty is already balanced across the additive blocks.

### R3 cycle 2: stabilizing the score-test pairs

Hypothesis: the pairs are selected well but their weights are noisy, because each pair is estimated from few effective rows. Three variants: a stronger penalty on the pair block only, candidates restricted to one `indeks_google` group, and stability selection (pairs ranked by how often they reach the top 30 over 20 random halves, Meinshausen and Bühlmann 2010).

| Run | CV | paired vs `r2_spa_sc30` (round 2 sub 2) | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| 30 pairs, 4x L2 on the pairs | 0.98965 | +0.00032 ± 0.00011 * | 0.0011 | +0.0067 | real. +0.00066 ± 0.00026 vs submission 1 |
| 30 pairs per `indeks_google` group | 0.98883 | -0.00050 ± 0.00045 - | 0.0012 | +0.0076 | worse, higher gap |
| 30 pairs by stability selection | 0.98903 | -0.00031 ± 0.00029 - | 0.0012 | +0.0073 | worse |

Pair strength (paired vs the run above it):

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| 30 pairs, 8x L2 | **0.98975** | +0.00010 ± 0.00007 * vs 4x | 0.0011 | +0.0065 | new reference (`r3_sc30_ps0.35`) |
| 60 pairs, 4x L2 | 0.98956 | -0.00009 ± 0.00014 vs 30 pairs 4x | 0.0011 | +0.0072 | noise |
| 60 pairs, 8x L2 | 0.98973 | -0.00002 ± 0.00013 vs `r3_sc30_ps0.35` | 0.0011 | +0.0069 | noise |
| 100 pairs, 8x L2 | 0.98967 | -0.00008 ± 0.00021 | 0.0011 | +0.0074 | noise |

The selection was never the problem: the same 30 pairs, shrunk 8 times harder than the additive terms, give a stable gain. More pairs add nothing.

### R3 cycle 3: imputation of the NaN columns

Hypothesis from the error analysis: a regression on the complete columns recovers much of a missing value, where the median carries none. `impute='linear'` fits one least-squares model per column on the complete columns (after log); `'pattern'` fits one model per missingness pattern with every column observed in that pattern (pattern submodel, Mercaldo and Blume 2020). Imputed values are clipped to the observed training range, and the NaN indicators stay.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| additive base + linear imputation | 0.98907 | +0.00008 ± 0.00009 vs `r2_split_add_a3e-3` | 0.0012 | +0.0059 | noise |
| additive base + pattern imputation | 0.98911 | +0.00012 ± 0.00012 vs `r2_split_add_a3e-3` | 0.0012 | +0.0059 | borderline (= 2 SE) |
| `r3_sc30_ps0.35` + pattern imputation | **0.98996** | +0.00021 ± 0.00012 * vs `r3_sc30_ps0.35` | 0.0011 | +0.0064 | new best (`r3_sp3_imp`) |

The imputation matters once there are pairs: a product of a median-imputed value with another column is a fake interaction, while the imputed value keeps the product close to its real value. Against round 2: +0.00097 ± 0.00022 vs submission 1 and +0.00063 ± 0.00019 vs submission 2.

### R3 cycle 4: second flag, index-specific slopes, other tuning

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| `formulir_login` also split (additive base) | 0.98893 | -0.00006 ± 0.00008 vs `r2_split_add_a3e-3` | 0.0012 | +0.0063 | noise |
| `judul_kosong` also split (additive base) | 0.98910 | +0.00011 ± 0.00013 vs `r2_split_add_a3e-3` | 0.0011 | +0.0063 | noise |
| `r3_sc30_ps0.35` + linear slopes for the index group too | 0.98976 | +0.00001 ± 0.00016 vs `r3_sc30_ps0.35` | 0.0012 | +0.0068 | noise |
| `r3_sc30_ps0.35`, alpha 4e-3 | 0.98977 | +0.00002 ± 0.00005 vs `r3_sc30_ps0.35` | 0.0011 | +0.0059 | noise |

### R3 cycle 5: plateau runs on the best base (paired vs `r3_sp3_imp`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| score-test base model alpha 5e-3 (before imputation was added) | 0.98986 | -0.00010 ± 0.00018 | 0.0011 | +0.0063 | noise |
| 16x L2 on the pairs | 0.98992 | -0.00004 ± 0.00007 | 0.0011 | +0.0062 | noise |
| 60 pairs | 0.98985 | -0.00011 ± 0.00010 - | 0.0011 | +0.0069 | worse |
| raw part of non-binary columns as the training ECDF (rank transform) | 0.98989 | -0.00007 ± 0.00010 | 0.0010 | +0.0063 | noise. log1p is as good as a rank transform once the thermometer carries the shape |
| `judul_kosong` also split | 0.98979 | -0.00017 ± 0.00012 - | 0.0011 | +0.0069 | worse |
| 48 bins | 0.98992 | -0.00004 ± 0.00015 | 0.0011 | +0.0069 | noise |
| alpha 2e-3 | 0.98984 | -0.00012 ± 0.00007 - | 0.0010 | +0.0071 | worse |
| one regression per column instead of per pattern | 0.98992 | -0.00004 ± 0.00007 | 0.0010 | +0.0064 | noise |
| thermometer for columns with more than 5 distinct values | 0.98992 | -0.00005 ± 0.00004 - | 0.0011 | +0.0064 | worse (tiny) |
| score-test base model alpha 2e-3 | 0.98983 | -0.00014 ± 0.00010 - | 0.0010 | +0.0065 | worse |

## Round 3 plateau check

After `r3_sp3_imp`, 10 runs in a row give no paired gain above 2 SE. Every direction in the round 3 brief was tried: shapes per group for flags chosen from the data (`formulir_login`, `judul_kosong`; noise or worse), stabilizing the score-test pairs (in-fold selection was already used; a separate pair penalty works, pairs per `indeks_google` group and stability selection do not), another transform for count columns (rank transform, noise; low-cardinality thresholds 5 and 10), and the ideas from the error analysis (regression imputation of the NaN columns, which works with pairs). Classification is at its plateau.

## Round 3 final choice

Both models converge on the full training set (GD stops on tolerance after 4,351 and 4,377 of 20,000 iterations). Shift check against test.csv: max KS over the 1,237 matrix columns 0.034 (same as round 2), predicted mean 0.502 (train) vs 0.491 (test), which matches the lower `indeks_google` rate in test (0.524 vs 0.536). The 30 score-test pairs are selected inside the training data. The imputation changes the base model that ranks them, so the two submissions share most but not all pairs (25 of 30 on the notebook training split).

| Submission | Configuration | CV AUC | std | gap | vs round 2 (paired) | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `classification_1.csv` | round 2 submission 1 (thermometer 32 for columns with > 10 distinct values + `indeks_google` copy, L2 3e-3) + 30 score-test pairs with 8x L2 on the pair block + per-pattern regression imputation of the NaN columns | **0.98996** | 0.0011 | +0.0064 | +0.00097 ± 0.00022 vs sub 1, +0.00063 ± 0.00019 vs sub 2 | best confirmed model |
| `classification_2.csv` | same with median imputation | 0.98975 | 0.0011 | +0.0065 | +0.00076 ± 0.00021 vs sub 1, +0.00041 ± 0.00017 vs sub 2 | second best, confirmed better than both round 2 files. Hedge in case the imputation regressions transfer worse to test (for example a different NaN pattern) |

Both CSVs change and need to be uploaded again. Submission 1 vs submission 2: +0.00021 ± 0.00012 in paired folds.

Public leaderboard after upload (30% of test, about 1,023 rows): submission 1 0.98805, submission 2 0.98781 (round 2: 0.98569 / 0.98834). The order of the two round 3 files matches CV (0.00024 public, 0.00021 CV). Submission 1 is 0.0024 above round 2 submission 1 (CV expects +0.0010 ± 0.0005, one sd of the paired fold differences scaled to 1,023 rows). Submission 2 is 0.0005 below round 2 submission 2 (CV expects +0.0004 ± 0.0004), about 2 sd low but within the public AUC noise. Nothing in this changes the CV choice. Kaggle allows 3 final picks; by CV the third is round 2 submission 2 (0.98934), reproducible from commit `5523bec`.

## Round 4

Same 15 folds as rounds 1 to 3. A change is real only when the paired difference exceeds 2 SE. Reference: `r3_sp3_imp` (0.98996, round 3 submission 1, configuration `B3` in `exp_cls.py`). Runs are grouped as `r4_*`.

### R4 error analysis (OOF of `r3_sp3_imp`, all three seeds)

- OOF AUC per seed 0.99003 / 0.98975 / 0.98997, log loss 0.124. Calibration by decile is close (predicted 0.034 vs observed 0.027 in the fourth decile, the worst one).
- `indeks_google = 1` marks a phishing-heavy group (83.4% phishing, 11.8% when 0). The rows against that direction are legitimate sites with `indeks_google = 1` (713 rows, log loss 0.435) and phishing sites with `indeks_google = 0` (439 rows, 0.666). These 1,152 rows (14%) carry 60% of the log loss and 59% of the misordered positive-negative pairs. Within-group AUC: 0.981 (flag 1), 0.971 (flag 0).
- The loss is concentrated: the 80 worst rows hold 30% of the misordered-pair endpoints, and 70 of them (87.5%) go against the flag. 49 rows are confidently wrong (p < 0.05 for phishing, > 0.95 for legitimate) on the seed-averaged OOF; 34 are confidently wrong in all three seeds and alone hold 17% of the misordered pairs. On average these 34 rows sit closer to the other class than to their own label (mean |z| 0.17 to 0.22 against the other class, 0.27 to 0.28 against their own), which looks like label noise that no per-feature model can rank.
- Rows with a NaN or a sentinel are not worse than complete rows (AUC 0.9906 vs 0.9900). Per NaN column the log loss is 0.117 to 0.141, close to the 0.124 average.
- Four columns change the sign of their univariate effect between the two flag groups (`panjang_kata_mentah`, `kata_terpendek_path`, `kata_terpanjang_host`, `rata_kata_path`). They already have their own shape per group through the thermometer copy.
- The score-test pairs are already chosen after imputation: the base model that ranks them is fitted on the imputed matrix, and the products use the imputed values. No separate run is needed for that idea.

### R4 cycle 1: wider pair pools, a shape for imputed values, L1 on the pairs (paired vs `r3_sp3_imp`)

New options in `ClsPrep`: `pairs2_pool` / `pairs2_k` add a second pair stage scored with the same score test on the residuals of the model that already has the 30 first-stage pairs. Pool `thr` = (thermometer bit of a) x (scaled column b), so the slope of b changes above one cut of a; pool `nan` = (NaN indicator of a) x (scaled column b). `thr_imp` gives rows with an imputed value their own correction of that column's thermometer. `block_l1` (in `make_fp`) turns a share of one block's penalty into L1 through a per-column `l1_ratio` in `LogisticRegressionGD` (a scalar `l1_ratio` gives the same weights as before).

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| + 30 products (thermometer bit) x (column), pair-2 block with 8x L2 | 0.99007 | +0.00011 ± 0.00009 * | 0.0011 | +0.0065 | passes by a hair, needs confirmation |
| + 10 products (NaN indicator) x (column) | 0.98994 | -0.00003 ± 0.00002 - | 0.0011 | +0.0064 | worse: the NaN rate is the same in both classes, an imputed row needs no own slope |
| imputed rows get their own thermometer correction | 0.98991 | -0.00005 ± 0.00007 | 0.0011 | +0.0065 | noise: the imputed value already lands on the right part of the shape |
| half of the pair-block penalty as L1 | 0.98981 | -0.00015 ± 0.00014 - | 0.0011 | +0.0060 | worse: sparse pairs lose more than they save |

### R4 cycle 2: elastic net, L1 pair selection, and confirming the bit x column pool (paired vs `r3_sp3_imp`)

Pool `thr2` = (thermometer bit of a) x (thermometer bit of b), a quadrant indicator like two tree splits; only the best cut pair of each column pair is a candidate. Because a product of two bits is binary, the score statistic of every candidate comes from two matrix products (r'V and w'V, with w'V² = w'V), so the 600,000 candidates take seconds.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| elastic net on the whole model, l1_ratio 0.05 | 0.99000 | +0.00004 ± 0.00009 | 0.0011 | +0.0058 | noise, smaller gap |
| 100 score-test pairs with an L1-only pair block (L1 picks the pairs) | 0.98932 | -0.00064 ± 0.00022 - | 0.0012 | +0.0059 | worse: the score-test cut at 30 is a better selector than L1 |
| bit x column pool, 60 products | **0.99016** | +0.00019 ± 0.00014 * | 0.0011 | +0.0067 | real. +0.00009 ± 0.00009 vs 30 products |
| bit x bit pool (`thr2`), 30 quadrant products | 0.99001 | +0.00005 ± 0.00002 * | 0.0010 | +0.0064 | real but tiny; -0.00006 ± 0.00008 vs the bit x column pool |
| bit x column pool, 30 products with 16x the L2 | 0.99005 | +0.00008 ± 0.00005 * | 0.0011 | +0.0065 | real, -0.00003 ± 0.00004 vs 8x |

The bit x column products are the classification analogue of the varying-coefficient term that worked in regression: the slope of one column changes above a cut of another. More products help (30 → 60), so the pool size is pushed further in the next cycle.

### R4 cycle 3: pool size, shrinkage, diversity, and pair weights per index group (paired vs `r3_sp3_imp`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| the same 30 pairs get their own weights for `indeks_google = 1` (`split_what='thermo_pair'`, selection stays global) | 0.98996 | +0.00000 ± 0.00006 | 0.0010 | +0.0065 | noise: the pairs act the same in both index groups |
| bit x column pool, 100 products | **0.99024** | +0.00027 ± 0.00015 * | 0.0011 | +0.0068 | real. +0.00008 ± 0.00005 vs 60 products |
| bit x column pool, 60 products with 16x the L2 | 0.99012 | +0.00016 ± 0.00009 * | 0.0010 | +0.0065 | real, -0.00004 ± 0.00005 vs 8x (noise) |
| 60 products, best cut of a per column pair only (`thr_best`) | 0.99018 | +0.00022 ± 0.00007 * | 0.0010 | +0.0067 | real, +0.00002 ± 0.00009 vs plain 60 (noise): near-copies of one interaction cost nothing |

The gain keeps growing with the pool (30: +0.00011, 60: +0.00019, 100: +0.00027) while the gap rises slowly (0.0065 → 0.0068).

### R4 cycle 4: pushing the pool size (paired vs `r3_sp3_imp` and vs the previous size)

| Run | CV | paired vs `r3_sp3_imp` | paired vs previous size | std | gap | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| bit x column pool, 150 products (`P150`) | **0.99030** | +0.00034 ± 0.00015 * | +0.00007 ± 0.00005 * vs 100 | 0.0011 | +0.0069 | real. New reference `r4_p2_thr150` |
| bit x column pool, 200 products | 0.99033 | +0.00037 ± 0.00014 * | +0.00003 ± 0.00005 vs 150 | 0.0010 | +0.0071 | noise: the pool stops paying at about 150 |

### R4 cycle 5: tuning around `P150` (paired vs `r4_p2_thr150`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| elastic net l1_ratio 0.05 on the whole model | 0.99034 | +0.00004 ± 0.00009 | 0.0011 | +0.0063 | noise, the smallest gap of round 4 |
| 16x the L2 on the bit x column block | 0.99026 | -0.00004 ± 0.00005 | 0.0010 | +0.0067 | noise |
| alpha 4e-3 | 0.99031 | +0.00000 ± 0.00005 | 0.0011 | +0.0064 | noise |
| without the 30 first-stage pairs | 0.98988 | -0.00042 ± 0.00019 - | 0.0012 | +0.0066 | worse: the bit x column products do not replace the raw pairs |
| best cut of a per column pair only | 0.99035 | +0.00005 ± 0.00012 | 0.0010 | +0.0070 | noise |
| 300 products | 0.99036 | +0.00006 ± 0.00008 | 0.0010 | +0.0073 | noise, larger gap |
| 4x the L2 on the bit x column block | 0.99028 | -0.00002 ± 0.00005 | 0.0011 | +0.0072 | noise |
| alpha 2e-3 | 0.99021 | -0.00009 ± 0.00007 - | 0.0011 | +0.0076 | worse |
| score-test base models with alpha 5e-3 for both stages | **0.99046** | +0.00015 ± 0.00013 * | 0.0011 | +0.0067 | real. 11 of 15 folds better, repeat means +0.00017 / +0.00015 / +0.00013. New reference `r4_p150_pa5e-3` (`PA5`) |

The base model that ranks the candidates was fitted with the same alpha as the final model (3e-3). With 150 second-stage products, smoother residuals (alpha 5e-3) rank the candidates better; in round 3, with only the 30 first-stage pairs, the same change was noise.

### R4 cycle 6: around `PA5`, then the plateau runs on `PB`

Paired vs `r4_p150_pa5e-3` (`PA5`):

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| elastic net l1_ratio 0.05 | 0.99049 | +0.00003 ± 0.00009 | 0.0011 | +0.0061 | noise, smaller gap |
| score-test base models at alpha 1e-2 | 0.99051 | +0.00005 ± 0.00012 | 0.0011 | +0.0064 | noise |
| 200 bit x column products | **0.99053** | +0.00008 ± 0.00003 * | 0.0011 | +0.0068 | real (a small but very steady gain; on `P150` the same step was noise). New reference `r4_pa5_200` (`PB`) |
| alpha 4e-3 | 0.99044 | -0.00001 ± 0.00006 | 0.0011 | +0.0062 | noise |
| best cut of a per column pair only | 0.99045 | -0.00001 ± 0.00010 | 0.0010 | +0.0069 | noise |

Paired vs `r4_pa5_200` (`PB`):

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| `PA5`, alpha 4e-3 (finished after `PB`) | 0.99044 | -0.00009 ± 0.00008 - | 0.0011 | +0.0062 | worse |
| `PA5`, best cut per column pair (finished after `PB`) | 0.99045 | -0.00008 ± 0.00012 | 0.0010 | +0.0069 | noise |
| elastic net l1_ratio 0.05 on the whole model (`r4_pb_en`) | **0.99056** | +0.00003 ± 0.00009 | 0.0011 | +0.0062 | equal CV, gap 0.0062 instead of 0.0068, and sparser weights: preferred under the tie rule |
| 300 products | 0.99053 | +0.00000 ± 0.00007 | 0.0010 | +0.0070 | noise, larger gap |
| elastic net l1_ratio 0.1 | 0.99046 | -0.00008 ± 0.00015 | 0.0012 | +0.0057 | noise; -0.00010 ± 0.00007 vs l1_ratio 0.05 |
| elastic net l1_ratio 0.05 at alpha 4e-3 | 0.99046 | -0.00007 ± 0.00015 | 0.0012 | +0.0056 | noise |
| 45 first-stage pairs | 0.99049 | -0.00004 ± 0.00011 | 0.0011 | +0.0070 | noise |
| median imputation (`r4_pb_med`) | 0.99037 | -0.00016 ± 0.00014 - | 0.0011 | +0.0068 | worse than pattern imputation, as in round 3, but +0.00062 ± 0.00017 vs round 3 submission 2 and +0.00041 ± 0.00016 vs round 3 submission 1: the imputation hedge |
| 48 bins | 0.99045 | -0.00008 ± 0.00011 | 0.0011 | +0.0072 | noise |
| score-test base models at alpha 1e-2 | 0.99054 | +0.00001 ± 0.00014 | 0.0010 | +0.0065 | noise |

## Round 4 plateau check (classification)

After `r4_pa5_200`, 10 runs in a row give no paired gain above 2 SE (alpha 4e-3 and best cut on `PA5`, elastic net 0.05 / 0.1 / 0.05 at alpha 4e-3, 300 products, 45 first-stage pairs, median imputation, 48 bins, base-model alpha 1e-2). Every direction of the round 4 brief was tried: confident predictions against `indeks_google` (analysed: 34 consistently wrong rows look like the other class, label noise beyond a per-feature model), pairs chosen after imputation (already the case in round 3), pairs with NaN indicators (worse) and between thermometer bins (bit x bit: tiny; bit x column: the gain of the round), L1 / elastic net on the pair block (worse) and on the whole model (equal CV, smaller gap), and a separate thermometer for imputed values (noise). Ideas from the error analysis (pair weights per index group, pool size and diversity, base-model smoothing for the score test) were tried too. Classification is at its plateau.

## Round 4 final choice

Both models converge on the full training set (GD stops on tolerance after 4,139 and 4,349 of 20,000 iterations). The elastic net sets 404 of the 1,437 weights to zero. Shift check against test.csv: max KS over the 1,437 matrix columns 0.034 (same as rounds 2 and 3), predicted mean 0.502 (train) vs 0.492 (test), in line with the lower `indeks_google` rate in test (0.524 vs 0.536). The two submissions share 26 of the 30 first-stage pairs and 170 of the 200 bit x column products; the columns used most in the products are `rasio_digit_url`, `jumlah_hyperlink`, `rasio_hyperlink_eksternal`, `rasio_digit_host`, `petunjuk_phishing`, and `peringkat_halaman`.

| Submission | Configuration | CV AUC | std | gap | vs round 3 (paired) | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `classification_1.csv` | round 3 submission 1 (thermometer 32 + `indeks_google` copy, 30 score-test pairs at 8x L2, per-pattern imputation) + score-test base models at alpha 5e-3 + 200 (thermometer bit) x (column) products at 8x L2; elastic net alpha 3e-3, l1_ratio 0.05 | **0.99056** | 0.0011 | +0.0062 | +0.00059 ± 0.00017 vs sub 1, +0.00081 ± 0.00019 vs sub 2 | best CV among equals, smallest gap, sparser |
| `classification_2.csv` | same features with median imputation, L2 alpha 3e-3 | 0.99037 | 0.0011 | +0.0068 | +0.00041 ± 0.00016 vs sub 1, +0.00062 ± 0.00017 vs sub 2 | imputation and penalty hedge, confirmed better than both round 3 files |

Both CSVs change and need to be uploaded again. Submission 1 vs submission 2: +0.00019 ± 0.00015 in paired folds. By CV the third final pick is round 3 submission 1 (0.98996), already uploaded.

## Round 5 (K-04)

Same 15 folds as rounds 1 to 4 (`cv.make_splits`). A change is real only when the paired difference exceeds 2 SE. Reference: `r4_pb_en` (0.99056, round 4 submission 1). Runs are grouped as `r5_*` (15 folds, `classification_results.jsonl`) and `r5s_*` (screens on the 5 seed-0 folds, `r5_screen.jsonl`). Round 5 brings the reference algorithms of `CONSTRAINT.md` section 1 into the Kaggle search: SVM (priority), KNN, and the learned kernels.

New code (all in `src/kaggle/`, `src/models/` untouched):

- `svm.py`: soft-margin `SVC` and epsilon-`SVR` solved with SMO (Platt 1998) with the second-order working-set selection and update rules of LIBSVM (Fan, Chen, Lin, JMLR 2005); kernels linear / poly / RBF / ARD-RBF, and sums of kernel blocks on different column sets (one SVM, one combined kernel, as in MKL); Platt scaling for `predict_proba`; kernel learning by centered kernel-target alignment (Cristianini et al. 2002, Cortes et al. 2012) and by diagonal NCA (Goldberger et al. 2004). Checked against scikit-learn's `SVC` / `SVR` (LIBSVM) in `tests/test_kaggle_svm.py`.
- `knn.py`: KNN (Minkowski, uniform or distance-weighted voting, learned feature weights by NCA or |correlation|) and a CART regression tree; both give the same predictions as scikit-learn on test data.
- `foldcache.py`: the preprocessing of each of the 15 training folds is fitted once and cached (`data/cache_r5/`, git-ignored), so a kernel run takes seconds instead of the 8 minutes per fold of the round 4 feature map. A cached run and the exact pipeline give the same fold AUC (0.98613 vs 0.98613 on fold 0 of the RBF screen).
- `eda5_*.py`: the round 5 analyses below (numbers and figures in `output/eda/r5_*`).

### R5 EDA (`python -m src.kaggle.eda5_noise`, `eda5_neighbors`, `eda5_oof`, `eda5_errors`)

- **Reproduction:** `eda5_oof.py` re-runs `r4_pb_en` on the 15 folds and gets 0.99056 exactly; its out-of-fold predictions (`output/eda/oof_r4_cls.npz`) feed the error analysis.
- **Noise and sentinels** (`r5_noise.txt`): 13 of 81 columns are non-integer, all of them ratios or averages. 16 columns have test values outside the training range (for example `kata_terpanjang_mentah` 843 vs 509, `jumlah_persen` 97 vs 25); the thermometer code and the quantile-based shapes cap their effect at the last bin. `jumlah_hyperlink = 0` (1,049 rows) is 78% phishing against 46% elsewhere, already a separate thermometer step. No new sentinel.
- **Near-duplicates and shift** (`r5_neighbors.txt`, `r5_neighbors.png`): in the raw z space the nearest-neighbour distance from validation rows to their training fold (quantiles 1% / 50%: 1.875 / 4.859) matches the distance from test rows to an equally large 80% training sample (1.952 / 4.877). Test has slightly fewer very close neighbours (0.73% below the 1% validation quantile), so no near-duplicate leak inflates CV against test. Rows with a neighbour closer than 2.6 share its label in 100% of cases, falling to 82% beyond distance 6. Distance-weighted KNN on this space: AUC 0.913 (k=1), 0.969 (5), 0.976 (15), 0.974 (50).
- **Error analysis of `r4_pb_en`** (`r5_errors.txt`): rows against the `indeks_google` direction are 14% of the rows and 60% of the log loss (within-segment AUC 0.858), as in round 4. New: the OOF residual of a row correlates with the mean residual of its nearest training rows (r = 0.13 for k = 5, 0.31 in the closest quartile, 0.00 in the farthest). Rows that are close in feature space are wrong in the same direction, a local structure that a per-feature model cannot express and an RBF kernel can.

- **Pairwise interactions left** (`eda5_interactions.py`, `r5_interactions.txt`): a 4 x 4 quartile grid of every pair of raw columns explains a share of the OOF residual variance at the chance level (median 0.92x of 9/n, 99th percentile 2.55x; the strongest pair `panjang_url` x `rata_kata_path` 4.3x, about the largest of 1,225 chance draws). The score-test pairs and bit x column products already took the coarse pairwise structure; what is left is local and of higher order, which is what an RBF kernel models.

### R5 cycle 1: SVM kernels (screens on the seed-0 folds, then 15 folds)

| Run | CV | paired vs `r4_pb_en` | gap | Decision |
| --- | --- | --- | --- | --- |
| RBF SVM on the raw z space, best of gamma {0.003, 0.01, 0.03} x C {1, 3, 10} (gamma 0.003, C 10; screen) | 0.98785 | -0.00275 ± 0.00063 | +0.0069 | an isotropic RBF weighs all 91 columns alike and cannot form sharp per-feature shapes |
| linear SVM on the round 4 feature map, C 0.01 (C ≈ 1 / (n alpha); screen) | 0.99016 | -0.00044 ± 0.00060 | +0.0059 | same level as LR: hinge loss and log-loss give almost the same ranking here |
| ARD-RBF with length scales learned by kernel-target alignment (fold 0) | 0.9836 | | | worse: alignment puts the weight on `indeks_google` and a NaN indicator, the features the linear part already has |
| **one SVM, kernel K_lin(round 4 map) + 200 K_rbf(z, gamma 0.06), C 0.01** (`r5_mix_C0.01_w200_g0.06`) | **0.99166** | **+0.00110 ± 0.00027** | +0.0083 | real, 15 folds. Grid over C {0.005, 0.01, 0.02} x w {100, ..., 2000} x gamma {0.01, ..., 0.2}: optimum at gamma 0.04 to 0.06 and w 200 to 300, flat in C; a large w with a small gamma lets the RBF block replace the linear one (0.989) |

The combined kernel is the SVM form of "smooth per-feature shapes plus a local correction": the linear block reproduces the round 4 Logistic Regression features, and the RBF block with a short length scale only acts between close rows, which is where the error analysis found structure left.

Variants of the combined kernel (paired vs `r5_mix_C0.01_w200_g0.06`): RBF without the NaN indicators 0.99166 (+0.00000 ± 0.00003, kept: simpler), RBF on the median-imputed space 0.99159 (-0.00007 ± 0.00003, worse), round 3 linear map (no bit x column products) 0.99130 (-0.00035 ± 0.00015, worse), round 2 additive map 0.99108 (-0.00057 ± 0.00023, worse), gamma 0.05 / 0.08 with w 300 and w 400: noise.

### R5 cycle 2: learning the RBF metric with NCA

Diagonal NCA (Goldberger et al., NIPS 2004) learns one weight per raw column on the training rows of the fold by maximizing the leave-one-out accuracy of a soft nearest-neighbour rule. Used as is, the learned scales are too sharp (mean theta 0.28 to 0.71 against the tuned 0.06, fold 0 AUC 0.9895); used as relative weights, rescaled to mean 0.06, they help (fold 0 0.99073 → 0.99130, fold 1 0.99349 → 0.99407).

| Run | CV | paired vs `r5_mix_C0.01_w200_g0.06` | paired vs `r4_pb_en` | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| NCA weights (60 iterations, 3,000-row subsample) (`r5_nca60_g0.06_w200`) | 0.99226 | +0.00060 ± 0.00014 | +0.00170 ± 0.00028 | +0.0077 | real |
| NCA 100 / 150 iterations | 0.99224 / 0.99222 | +0.00059 / +0.00056 | | +0.0078 | same as 60 |

Paired vs `r5_nca60_g0.06_w200`: gamma 0.04 0.99231 (+0.00005 ± 0.00013), gamma 0.08 / 0.1 worse (-0.00028 / -0.00055), w 100 worse (-0.00040), w 400 0.99230 (+0.00005 ± 0.00010), C 0.005 worse (-0.00021 ± 0.00014), C 0.02 0.99224 (noise), **NCA on 5,000 rows 0.99241 (+0.00015 ± 0.00009, real)**: the metric improves with more training rows.
NCA on every training row of the fold (`r5_nca60_suball`): 0.99240, +0.00014 ± 0.00008 vs `r5_nca60_g0.06_w200`, -0.00001 ± 0.00004 vs the 5,000-row run, +0.00184 ± 0.00026 vs `r4_pb_en`, gap +0.0076. Equal to the 5,000-row run; submission 1 uses every row, so CV and the final fit learn the metric the same way (no subsample).

### R5 cycle 3: other reference classifiers (K-04)

| Run | CV | gap | Note |
| --- | --- | --- | --- |
| KNN k 15, distance-weighted, Euclidean on the raw z space | 0.97559 | +0.0244 | lecture [4], [21] |
| KNN k 30, same | 0.97453 | +0.0255 | |
| KNN k 15 with NCA feature weights (learned on the training fold) | 0.98471 | +0.0153 | learned weights [21]: +0.0091 |
| KNN k 30 with NCA feature weights | 0.98402 | +0.0160 | |

KNN with a learned metric is far better than plain KNN but stays 0.006 below Logistic Regression; its learned metric is what the SVM's RBF block reuses.

### R5 cycle 4: tuning and plateau of the NCA kernel (NCA on 5,000 rows to fit 10 workers in memory; same CV as every row)

Paired vs `r5_nca60_sub5000` (0.99241): gamma 0.04 0.99245 (+0.00004 ± 0.00012), **w 300 0.99248 (+0.00007 ± 0.00006, passes 2 SE: new best `r5_p_w300`)**.

Paired vs `r5_p_w300` (0.99248): C 0.02 0.99239 (-0.00009 ± 0.00007), NCA 100 iterations 0.99248 (-0.00000), median-imputed RBF space 0.99230 (-0.00018 ± 0.00007), NaN indicators kept in the RBF space 0.99241 (-0.00007), + degree-2 polynomial block 0.99241 (-0.00007), round 3 linear map 0.99220 (-0.00028 ± 0.00011), the four KNN runs (-0.008 to -0.018), w 400 0.99250 (+0.00001 ± 0.00005), w 500 0.99248, **gamma 0.05 0.99257 (+0.00009 ± 0.00007, passes 2 SE, 10 of 15 folds better: new best `r5_q_g0.05`)**.

Both steps are small and sit on a flat optimum; they pass the 2 SE rule and are adopted as the rule says.

Paired vs `r5_q_g0.05` (0.99257):

| Run | CV | paired |
| --- | --- | --- |
| gamma 0.04, w 400 | 0.99250 | -0.00007 ± 0.00008 |
| NCA 100 iterations (gamma 0.06, w 300) | 0.99256 | -0.00001 ± 0.00009 |
| C 0.005 | 0.99244 | -0.00013 ± 0.00010 |
| gamma 0.045 | 0.99256 | -0.00001 ± 0.00004 |
| gamma 0.055 | 0.99254 | -0.00003 ± 0.00004 |
| w 250 | 0.99255 | -0.00002 ± 0.00003 |
| w 400 | 0.99258 | +0.00001 ± 0.00004 |
| C 0.02 | 0.99257 | -0.00001 ± 0.00001 |
| C 0.007 | 0.99257 | +0.00000 ± 0.00003 |
| NCA 40 iterations | 0.99237 | -0.00020 ± 0.00006 |

## Round 5 plateau check (classification)

After `r5_q_g0.05`, 10 runs in a row give no paired gain above 2 SE (bandwidth 0.04 to 0.055, weight 250 to 400, C 0.005 to 0.02, NCA 40 / 100 iterations). Every direction of the round 5 brief was tried: deep EDA (noise, sentinels, interactions, OOF error analysis, near-duplicates, shift), SVM with SMO and linear / polynomial / RBF kernels, learned kernels (kernel-target alignment: worse; NCA feature weights: the gain of the round), one SVM with one combined kernel (MKL-style sum of a linear and an RBF block, weights chosen by CV), and KNN with learned feature weights. Not done: radius-margin / span-bound kernel learning (Chapelle et al. 2002) and SimpleMKL weight learning (Rakotomamonjy 2008); NCA was the kernel-learning criterion that worked, and the two-block weight was chosen by CV instead. Classification is at its plateau.

## Round 5 final choice (classification)

Exact submission pipeline (`python -m src.kaggle.exp5 final classification_1 classification_2`, float64 preprocessing, float32 kernel matrix). The cached runs and the exact pipeline agree: submission 2 gives the same 15 fold AUCs as its cached run `r5_mixv_raw`.

| Submission | Configuration | CV AUC | std | gap | vs round 4 (paired) | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `classification_1.csv` | one SVM (SMO, C 0.01), kernel = linear on the round 4 Logistic Regression feature map (1,437 columns) + 300 x ARD-RBF on the 81 raw columns (log1p, per-pattern imputation, z-score) with feature weights learned by diagonal NCA on every training row (60 iterations), rescaled to mean 0.05; Platt sigmoid on the training decision values | **0.99259** | 0.0011 | +0.0074 | +0.00203 ± 0.00031 vs sub 1 (15 of 15 folds), +0.00222 ± 0.00029 vs sub 2 | best CV |
| `classification_2.csv` | same SVM with an isotropic RBF block (gamma 0.06, w 200), no kernel learning | 0.99166 | 0.0011 | +0.0083 | +0.00110 ± 0.00029 vs sub 1, +0.00129 ± 0.00030 vs sub 2 | kernel-learning hedge: if the learned metric transfers worse to test, the isotropic kernel still carries the local correction |

Submission 1 vs submission 2: +0.00093 ± 0.00013 (15 of 15 folds). Train AUC is 1.0 for both: the short-range RBF block can separate every training row, so the gap is the whole training-validation difference (0.0074 and 0.0083, close to round 4's 0.0062). The shift check of round 5 (validation-to-train and test-to-train nearest-neighbour distances match) is what makes a local kernel term safe to transfer to test. Predicted mean on test 0.491 / 0.489 (train prior 0.502, `indeks_google` rate 0.524 in test vs 0.536 in train, as in rounds 2 to 4). By CV the third final pick is round 4 submission 1 (0.99056), already uploaded.

Public leaderboard after upload (30% of test, about 1,023 rows; recorded 2026-11-28): submission 1 **0.99050**, submission 2 0.98982. The order matches CV (+0.00068 public, +0.00093 CV). Submission 1 is 0.00245 above the best earlier public score (round 3 submission 1, 0.98805), against +0.0026 expected from CV (0.98996 → 0.99259), within the public AUC noise of about ±0.003. Nothing in this changes the CV-based choice; the final picks stay both round 5 files plus round 4 submission 1.

## Round 5b (after the upload, same day): further directions (paired vs `r5_q_g0.05` unless noted)

The user asked for more exploration within `CONSTRAINT.md`. Choices still come from CV only; the public score was not used.

| Run | Idea | CV | paired | Decision |
| --- | --- | --- | --- | --- |
| `r5b_enn10_0.9` / `enn10_0.8` / `enn20_0.85` | edited nearest neighbour (Wilson 1972, instance selection in [21]) in the NCA space: drop training rows whose neighbours mostly disagree | 0.99120 / 0.99044 / 0.99084 | -0.00137 / -0.00213 / -0.00173 | clearly worse: the rows that look mislabeled carry signal the local kernel uses. The label-noise hypothesis of rounds 3 and 4 is not supported |
| `r5b_ramp_s-1.0` / `-0.5` / `0.0` | ramp loss by CCCP (Collobert et al. 2006) | 0.99257 (all three) | 0.00000 | no effect: the SVM separates every training row (train AUC 1.0), so no row has a negative margin for the ramp to cap |
| `r5b_l2_C0.01` / `C0.003` | squared hinge (L2-SVM, Hsieh et al. 2008) | 0.99254 / 0.99237 | -0.00003 / -0.00020 | same or worse |
| `r5b_grp_w75` | + one NCA-RBF block per feature group (URL, text, page, external) | 0.99246 | -0.00012 ± 0.00017 | noise |
| `r5b_grp_only_w100` | group blocks instead of the full NCA block | 0.99034 | -0.00223 | worse: the useful local structure crosses feature groups |
| `r5b_full_it30` / `it80` | full NCA projection refined from the diagonal (Goldberger et al. 2004) | 0.99141 / 0.99133 | -0.00116 / -0.00124 | worse: 81 x 81 parameters overfit the 3,000-row subsample |
| `r5b_ncalog_it60_g0.05` / `it30` / `it60_g0.04` | NCA with the log-likelihood objective | 0.99260 / 0.99225 / 0.99252 | +0.00003 ± 0.00007 / worse / worse | noise |
| `r5b_ms_local` / `ms_broad` | a second NCA-RBF block at gamma 0.2 / 0.015 | 0.99251 / 0.99231 | -0.00006 / -0.00026 | noise / worse |
| **`r5b_rbf_pb`** | **+ an RBF block on the round 4 feature map itself (gamma 0.002, w 100)** | **0.99263** | **+0.00006 ± 0.00004** | **real (passes 2 SE)** |
| **`r5c_pb_g0.004_w100`** | same block with gamma 0.004 | **0.99269** | **+0.00006 ± 0.00003 vs `r5b_rbf_pb`; +0.00012 ± 0.00005 vs `r5_q_g0.05`; +0.00214 ± 0.00035 vs `r4_pb_en`** | **new best** |

Plateau check on `r5c_pb_g0.004_w100` (paired): map RBF gamma 0.002 / w 50 -0.00009, gamma 0.002 / w 200 -0.00005, gamma 0.008 / w 100 +0.00000, gamma 0.016 -0.00008, gamma 0.004 / w 200 +0.00002 (2 SE 0.00002, not above), gamma 0.008 / w 200 +0.00001, C 0.02 +0.00000, C 0.005 -0.00002, NCA block w 200 -0.00005, NCA gamma 0.06 -0.00004, map RBF without the NCA block 0.99168 (-0.00102). Eleven runs in a row without a gain above 2 SE: classification is at its plateau again. The third block measures closeness in the thermometer (quantile-rank) space, which is robust to the heavy tails of the raw counts; it adds a little next to the NCA block but cannot replace it.

Submission 1 adopts the three-block kernel (NCA on every training row as before); submission 2 (isotropic two-block hedge) stays as uploaded.

Exact pipeline of the new submission 1 (`r5_final_classification_1`, logged again under the same name; the earlier two-block run is 0.99259): **0.99270**, std 0.0011, gap +0.0073, +0.00214 ± 0.00033 vs `r4_pb_en` (15 of 15 folds), +0.00104 ± 0.00015 vs submission 2. New `classification_1.csv` sha256 `36b08589…`; the other three files are unchanged.

## Round 5c to 5f: AGOP feature weights, Laplacian kernels, a polynomial kernel on the map (paired vs `r5c_pb_g0.004_w100` unless noted)

AGOP (average gradient outer product of a kernel ridge surrogate, Recursive Feature Machine, Radhakrishnan et al., Science 2024) was taken as an idea from IF3170 G04's SVM report and written from the paper (no code taken). The weighted Laplacian kernel exp(-sum_d theta_d |a_d - b_d|) (Chapelle, Haffner, Vapnik 1999) uses the square roots of the learned NCA / AGOP weights.

| Run | Idea | CV | Decision |
| --- | --- | --- | --- |
| `r5d_agop_p0.5_r2` / `p1_r2` / `p0.5_r1` | AGOP weights instead of NCA in the RBF block | 0.99248 / 0.99220 / 0.99258 | worse than NCA (0.99269) |
| `r5d_lap_nca_g0.02` / `g0.05` / `g0.08` / `g0.12` | Laplacian with NCA weights instead of the NCA-RBF | 0.99190 / 0.99261 / 0.99274 / 0.99239 | same level as the RBF at gamma 0.08 (+0.00005 ± 0.00013) |
| `r5d_lap_agop_g0.03` | Laplacian with AGOP weights | 0.99199 | worse |
| **`r5d_rbf_plus_lap`** | **+ an NCA-Laplacian block (gamma 0.05, w 100) next to the NCA-RBF** | **0.99279** | **+0.00010 ± 0.00003 (14 of 15 folds): real** |
| `r5e_lap_w200` | Laplacian weight 200 | 0.99283 | +0.00004 ± 0.00002 vs `r5d_rbf_plus_lap`: real |
| **`r5e_lap_w300`** | **Laplacian weight 300** | **0.99286** | **+0.00003 ± 0.00002 vs w 200: real, new best (+0.00230 ± 0.00035 vs `r4_pb_en`)** |

The L1 and L2 distances on the same learned metric see closeness differently (L1 is less dominated by one large difference), and their sum is better than either. Laplacian gamma 0.03 / 0.08 and w 50 / 100 at gamma 0.08 were noise or worse.

Plateau check on `r5e_lap_w300` (paired): Laplacian w 400 -0.000002, w 500 -0.000007, w 700 -0.00003, NCA-RBF w 200 -0.000015, + a degree-2 polynomial kernel on the thermometer map (every product of two threshold bits, the kernel form of summed depth-2 trees) at w 20 / 100 / 400: 0.99285 each (noise; the map RBF block already carries these interactions), and the four `r5f_p_*` runs below.
Paired on `r5e_lap_w300` (cont.): C 0.02 gives the same 15 folds (+0.000000), NCA-RBF gamma 0.06 +0.000012 ± 0.000031, Laplacian gamma 0.04 -0.000038 ± 0.000023, map RBF gamma 0.008 +0.000011 ± 0.000025. Eleven runs in a row without a gain above 2 SE: classification is at its plateau.

## Round 5 final choice, revised (classification)

| Submission | Configuration | CV AUC | vs round 4 submission 1 (paired) |
| --- | --- | --- | --- |
| `classification_1.csv` | one SVM (SMO, C 0.01), kernel = linear on the round 4 map + 300 x NCA-RBF on z (gamma 0.05) + 100 x RBF on the map (gamma 0.004) + 300 x NCA-Laplacian on z (gamma 0.05); NCA on every training row | **0.99285** (exact pipeline `r5_final_classification_1`; cached 5,000-row NCA 0.99286) | about +0.0023 (cached run: +0.00230 ± 0.00034) |
| `classification_2.csv` | unchanged: linear + isotropic RBF (gamma 0.06, w 200) | 0.99166 | +0.00110 ± 0.00029 |

New `classification_1.csv` sha256 `d5c7cf5d…`. Uploaded so far: the two-block submission 1 (CV 0.99259, public 0.99050) and submission 2 (public 0.98982); the four-block file still has to be uploaded.

Public leaderboard of the four-block `classification_1.csv` (uploaded 2026-11-29): **0.99139**, +0.00089 over the two-block file (0.99050); CV expected +0.00026, within the public AUC noise of about ±0.003. Recorded only; the choice stays CV-based.

## 2026-12-03 — classification histogram kernel

The Kaggle public leaderboard listed G09 at 0.99304 and G06 at 0.99243. G09's public main at commit 2915ac15e02f1555b2b95cb03bc0df922a9f103e and classification PRs 3–5 did not link that leaderboard entry to a particular model. Their pooled five-fold benchmark reports scratch OOF AUC 0.9608 KNN, 0.9639 CART, 0.9796 logistic regression and 0.9066 Gaussian NB. PR 4 describes 16-bin histogram NB and mutual-information feature ranking. References: https://github.com/gelatonnn/IF3070_G09_YesWeRHackers/pull/4 and https://github.com/gelatonnn/IF3070_G09_YesWeRHackers/blob/2915ac15e02f1555b2b95cb03bc0df922a9f103e/classification_notebook_final/output/bonus/sklearn_comparison.png .

G06's independent candidate adds a histogram kernel to its sharper single SVM. Feature percentiles and smoothed class association weights are fitted from the training fold. The 16 rank bins use a separate missing category. Weighted bin disagreement D gives the extra kernel 150 exp(-4D).

| Mean fold AUC | Seed 0 (screen) | Seed 1 | Seed 2 | All 15 folds |
|---|---:|---:|---:|---:|
| Sharper reference | 0.993252 | 0.993145 | 0.992988 | 0.993128 |
| Plus histogram | 0.993313 | 0.993185 | 0.993020 | 0.993173 |

8/15 paired folds improved (3/5 on seed 0 and 5/10 in the other two seeds). The positive difference is small. Rank and log-odds distances did not beat the reference across the ten confirmation folds. Additional seed-0 screens tested structural URL/page features, a pairwise squared-hinge ranking objective and local Fisher distances; none beat the histogram candidate. Public AUC of the new file is unverified.

Reproduce with `python -m src.kaggle.exp_cls_rank_features --export hist` or the histogram export at the end of `src/experiments/kaggle_classification.ipynb`.

### Classification follow-up, 2026-12-03

The user reported public AUC 0.99255 for classification_hist.csv. Public target 0.99304. All variants below fit a single scratch SVM. Seed 0 selected settings, followed by paired comparisons on seeds 1 and 2. These repeat splits of the same training rows.

| Kernel or margin change | Selection seed AUC | Mean AUC on two confirmation seeds | Mean of all 15 folds | Fold wins vs reference |
|---|---:|---:|---:|---:|
| Histogram reference | 0.99331345 | 0.99310294 | 0.993173 | — |
| Adaptive margin, 0.3 | 0.99336531 | 0.99314133 | 0.993216 | 9 |
| Bounded distance | 0.99335015 | 0.99313340 | 0.993206 | 11 |
| Supervised intervals | 0.99337405 | 0.99315529 | 0.993228 | 11 |

Preferred CSV: classification_hist_interval.csv. Interval boundaries, feature weights and kernel reference rows are fit on training rows only. The team reported a public AUC of 0.99262, up 0.00007 over the histogram reference and 0.00042 below the target. Reproduction: final sections of kaggle_classification.ipynb. Fold comparisons: exp_cls_intervals, exp_cls_landmarks and exp_cls_bounded under src/kaggle.

## Round 6 (2026-12-03): final kernel, error analysis, and the plateau

Same 15 folds. A change counts only when its paired gain over the 15 folds is larger than two standard errors (2 SE), measured against the reference of its time. Reference at the start: the uploaded supervised-interval SVM (`exp_cls_intervals`, setting `interval`, CV 0.993228, public 0.99262). Code: `src/kaggle/exp6.py` caches the reference kernel of every fold (`data/cache_r6/`, git-ignored) and the out-of-fold decision values (`output/eda/oof_r6_cls.npz`), so a candidate block only costs its own computation and one SMO run; `src/kaggle/final_cls.py` (`FinalSVM`) is the final model as one class (fit, predict_proba, save, load), used by `python -m src.kaggle.submit_final cls` and by the final notebook. The cached reference reproduces the logged CV exactly (0.9932282), and `FinalSVM` reproduces the cached NCA weights of fold 0 exactly (AUC 0.992259 against 0.992262, a float summation-order difference).

### R6 error analysis (out-of-fold decision values of the reference)

- The ranking errors are concentrated: the 100 hardest training rows carry 39% of all misordered pairs, the 400 hardest 66%.
- Rows with a NaN are not harder (rank-loss ratio 0.96 to 1.26 per NaN column), so imputation is not a lever.
- No leakage through `id` or row order: AUC of the id as a number 0.5002, of the row index 0.5129, lag-1 label correlation 0.019.
- The hardest rows are exceptions inside their domain group: of the 50 hardest rows, 42% have training rows with the same domain record, and the majority label of those neighbours agrees with the row's own label in only 52% of cases (90% over all rows). Their label differs from the rest of the domain, which no domain-level feature can explain.
- Exact repeats of feature blocks add nothing: the URL block (37 columns) repeats for 0.3% of the rows, the host block never (its ratio columns carry jitter), and the page block for 13% (mostly empty pages, already a known group).
- Domain pairs (same domain record) agree on the label in 97.5% of cases when `indeks_google` is equal and in only 35.4% when it differs; PageRank equal / different 88.1% / 79.8%.

### R6 runs (paired vs the reference of their time)

| Run | CV | gain ± 2 SE | folds better | > 2 SE |
| --- | --- | --- | --- | --- |
| `r6_c_scale_m0.7` / `m1.4` (C x 0.7 / x 1.4) | 0.993229 | +0.000000 ± 0.000001 | 5/15 | no: no dual coefficient reaches C, the SVM is effectively hard-margin |
| `r6_reweight_linear0.7` / `1.4` | 0.993231 / 0.993195 | +0.000003 / -0.000033 | 8 / 4 | no |
| `r6_reweight_maprbf50` / `200` | 0.993232 / 0.993217 | +0.000004 / -0.000011 | 8 / 6 | no |
| `r6_reweight_ncarbf200` / `450` | 0.993191 / 0.993246 | -0.000038 / +0.000018 ± 0.000031 | 2 / 10 | no |
| `r6_reweight_ncalap200` | 0.993197 | -0.000031 | 2 | no |
| **`r6_reweight_ncalap450`** | **0.993250** | **+0.000022 ± 0.000018** | **11/15** | **yes: new reference** |
| `r6_reweight_domain120` / `320` | 0.993226 / 0.993179 | -0.000002 / -0.000049 | 8 / 3 | no |
| `r6_reweight_hist90` / `250` | 0.993232 / 0.993204 | +0.000003 / -0.000024 | 7 / 5 | no |
| `r6_reweight_interval90` / `250` | 0.993223 / 0.993205 | -0.000005 / -0.000024 | 6 / 5 | no |

Paired vs `r6_reweight_ncalap450` (0.993250):

| Run | Idea | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- |
| `r6_reweight_ncalap650` | Laplacian weight 650 | 0.993260 | +0.000010 ± 0.000023 | 9 |
| `r6_reweight_ncarbf450.0_ref0.993250` | NCA-RBF weight 450 | 0.993257 | +0.000007 ± 0.000029 | 10 |
| `r6_power_p2.0` | NCA weights raised to 2 instead of 1.5 | 0.993251 | +0.000001 ± 0.000037 | 10 |
| `r6_product_...b2.0` | + 100 x domain block x NCA-RBF block (product kernel) | 0.993265 | +0.000015 ± 0.000028 | 8 |
| `r6_product_...b4.0` | + 100 x domain block x histogram block | 0.993258 | +0.000008 ± 0.000026 | 6 |
| `r6_pseudo_q0.5_seeds0` | self-training (Q-12): refit the whole pipeline on the training fold + the 50% most confident test rows with their predicted labels (seed 0 folds, paired with the plain fit of the same code) | 0.993323 vs 0.993392 | -0.000070 ± 0.000121 | 2/5 |
| `r6_domain_cond_idx1.0` / `0.85` / `0.7` / `0.5` | domain block only between rows with the same `indeks_google` (product with an indicator kernel, full or soft) | 0.993286 / 0.993295 / 0.993298 / 0.993291 | +0.000036 to +0.000048 ± 0.00006 to 0.00011 | 9 to 11 |
| `r6_domain_cond_idx1.0_w300.0` | same, weight 300 | 0.993289 | +0.000039 ± 0.000131 | 10 |
| `r6_domain_cond_idx1.0_pr0.5` / `idx0.7_host0.5` | also PageRank / hostname length | 0.993241 / 0.993230 | -0.000009 / -0.000020 | 5 / 4 |

The index-conditioned domain block moves the mean in the right direction in every setting, but its fold-to-fold spread is about three times the effect, so it never passes 2 SE and is not adopted.

Second pass after the first plateau (new directions, same reference `r6_reweight_ncalap450`):

| Run | Idea | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- |
| `r6_domain_signed_b200.0` / `b300.0` / `b450.0` | + b x domain block x s(a) s(b), s = +1 / -1 by `indeks_google`: same-domain rows with a different index become anti-similar (PSD product kernel) | 0.993272 / 0.993203 / 0.993070 | +0.000022 ± 0.000153 / -0.000047 / -0.000180 | 8 / 5 / 3 |
| `r6_c_scale_m0.1` / `m0.03` | a real soft margin: C x 0.1 / x 0.03, so the dual coefficients of the exception rows are capped | 0.992924 / 0.990816 | -0.000326 / -0.002434 | 1 / 0 |
| `r6_hist_bins_k16.0_expo0.6` | check: the reference histogram rebuilt by the new code | 0.993250 | 0.000000 | 0 |
| `r6_hist_bins_k32.0` / `k8.0` | 32 / 8 rank bins per feature | 0.993261 / 0.993241 | +0.000011 ± 0.000037 / -0.000008 | 8 / 6 |
| `r6_interval_pen_p3.0` / `p12.0` | interval penalty 3 / 12 instead of 6 | 0.993226 / 0.993196 | -0.000024 / -0.000053 | 4 / 4 |

Capping the exception rows hurts clearly, as the edited-nearest-neighbour runs of round 5 already showed: those rows carry signal for their neighbours.

Third pass (10:19 to 11:16 WIB, new directions, paired vs `r6_reweight_ncalap450` until a step passes). Code: new variants in `src/kaggle/exp6.py` (`normalize`, `indicator`, `segment_nca`, `cond_block`, `cond_local`, `group_scale`, `nca_l1`, `segment_power`).

| Run | Idea | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- |
| `r6_normalize_t1.0` | cosine normalization of the whole kernel, k(a, b) / sqrt(k(a, a) k(b, b)) (only the linear block varies in norm: k(a, a) from 1,300 to 7,260) | 0.993205 | -0.000045 ± 0.000038 | 5 |
| `r6_group_scale_kind3.0_m0.5` / `m1.5` / `m2.0` | thermometer bits of the map scaled inside the linear block | 0.993218 / 0.993262 / 0.993262 | -0.000032 / +0.000012 / +0.000012 | 4 / 9 / 7 |
| `r6_group_scale_kind1.0_m0.5` / `m2.0` | raw z columns of the map, same | 0.993264 / 0.993202 | +0.000014 / -0.000048 | 10 / 3 |
| `r6_group_scale_kind5.0_m2.0` | bit x column products, same | 0.993266 | +0.000016 ± 0.000020 | 8 |
| `r6_group_scale_kind6.0_m0.0` / `m0.25` / `m0.5` / `m2.0` | the `indeks_google` copy of the thermometer code, same | 0.993276 / 0.993282 / 0.993264 / 0.993213 | +0.000026 ± 0.000045 / +0.000032 ± 0.000029 / +0.000014 / -0.000037 | 8 / 8 / 8 / 2 |
| `r6_cond_block_w150.0_which2.0` | + 150 x NCA-RBF counted only between rows with the same `indeks_google` | 0.993274 | +0.000024 ± 0.000030 | 11 |
| `r6_cond_block_w150.0_which3.0` / `w300.0` | + NCA-Laplacian, same | 0.993266 / 0.993262 | +0.000016 / +0.000012 | 8 / 7 |
| `r6_cond_block_w100.0_which6.0` | + map RBF, same | 0.993225 | -0.000025 | 5 |
| `r6_cond_local_s0.3` / `s0.6` / `s0.9` | every local block scaled by 1 - s between rows with a different `indeks_google` | 0.993246 / 0.993166 / 0.993000 | -0.000004 / -0.000084 / -0.000250 (2 SE up to 0.00017) | 8 / 5 / 5 |
| **`r6_segment_nca_w150.0`** | **+ 150 x RBF inside each `indeks_google` group, with an NCA metric learned on the training rows of that group only (block-diagonal, so PSD)** | **0.993301** | **+0.000051 ± 0.000026** | **14** |

`r6_group_scale_kind6.0_m0.25` passed 2 SE by a hair with 8 of 15 folds; the segment block passed with 14 of 15 and the largest gain of the round, so the segment block was promoted first (`exp6 promote segment_nca --opt w=150`, new reference CV 0.9933013) and the group scale was tested again on top of it.

The two group metrics differ (full training rows, weights normalized to sum 1): without a Google index the NCA puts the most weight on `favicon_eksternal` 0.053, `jumlah_tanda_hubung` 0.053, `domain_di_merek` 0.052, `kata_terpendek_mentah` 0.050 (pooled metric 0.020, 0.045, 0.015, 0.014); with an index on `panjang_hostname` 0.044, `domain_dengan_copyright` 0.044, `jumlah_tanda_hubung` 0.042, `lalu_lintas_web` 0.038. The correlation of the log weights between the groups is 0.68 (0.77 and 0.82 with the pooled metric). The pooled metric restricted to same-index pairs (`cond_block`, +0.000024) gives about half of the gain; the other half comes from the group's own feature weights.

Domain-record frequency (EDA, no run): 6,800 of the 8,021 training rows have a unique domain record (age, registration, traffic) and 84 share it with one other row, so a count feature has almost no support; the log count over train and test adds nothing to the OOF decision value (log-likelihood -793.8 -> -793.2 with two extra parameters).

Paired vs `r6_segment_nca_w150.0` (0.993301):

| Run | Idea | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- |
| `r6_reweight_segment100.0` / `250.0` | segment block weight | 0.993294 / 0.993300 | -0.000007 / -0.000002 | 4 / 6 |
| `r6_group_scale_kind6.0_m0.25_ref0.993301` | `indeks_google` copy x 0.25 in the linear block | 0.993329 | +0.000027 ± 0.000032 | 8 |
| **`r6_group_scale_kind6.0_m0.5_ref0.993301`** | **`indeks_google` copy x 0.5 in the linear block** | **0.993322** | **+0.000021 ± 0.000018** | **9: passes, new reference (CV 0.9933219)** |
| `r6_reweight_ncarbf200.0_ref0.993301` | pooled NCA-RBF weight 200 | 0.993299 | -0.000002 | 7 |
| `r6_segment_nca_w150.0_col4.0` | + a second segment block inside the `alamat_ip` groups | 0.993280 | -0.000021 ± 0.000039 | 7 |

With the segment block in the kernel, the linear block's copy of the thermometer code for `indeks_google = 1` (the index-specific shapes of round 2) is worth less: the group structure is now carried by a local block as well.

Paired vs `r6_group_scale_kind6.0_m0.5_ref0.993301` (0.993322):

| Run | Idea | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- |
| `r6_group_scale_kind6.0_m0.5_ref0.993322` (again) | the copy x 0.25 in total | 0.993320 | -0.000002 ± 0.000042 | 5 |
| `r6_reweight_segment200.0` | segment block weight 200 | 0.993320 | -0.000002 ± 0.000009 | 7 |
| `r6_reweight_ncalap350.0` | NCA-Laplacian weight 350 | 0.993314 | -0.000007 ± 0.000014 | 6 |
| `r6_reweight_linear0.85` | linear block weight 0.85 | 0.993315 | -0.000007 ± 0.000015 | 6 |
| `r6_indicator_w50.0` | + 50 [same `indeks_google`] (a separate offset per group) | 0.993297 | -0.000025 ± 0.000023 | 6 |
| `r6_segment_nca_w150.0_col5.0` | + a second segment block inside the `domain_di_judul` groups | 0.993308 | -0.000014 ± 0.000037 | 8 |
| `r6_segment_nca_w150.0_lap1.0` | + a Laplacian block inside the `indeks_google` groups (square roots of the group weights) | 0.993310 | -0.000012 ± 0.000029 | 5 |
| `r6_nca_l1` | Laplacian block weights learned by NCA for the L1 distance itself (soft-neighbour objective with \|a_d - b_d\| in place of the square, 2,000-row subsample) instead of the square roots of the RBF weights | 0.993313 | -0.000009 ± 0.000050 | 6 |
| `r6_segment_power_p1.0` / `p2.0` | group NCA weights raised to 1 / 2 instead of 1.5 | 0.993305 / 0.993328 | -0.000017 ± 0.000016 / +0.000006 ± 0.000013 | 6 / 9 |

A variant run again against a later reference is logged in `classification_results.jsonl` with the suffix `_ref<reference CV>`, so every run keeps its own row (the final notebook reads the log by name). Runs that were still reading the cached kernels when a promotion was due (`nca_l1` twice, the `domain_di_judul` segment run once) were stopped before they finished and run again on the new reference, so a promotion never rewrote a kernel under a running comparison; only the clean reruns are logged.

### Round 6 plateau and final choice (classification)

After the first plateau (22 runs in a row without a gain above 2 SE after `r6_reweight_ncalap450`: self-training, product kernels, a sharper NCA metric, a domain block conditioned on or signed by the Google index, a real soft margin, histogram and interval settings), the third pass turned the error analysis into a new block: a metric learned inside each `indeks_google` group (`r6_segment_nca_w150.0`, +0.000051 ± 0.000026, 14 of 15 folds), and on top of it a smaller index copy in the linear block (`r6_group_scale_kind6.0_m0.5_ref0.993301`, +0.000021 ± 0.000018, 9 of 15). The ten runs after that step give no paired gain above 2 SE (group-scale again, segment weight 200, Laplacian weight 350, linear weight 0.85, an index offset, a second segment block on `domain_di_judul`, a segment Laplacian, L1-NCA weights, segment power 1 and 2), so classification is at its plateau and the search stops at 11:16 WIB (rule of the round: 10 runs without a gain above 2 SE). Round 6 CV: 0.993228 (interval SVM) -> 0.993322.

| File | Model | CV AUC (cached folds) | Public AUC |
| --- | --- | --- | --- |
| `classification_final.csv` (sha256 `a5f06971...`, uploaded 2026-12-03 11:16 WIB, ref 59285212) | `FinalSVM`: linear(phi, `indeks_google` copy x 0.5) + 100 RBF(phi) + 300 NCA-RBF(z) + 450 NCA-Laplacian(z) + 200 domain + 150 histogram + 150 interval + 150 group NCA-RBF(z), C 0.01, Platt | **0.993322** | 0.99258 |
| `archive/classification_final_8block.csv` (sha256 `48f19bbd...`, 10:48 WIB, ref 59284388) | same without the index-copy scale | 0.993301 | 0.99259 |
| `archive/classification_final_7block.csv` (sha256 `d6d77874...`, 04:40 WIB, ref 59272091) | seven blocks (no group block) | 0.993250 | 0.99267 |

By CV the last file is the best (+0.000072 over the seven-block file, each of the two steps above 2 SE), and it stays the final submission. Its public score is 0.00009 lower than the seven-block file's, the opposite direction of CV but far inside the public noise (about ±0.003 on 30% of the test rows, roughly 1,000 rows); the public score was recorded and not used for the choice. The public target 0.99304 (another team) stays 0.00037 above our best public score (0.99267) and was not reached. Kaggle reported "2 submissions remaining today" after the third upload of 2026-12-02 (UTC), so the effective limit of these competitions is 5 per day, not 10; on 2026-12-03 (UTC) two classification uploads were used.


## Round 7 (2026-12-03, afternoon): KNN after the assistants' answer

The assistants answered on 2026-12-03 (`docs/CONSTRAINT.md`, Q-16): the Kaggle models may only be KNN, DTL, Logistic Regression, Naive Bayes, or Linear Regression from scratch, SVM is not allowed, and a separate model whose output feeds another model is forbidden. Every round 5 and 6 SVM (and the round 4 pipelines with per-pattern regression imputation) is therefore withdrawn, and the SVM code is deleted. Round 7 started from a classmate's hint (KNN, k = 91, votes weighted by similarity^8, rank 4 on the leaderboard).

Harness `src/kaggle/exp7.py` (`python -m src.kaggle.exp7 cls grid|fine`): the 15 cached folds of `data/cache_r5/cls_zm_*` (log1p, median imputation, z-score, NaN indicators, 91 columns, preprocessing fitted on each training fold). Diagonal NCA (3,000-row subsample, 100 iterations) is learned once per fold on its training rows; every setting reuses the sorted neighbour lists, so all are scored on the same splits. Vote weight `s^q` with `s = 1/(1+d)` (Minkowski) or `max(cos, 0)` (cosine). Per-fold AUCs: `output/experiments/r7_knn_grid.json` (729 settings) and `r7_knn_fine.json` (192 settings).

| Run (logged in `classification_results.jsonl`) | Setting | CV AUC | Paired vs final |
| --- | --- | --- | --- |
| `r7_knn_start` | classmate's start: k 91, q 8, Euclidean, no feature weights | 0.98084 | final +0.00954 +/- 0.00097, 15/15 folds |
| `r7_knn_nca_l2` | + NCA weights | 0.98801 | |
| `r7_knn_nca_cos` | NCA weights, cosine | 0.98820 | |
| `r7_knn_nca_l1` = `r7_knn_final` | NCA weights, Manhattan, k 91, q 8 | **0.99037** (std 0.00148) | |
| `r5_knn_k15_nca` | round 5 KNN (k 15, 1/d votes, NCA, Euclidean) | 0.98471 | final +0.00567 +/- 0.00072, 15/15 |
| `r4_pb_med` | Logistic Regression, round 4 map, median imputation | 0.99037 | +0.00000 +/- 0.00058, 7/15 (tie) |
| `r4_pb_en` | same with per-pattern regression imputation (withdrawn) | 0.99056 | -0.00018 +/- 0.00058 |
| `c45_cf0.5_leaf5` | C4.5 | 0.96943 | |
| `nb_bins10` | Naive Bayes, 10 bins | 0.94760 | |

Grid findings: power 8 is the best power for every distance (q 0 = plain majority vote is far worse, q 12 and above too sharp); Manhattan beats Euclidean and cosine by about 0.002 on NCA weights; NCA weights add 0.007 over unweighted features. The fine sweep around the optimum (Manhattan, k 41 to 121, q 5 to 10, NCA exponent 0.5 to 1.25) is flat: 25 settings between 0.99029 and 0.99040, so the classmate's k 91 and q 8 stay and only the metric changed. Fold 0 of the live `FinalKNN` reproduces the cached AUC exactly (0.988442).

Final choice: `FinalKNN` (`src/kaggle/final_cls.py`). It ties with Logistic Regression on the median map; KNN is kept because it is the directed method and the local models of rounds 5 and 6 transferred better from CV to the public split (round 4 Logistic Regression: CV 0.99056, public 0.98805).

| File | Model | CV AUC | Public AUC |
| --- | --- | --- | --- |
| `classification_final.csv` (sha256 `eaeb9efe...`, uploaded 2026-12-03 16:46 WIB, ref 59296558) | `FinalKNN`: k 91, similarity^8 votes, NCA weights, Manhattan, median imputation | 0.99037 | 0.99110 |

The public score is 0.0007 above CV, inside the public noise (about +/- 0.003), so CV and public agree.

Informational uploads after the final (the user asked to use the remaining uploads; the final stays `FinalKNN`, because a switch would need another notebook run before the freeze):

| Kaggle ref | Model | CV AUC | Public AUC |
| --- | --- | --- | --- |
| 59298616 | Logistic Regression L2 on the round 4 map, median imputation (`r4_pb_med`) | 0.99037 | 0.98842 |
| 59298624 | classmate's start: KNN k 91, similarity^8, Euclidean, no feature weights (`r7_knn_start`) | 0.98084 | 0.97860 |

Public confirms the CV order: the tuning (NCA weights, Manhattan) gains +0.0125 public over the classmate's start (+0.0095 in CV), and at equal CV the KNN generalizes better than Logistic Regression (0.99110 against 0.98842), as the local models of rounds 5 and 6 did.
