# Regression Experiment Log (K-02)

Metric: RMSE (lower is better). Model: from-scratch `LinearRegressionGD` (batch gradient descent with Nesterov momentum, L2 or proximal L1, bias not penalized), standardized inputs, predictions clipped to [47, 91]. Validation: repeated 5-fold, 3 repeats, seeds 0, 1, 2 (15 folds). All preprocessing, including imputation models and the position classifier, is fitted inside each training fold. Raw fold scores are in `regression_results.jsonl`, and `python -m src.kaggle.summary reg <ref>` gives paired differences. In this table, gap = train RMSE − CV RMSE, so a negative gap means train is better.

**Noise rule.** Fold std is about 0.006 to 0.015, and paired 2 SE is about 0.0004 to 0.0015. A change counts only when the paired difference exceeds 2 SE.

## Cycle 0: EDA (`output/eda/`)

- Target mean 65.73, std 6.99, range 47 to 91. The baseline RMSE of 6.97 equals the target std.
- `reaksi` r = 0.88, `ketenangan` 0.69, `potensi` 0.66, log `klausul_pelepasan` 0.86, log `gaji` 0.76. Log transforms raise the money correlations a lot (0.53 → 0.86).
- GK attributes above 40 identify goalkeepers in 99.98% of rows with a known position, and 63 rows with a NaN position are goalkeepers by this rule.
- Within outfield players, `reaksi` 0.88, `ketenangan` 0.82, `umpan_pendek` 0.81, and `kontrol_bola` 0.79. Within goalkeepers, the GK attributes reach 0.94 to 0.96. Different groups weight different attributes, as in a position-specific rating formula.
- `level_liga` is jittered around 1 to 4 (max 0.08 from an integer). `tipe_badan = Unik` (81 rows) has mean 80.3.
- The potential-rating gap falls from 18.5 at age 16 to about 0 from age 29 on (sd about 0.8 there).
- No duplicates, no ID signal (r 0.0008), and small train/test shift (max KS 0.025).

## Cycle 1: cleaning steps and the first interactions (alpha 1e-4)

| Run | CV RMSE | Decision |
| --- | --- | --- |
| plain linear, median impute, one-hot cats | 1.6963 | reference |
| round `level_liga` / NaN indicators / split `tipe_badan` / NaN position + GK attributes → Kiper | 1.696 / 1.695 / 1.697 / 1.695 | each alone is noise |
| log1p money | 1.4081 | big gain, keep |
| all cleaning together | 1.3307 | keep all (they help in combination) |
| level as one-hot | 1.3282 | small. Kept numeric |
| GK flag x all numeric | 1.2302 | goalkeepers need their own slopes |
| 12 positions x all numeric | 0.5849 | rating is a position-specific formula |
| 9 position groups (GK, CB, FB, DM, CM, AM, WM, W, ST) x all numeric | **0.5803** | fewer parameters, same signal |

## Cycle 2: conditioning, alpha, position imputation

| Run | CV | Decision |
| --- | --- | --- |
| standardize every final column (`final_scale`) | 0.5720 | keep: fairer L2, and GD runs twice as fast |
| alpha 1e-5 / 1e-3 | 0.5709 / 0.5890 | small alpha is better, the model is not variance-limited |
| NaN position → nearest train centroid | 0.5231 | big gain: residual RMSE on the 566 NaN-position rows was 1.68 |
| 12 positions + centroid | 0.5263 | groups stay better |
| `potensi` x `usia`, `usia²`, `reaksi²` | 0.5701 | small |

Residual analysis (holdout 80/20) after cycle 2: goalkeepers had RMSE 0.85, against about 0.40 for outfield positions. A missing `kiper_posisi` or `kiper_refleks` was filled with the global median, which is an outfield value. NaN money values also had larger errors.

## Cycle 3: model-based imputation

| Run | CV | gap | Decision |
| --- | --- | --- | --- |
| linear imputation: each NaN column predicted by least squares from the complete columns (fit on train) | 0.4917 | -0.036 | keep: GK holdout RMSE 0.85 → 0.48 |
| + position by multinomial logistic regression, hard label | 0.4280 | -0.020 | |
| + position probabilities as soft one-hot (and soft interactions) | **0.4227** | -0.018 | keep: NaN-position holdout RMSE 1.68 → 0.58 |
| 12 positions, soft | 0.4280 | | |
| + reputation one-hot | 0.4224 | | noise |

The position classifier is scikit-learn `LogisticRegression`, used only as a preprocessing imputer fitted on training rows with a known position. The submitted model is still the single from-scratch linear regression.

GD convergence was checked against the normal equation on the full matrix (12,883 x 429): RMSE 0.40391 (GD, tol 1e-7) vs 0.40390 (normal equation). With tol 1e-9, the max prediction difference is 1e-5.

## Cycle 4: penalty, feature subsets, polynomials

Paired differences against cycle 3's best (0.42266):

| Run | CV | paired | Decision |
| --- | --- | --- | --- |
| interactions only on skill attributes (not money, age, size, ordinals) | 0.41944 | -0.0032 * | keep: fewer, more meaningful interaction parameters |
| L1 1e-4 | 0.41983 | -0.0028 * | per-position formulas are sparse |
| squares of `reaksi`, `potensi`, `ketenangan` + `potensi x usia`, `usia²` | 0.42005 | -0.0026 * | keep |
| L2 1e-5 / no penalty | 0.42043 / 0.42040 | -0.0022 * | small alpha |
| no clipping | 0.42051 | same as clipped | clipping never binds in CV. Kept as a safety bound |
| L1 1e-3 | 0.42647 | +0.0038 | too strong |
| drop money columns | 0.43460 | +0.0119 | money carries signal beyond the attributes |

## Cycle 5: combinations

| Run | CV |
| --- | --- |
| attrs interactions + squares, L2 1e-5 | 0.41913 |
| attrs interactions + L1 1e-4 / 3e-5 | 0.41901 / 0.41922 |
| attrs + squares + L1 1e-4 / 3e-4 | 0.41870 / 0.41892 |
| attrs + squares + reputation one-hot + L1 1e-4 | **0.41841** |

The gains are now around 0.0003 to 0.0005 per idea, the same size as the paired noise.

## Cycle 6: age

EDA showed that the potential-rating gap shrinks nonlinearly with age and vanishes near 29 (for ages 29+, `potensi - target` has mean about 0 and sd 0.8).

| Run | CV | Decision |
| --- | --- | --- |
| age one-hot (17..33) main effects | 0.41795 | keep (-0.0015 vs attrs alone) |
| + `potensi` x age one-hot (age-specific potential slope) | 0.41842 | rejected, more parameters without gain |
| same, ages 16..38 | 0.41863 | rejected |
| age-specific slope + L1 | 0.41807 | rejected |

## Cycle 7: money as a rating proxy

Hypothesis: market value and wage are functions of rating, potential, age, and league, so inverting them needs interactions.

| Run | CV | paired vs best_combo_l1 (0.41711) | Decision |
| --- | --- | --- | --- |
| best combination with L2 1e-5 | 0.41754 | noise | L1 kept |
| + log money x age | 0.41110 | -0.0060 | strong gain |
| + log money x league level | 0.41711 | noise alone | |
| + money x age, money x level, money squares | **0.40984** | -0.0073 | keep |

## Cycle 8: more money structure

| Run | CV | paired vs 0.40984 | Decision |
| --- | --- | --- | --- |
| + money x potential | **0.40946** | -0.0004 * | keep |
| + age-specific money slopes (money x age one-hot) | 0.41069 | +0.0009 | overfits, rejected |
| + money x position group | 0.41047 | +0.0006 | rejected |
| all three | 0.41096 | +0.0011 | rejected |

## Cycle 9: ablations around the best (money x potential)

| Run | CV | paired vs 0.40946 |
| --- | --- | --- |
| + products between the three money columns | **0.40937** | -0.00009 (2 SE 0.00008) |
| level as one-hot | 0.40948 | noise |
| L1 3e-5 / 3e-4 | 0.40971 / 0.40973 | worse |
| drop reputation one-hot | 0.40989 | worse |
| L2 1e-5 instead of L1 | 0.41000 | +0.0005, worse |
| 12 positions instead of 9 groups | 0.41177 | +0.0023 |
| drop age one-hot | 0.41304 | +0.0036 |

## Cycle 10: PCA

| Run | CV |
| --- | --- |
| PCA 99% variance of the final matrix | 0.90261 |
| PCA 100 components | 1.31241 |
| PCA 20 on the plain matrix | 1.87810 |

PCA destroys the sparse position-interaction structure. It is rejected.

## Cycle 11: last check on the money-cross base, and converged finalists (tol 1e-9)

| Run | CV | gap |
| --- | --- | --- |
| L1 5e-5 | 0.40949 | -0.0153 |
| L1 2e-4 | 0.40940 | -0.0144 |
| `final_reg_1`: L1 1e-4, n_iter 60000, tol 1e-9 | **0.40937** | -0.0149 |
| `final_reg_2`: L2 1e-5, n_iter 60000, tol 1e-9 | 0.40988 | -0.0158 |

## Plateau check

The best score moved by only 0.0001 after cycle 8 (0.40946 → 0.40937). Of the 15 runs after `m_pot` (cycles 9 to 11), none improved by more than 0.0001. The fold std is 0.006, so every remaining difference is about 60 times smaller than the noise between folds. Every idea category in the brief has been tried: `reaksi` and `potensi` (squares, age interaction), position x attribute, goalkeeper vs outfield, rounding `level_liga`, log money, splitting `tipe_badan`, position imputation (GK rule, centroid, classifier hard and soft), polynomials, alpha (L1 and L2), clipping, plus missing-value models, feature subsets, money interactions, and PCA. Regression is at its plateau.

## Final choice

| Submission | Configuration | CV RMSE | std | gap | Reason |
| --- | --- | --- | --- | --- | --- |
| `regression_1.csv` | GD + L1 alpha 1e-4. Clean (round level, log1p money, split body type), least-squares imputation, soft position imputation, 9 position groups x skill attributes, squares, money x {age, level, potential, money}, age and reputation one-hot, every column standardized, clip [47, 91] | **0.40937** | 0.0059 | -0.0149 | best CV |
| `regression_2.csv` | same features, GD + L2 alpha 1e-5 | 0.40988 | 0.0059 | -0.0158 | different penalty: keeps every weight, hedges against L1 dropping an attribute that matters for some test players |

Expected leaderboard terms: RMSE_norm = 1 − 0.409 / 6.9676 ≈ 0.941.

## Round 2

Same 15 folds as round 1. A change is real only when the paired difference exceeds 2 SE. Starting reference: `final_reg_1` / `b6_money_cross` (0.40937, identical configuration at tol 1e-7).

### R2 error analysis (OOF, seed 0, best round 1 model, RMSE 0.4090)

- **Integer target.** Every target is an integer. Rounding the OOF predictions raises RMSE from 0.409 to 0.470, because the residual (0.41) is larger than the rounding step can absorb.
- **Is the rating an exact formula?** Within each exact position, rows with every skill attribute present, in-sample OLS on the 34 skill attributes gives RMSE 0.38 to 0.41 (GK 0.45), and rounding that fit is also worse. So even a perfect per-position linear formula on the given attributes leaves about 0.40. The attributes carry noise, and known-position rows (OOF 0.38 to 0.40) are already at that floor.
- **By segment:** NaN position 566 rows, RMSE 0.584 (9.0% of squared error). GK 0.448 (13%). Wingers 0.433. Reputation 3 to 5 rows 0.55 to 0.63 (5.4%). NaN `nilai_pasar` 0.432 vs 0.405 (16%). NaN `klausul_pelepasan` 0.430. NaN `kiper_refleks` 0.489.
- **By prediction level:** residual mean +0.11 at predictions 75 to 78, +0.21 at 78 to 80, -0.39 above 83. The top end is not linear in the current features.
- **Position rules for NaN-position outfield rows (503 rows):** soft mixing (current) 0.598, the maximum over the 9 group predictions 0.763, the classifier's top group 0.697, and an oracle (best group in hindsight) 0.319. The listed position is the best-rated group for only 68% of known rows, so "the overall is the best position" does not hold here. Soft mixing stays the right rule. Any gain must come from better position probabilities.

### R2 cycle 1: from-scratch position imputer (Q-04)

`SoftmaxRegressionGD` (NumPy, L2 with alpha = 1/(C n), Nesterov + restart) replaces scikit-learn `LogisticRegression` inside `RegPrep`. On the full training set, its objective is 0.4836882 against 0.4837601 for scikit-learn's default stopping and 0.4836882 for scikit-learn at tol 1e-10, with a max probability difference of 3e-5 against the latter.

| Run | CV | paired vs `b6_money_cross` | Decision |
| --- | --- | --- | --- |
| scratch softmax, C 1 | 0.40939 | +0.00001 ± 0.00002 | same. New reference `r2_sm_C1`, the imputer is now from scratch |
| C 0.3 / 3 / 10 | 0.40950 / 0.40940 / 0.40942 | +0.00013* worse / noise / noise | C 1 kept |

### R2 cycle 2: position classifier inputs (offline screen on seed 0 folds)

The 9 group predictions per NaN row (matrix P) were kept fixed, and only the classifier was swapped. The metric is RMSE of `sum_g p_g P_g` on the 503 NaN-position outfield rows, plus log loss on held-out known rows.

| Classifier inputs | log loss | NaN-row RMSE |
| --- | --- | --- |
| numeric without money and level (current) | 0.503 | 0.598 |
| same, trained on 12 positions then summed to groups | 0.504 | 0.600 |
| + left-foot and body-build indicators | 0.503 | 0.594 |
| every numeric column (+ money, level) | 0.496 | 0.597 |
| 34 skill attributes only | 0.512 | 0.615 |
| C 0.1 / C 10 | 0.520 / 0.505 | 0.614 / 0.598 |

The best screen gain (0.004 on 4% of rows) is worth about 0.0003 overall. Full CV runs are in cycle 4.

### R2 cycle 3: features from the error analysis (reference `r2_sm_C1`, 0.40939)

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| imputed money gets its own slopes (NaN indicator x every term built from that money column) | 0.40811 | -0.00128 ± 0.00042 * | -0.0154 | real gain: an imputed value is a weak proxy and should not share the observed slope |
| thermometer 16 on `reaksi`, `potensi`, `ketenangan`, `usia`, money | 0.40663 | -0.00276 ± 0.00091 * | -0.0181 | real gain: fixes the curved top end |
| goalkeepers get their own age, money and square terms | 0.40944 | +0.00005 ± 0.00028 | -0.0166 | noise. The GK x attribute interactions already carry the keeper formula |
| round predictions to integers | 0.47151 | +0.0621 ± 0.0032 | -0.0201 | much worse, rejected (matches the error analysis) |

### R2 cycle 4: position classifier inputs in full CV (reference `r2_sm_C1`)

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| + left-foot and body-build indicators | 0.40907 | -0.00032 ± 0.00018 * | -0.0148 | real, small (matches the screen) |
| every numeric column (+ money, level) | 0.40925 | -0.00014 ± 0.00040 | -0.0148 | noise |
| every numeric column + foot + build | 0.40901 | -0.00038 ± 0.00042 | -0.0147 | noise (variance from the money columns) |

### R2 cycle 5: combining the gains

Base `T16` = scratch imputer + thermometer 16 on the key columns + imputed-money slopes. Paired vs `r2_t16_nanx` unless stated.

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| thermometer 16 + imputed-money slopes | 0.40498 | -0.00441 ± 0.00118 * vs `r2_sm_C1`; -0.00165 ± 0.00051 * vs thermometer alone | -0.0185 | the two gains add up |
| 8 bins | 0.40575 | +0.00077 ± 0.00063 | -0.0168 | worse on the mean |
| 12 bins | 0.40543 | +0.00044 ± 0.00051 | -0.0178 | noise |
| 32 bins | 0.40559 | +0.00061 ± 0.00034 - | -0.0218 | worse, larger gap |
| thermometer on every numeric column | 0.41377 | +0.00879 ± 0.00099 - | -0.0375 | overfits |
| thermometer also on five top skill attributes | 0.40553 | +0.00083 ± 0.00055 | -0.0211 | noise / overfits |
| L1 3e-4 | 0.40515 | +0.00017 ± 0.00027 | -0.0172 | noise |
| imputed-value slopes for every imputed column | 0.40491 | -0.00007 ± 0.00023 | -0.0194 | noise. Only money needs them |
| + classifier with foot and build (`TP`) | **0.40470** | -0.00029 ± 0.00016 * | -0.0184 | new best (`r2_t16_nanx_pf`) |

### R2 cycle 6: plateau runs on `TP` (paired vs `r2_t16_nanx_pf`)

| Run | CV | paired | gap | Decision |
| --- | --- | --- | --- | --- |
| L2 1e-5 instead of L1 | 0.40541 | +0.00072 ± 0.00014 - | -0.0195 | worse, kept as the hedge |
| L1 5e-5 | 0.40492 | +0.00022 ± 0.00008 - | -0.0189 | worse |
| L1 2e-4 | 0.40463 | -0.00007 ± 0.00013 | -0.0177 | noise |
| reputation x `potensi` and x `reaksi` | 0.40473 | +0.00003 ± 0.00012 | -0.0185 | noise. The thermometer already fixes the top end, which is where high reputation sits |
| drop age one-hot | 0.40473 | +0.00003 ± 0.00013 | -0.0183 | noise (the age thermometer is equivalent). Kept for continuity |
| imputed money also gets its own thermometer weights | 0.40507 | +0.00037 ± 0.00034 | -0.0195 | noise |
| ablation: thermometer without the money columns | 0.40574 | +0.00105 ± 0.00068 | -0.0169 | worse: the money shape matters most |
| goalkeepers get their own thermometer shapes | 0.43587 | +0.031 ± 0.039 | -0.0529 | unstable: two folds at 0.627. Few keepers per bin give near-collinear columns. Rejected |

## Round 2 plateau check

After `r2_t16_nanx_pf`, 11 runs (cycles 5 and 6) give no paired gain above 2 SE. Every direction in the round 2 brief was tried: position-specific formula (per-group weights are the existing interactions, keepers got separate age/money/square terms and separate thermometer shapes, both rejected), integer target (rounding +0.062), errors at ambiguous positions (max rule, top-group rule, temperature, classifier inputs), and the from-scratch softmax imputer (same CV as scikit-learn). The error-analysis ideas (imputed-money slopes, top-end shape, reputation bonus, imputed GK attributes) were tried too. Regression is at its plateau.

## Round 2 final choice

Converged on the full training set: GD stops after 6,590 (L1) and 8,275 (L2) iterations at tol 1e-9. The L2 model matches the normal equation within 2e-5 on test predictions, and L1 sets 45 of 499 weights to zero. Shift: max KS over the 499 matrix columns 0.025 (`kiper_refleks`), NaN position 4.4% (train) vs 4.0% (test), NaN `nilai_pasar` 14.5% vs 14.9%, predicted mean 65.73 vs 65.85, and the [47, 91] clip binds on 4 test rows.

| Submission | Configuration | CV RMSE | std | gap | Reason |
| --- | --- | --- | --- | --- | --- |
| `regression_1.csv` | round 1 features + from-scratch softmax position imputer (with foot and build), thermometer 16 on `reaksi`, `potensi`, `ketenangan`, `usia` and the three money columns, separate slopes for imputed money. GD + L1 1e-4, n_iter 60000, tol 1e-9 | **0.40470** | 0.0060 | -0.0184 | best CV. -0.00468 ± 0.00118 vs round 1 submission 1 |
| `regression_2.csv` | same features, GD + L2 1e-5 | 0.40542 | 0.0060 | -0.0195 | penalty hedge, keeps every weight. -0.00447 ± 0.00118 vs round 1 submission 2 |

Both CSVs change, and both use the from-scratch imputer now (Q-04 closed). RMSE_norm ≈ 1 − 0.405 / 6.9676 ≈ 0.942.

Public leaderboard after upload (30% of test, about 1,657 rows): submission 1 0.39971, submission 2 0.40005 (round 1: 0.39960 / 0.39966). The CV gain of 0.0047 is smaller than the RMSE noise on the public subset (about ±0.01), so the public scores are the same within noise. The choice stays with CV, which uses 12,883 rows in 15 folds.
