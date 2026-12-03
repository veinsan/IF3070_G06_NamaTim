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

## Round 3

Same 15 folds as rounds 1 and 2. A change is real only when the paired difference exceeds 2 SE. Reference at the start: `r2_t16_nanx_pf` (0.40470, same features as round 2 submission 1 at tol 1e-7).

### R3 error analysis (OOF, seed 0, round 2 submission 1, RMSE 0.4041)

- **By segment:** NaN position (outfield) 503 rows, RMSE 0.584 (8.2% of squared error). GK 0.448 (13%). Reputation 3 to 5: 0.48 to 0.55 (4%). NaN `nilai_pasar` 0.437 (17%), NaN `klausul_pelepasan` 0.427 (9%).
- **Money NaN patterns:** 1,738 rows miss only `nilai_pasar` (RMSE 0.429), 864 miss only `klausul_pelepasan` (0.410), 128 miss both (0.528), and 10,153 have both (0.397). `gaji` is never missing. Log `klausul_pelepasan` = log `nilai_pasar` + 0.58 with correlation 0.991, but the linear imputer only used columns that are complete in train, so a missing market value was never predicted from an observed release clause.
- **Goalkeepers with a missing GK attribute:** 31 keepers with NaN `kiper_posisi` (RMSE 0.66) and 20 with NaN `kiper_refleks` (0.79). The imputation regression is pooled over keepers and outfield players, whose GK attributes live on different scales.
- **By prediction level:** bias -0.14 at predictions 78 to 80 and +0.18 at 83 to 86, +0.33 for true ratings of 85 and above. The top end still bends.
- **By age:** players aged 35 and over have RMSE 0.45 and bias +0.045, while the age one-hot stops at 33.
- **Potential:** `potensi` is not a hard upper bound (1,308 rows have a rating above it, by up to 2), so clipping predictions at the potential is worse (0.404 → 0.491).

### R3 cycle 1: imputation that uses every observed column

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| chained money imputation: a missing money column is also predicted from the other one when observed | 0.39640 | -0.00830 ± 0.00084 * vs `r2_t16_nanx_pf` | 0.0066 | -0.0185 | real, the largest single gain since round 1 |
| separate imputation regressions for goalkeepers | 0.40408 | -0.00062 ± 0.00043 * vs `r2_t16_nanx_pf` | 0.0061 | -0.0184 | real |
| both | 0.39590 | -0.00050 ± 0.00030 * vs chain | 0.0068 | -0.0185 | gains add up |
| one regression per missingness pattern (every column observed in that pattern is a predictor; pattern submodel, Mercaldo and Blume 2020) | 0.39184 | -0.00405 ± 0.00073 * vs chain + GK | 0.0060 | -0.0182 | real. New reference `r3_pattern` |
| pattern + separate goalkeeper regressions | 0.39151 | -0.00033 ± 0.00032 * vs `r3_pattern` | 0.0061 | -0.0182 | real, small |

Where the gain comes from (OOF, seed 0, chain + GK vs round 2): rows with both money columns observed go from 0.397 to 0.385. The money thermometer is shared by observed and imputed values (only the linear money terms have separate imputed slopes), so badly imputed values were bending the shared shape. Rows imputed through the chain improve less (0.429 → 0.417), but rows where both money columns are missing get worse (0.528 → 0.716), as do the 61 rows with NaN `level_liga` (0.44 → 0.60): their imputation did not change, while the imputed-money slopes are now fitted mostly on well-imputed rows. Per-pattern imputation is the general fix: it also uses money for the level, height for the weight, and so on.

### R3 cycle 2: features from the error analysis on the pattern base (paired vs `r3_pattern`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| squares of the inputs in the position classifier (screen on seed 0 folds: NaN-row RMSE 0.584 → 0.567) | 0.39075 | -0.00109 ± 0.00062 * | 0.0060 | -0.0180 | real (also -0.00115 ± 0.00064 on the chain base) |
| extra thermometer edges at the 97th and 99th percentiles | 0.39080 | -0.00104 ± 0.00046 * | 0.0060 | -0.0188 | real: the top-end bend |
| age one-hot up to 38 instead of 33 | 0.39071 | -0.00113 ± 0.00036 * | 0.0060 | -0.0182 | real |
| rows with both money columns missing get their own imputed-money slopes | 0.39132 | -0.00051 ± 0.00062 | 0.0063 | -0.0190 | noise (fold variance, about 100 rows per fold) |
| same + goalkeeper imputation | 0.39121 | -0.00063 ± 0.00076 | 0.0064 | -0.0191 | noise |
| no imputed-money slopes at all | 0.39792 | +0.00608 ± 0.00084 - | 0.0063 | -0.0179 | much worse: imputed money still needs its own slopes |
| imputed money also gets its own thermometer weights | 0.39168 | -0.00016 ± 0.00042 | 0.0062 | -0.0193 | noise |

Position classifier screen (seed 0 folds, the 9 group predictions per NaN-position row held fixed, NaN-row RMSE): base 0.584, + ratio of each attribute to the row mean 0.581, + squares 0.567, sharpening the probabilities (power 1.5 / 2) 0.593 / 0.604, softening (power 0.7) 0.610. A quadratic profile separates neighbouring positions better than a linear one, while temperature only moves probability mass to the wrong group as often as to the right one.

### R3 cycle 3: combining the gains

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| pattern + goalkeeper imputation + squares in the classifier (`PGS`) | 0.39043 | -0.00141 ± 0.00072 * vs `r3_pattern` | 0.0061 | -0.0181 | gains add up |
| `PGS` + split imputed-money slopes | 0.39014 | -0.00029 ± 0.00061 vs `PGS` | 0.0065 | -0.0190 | noise |
| `PGS`, classifier C 0.3 | 0.39057 | +0.00014 ± 0.00011 - vs `PGS` | 0.0060 | -0.0181 | worse |
| `PGS`, classifier C 3 | 0.39038 | -0.00005 ± 0.00012 vs `PGS` | 0.0061 | -0.0180 | noise, C 1 kept |
| `PGS` + top edges + age one-hot to 38 (`PGSTA`) | **0.38878** | -0.00165 ± 0.00050 * vs `PGS` | 0.0059 | -0.0188 | new best (`r3_pgsta`). -0.01592 ± 0.00104 vs round 2 |

### R3 cycle 4: plateau runs on `PGSTA` (paired vs `r3_pgsta`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| age one-hot 16 to 40 | 0.38890 | +0.00013 ± 0.00020 | 0.0060 | -0.0190 | noise |
| top edges at 95/98/99.5 | 0.38860 | -0.00018 ± 0.00048 | 0.0060 | -0.0193 | noise |
| L1 2e-4 | 0.38881 | +0.00003 ± 0.00023 | 0.0058 | -0.0180 | noise |
| L1 5e-5 | 0.38902 | +0.00024 ± 0.00011 - | 0.0059 | -0.0193 | worse |
| L2 1e-5 | 0.38967 | +0.00089 ± 0.00025 - | 0.0059 | -0.0202 | worse, the submission 2 hedge |
| goalkeeper x attribute block with 2x L1 (column scale 0.5 after standardization) | 0.38889 | +0.00011 ± 0.00009 - | 0.0059 | -0.0187 | worse |
| goalkeeper block with half the L1 | 0.38876 | -0.00002 ± 0.00006 | 0.0059 | -0.0188 | noise: the keeper formula is already estimated stably |
| reputation x log money | 0.38889 | +0.00011 ± 0.00020 | 0.0059 | -0.0190 | noise |
| thermometer block with 2x L1 | 0.38864 | -0.00014 ± 0.00006 * | 0.0059 | -0.0186 | real, small |
| position classifier with squares on every numeric column (money and level too) | 0.38825 | -0.00053 ± 0.00027 * | 0.0059 | -0.0188 | real. Round 2 found money in the classifier only added variance; with squares it helps |
| thermometer 20 bins | 0.38830 | -0.00048 ± 0.00062 | 0.0062 | -0.0197 | noise (larger gap) |

Two runs passed 2 SE, so the plateau was not reached and the search continued on their combination.

### R3 cycle 5: combining the last two gains

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| classifier on every numeric column with squares + thermometer block with 2x L1 (`PAT`) | **0.38811** | -0.00014 ± 0.00005 * vs `r3_pf_all_sq`; -0.00067 ± 0.00026 * vs `r3_pgsta` | 0.0059 | -0.0187 | new best (`r3_pt`). -0.01659 ± 0.00099 vs round 2 |
| classifier every numeric + squares, C 3 | 0.38829 | +0.00004 ± 0.00011 vs `r3_pf_all_sq` | 0.0059 | -0.0188 | noise |
| classifier every numeric + squares, C 0.3 | 0.38832 | +0.00007 ± 0.00011 vs `r3_pf_all_sq` | 0.0059 | -0.0188 | noise, C 1 kept |

The PAT-base runs were first logged under `r3_pat_*` names that clashed with the pattern-base runs of cycle 2. They were renamed to `r3_pt_*` in `regression_results.jsonl` (same rows, only the name changed) and in `exp_reg.py`.

### R3 cycle 6: plateau runs on `PAT` (paired vs `r3_pt`)

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| thermometer block with 3x L1 | 0.38807 | -0.00004 ± 0.00005 | 0.0059 | -0.0185 | noise |
| L1 2e-4 | 0.38811 | -0.00000 ± 0.00025 | 0.0058 | -0.0178 | noise |
| top edges at 95/98/99.5 | 0.38784 | -0.00027 ± 0.00049 | 0.0060 | -0.0191 | noise |
| goalkeeper block with half the L1 | 0.38809 | -0.00002 ± 0.00006 | 0.0059 | -0.0187 | noise |
| split imputed-money slopes | 0.38793 | -0.00018 ± 0.00071 | 0.0065 | -0.0197 | noise |
| 20 bins | 0.38757 | -0.00054 ± 0.00061 | 0.0061 | -0.0196 | noise, larger gap |
| imputed money gets its own thermometer weights | 0.38777 | -0.00034 ± 0.00054 | 0.0058 | -0.0199 | noise, larger gap |
| age one-hot 16 to 40 | 0.38830 | +0.00019 ± 0.00027 | 0.0061 | -0.0190 | noise |
| reputation x log money | 0.38822 | +0.00011 ± 0.00020 | 0.0059 | -0.0189 | noise |
| classifier C 3 / C 0.3 (cycle 5, on the base without the thermometer penalty) | 0.38829 / 0.38832 | +0.00018 ± 0.00013 - / +0.00021 ± 0.00012 - | 0.0059 | -0.0188 | worse |

## Round 3 plateau check

After `r3_pt`, 11 runs in a row (thermometer penalty, L1 strength, top edges, goalkeeper penalty, split money slopes, 20 bins, imputed thermometer, age range, reputation x money, classifier C twice) give no paired gain above 2 SE. Every direction in the round 3 brief was tried: NaN position (classifier inputs, squares, money and level as inputs, C, temperature sharpening in the screen), the nonlinear top end (extra thermometer edges at 97/99, at 95/98/99.5, 20 bins), reputation 3 to 5 (reputation x money), money NaN (chained, per-pattern imputation, split slopes, thermometer weights), and goalkeepers with their own regularization (separate imputation, a goalkeeper block with half or twice the L1). The error-analysis ideas (age range beyond 33, potential as an upper bound, ruled out on the data) were tried too. Several runs with a larger mean gain (20 bins -0.0005, imputed thermometer -0.0003) have larger gaps and fold variance, so they do not pass. Regression is at its plateau.

## Round 3 final choice

Converged on the full training set: GD stops on tolerance (1e-9) after 43,797 (L1) and 15,265 (L2) of 60,000 iterations. The thermometer block multiplied by 0.5 makes the L1 problem slower to converge, but it still stops before the limit. The L2 model matches the normal equation within 1.4e-4 on test predictions, and L1 sets 65 of 518 weights to zero. Shift: max KS over the 518 matrix columns 0.025 (`kiper_refleks`), NaN position (outfield) 3.4% of test rows, NaN `nilai_pasar` 14.5% (train) vs 14.9% (test), both money columns missing 0.99% vs 1.25%, predicted mean 65.85 vs 65.73 (train target), and the [47, 91] clip binds on 3 test rows. The rows with both money columns missing are the weakest segment and are slightly more common in test (about 69 rows), a small risk worth about 0.001 RMSE at most.

| Submission | Configuration | CV RMSE | std | gap | vs round 2 (paired) | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `regression_1.csv` | round 2 features + per-pattern imputation (separate for goalkeepers), position classifier on every numeric column and its square, thermometer edges at the 97th and 99th percentiles, age one-hot to 38, thermometer block with 2x L1. GD + L1 1e-4, n_iter 60000, tol 1e-9 | **0.38811** | 0.0059 | -0.0187 | -0.01659 ± 0.00099 vs sub 1 | best CV |
| `regression_2.csv` | same features, GD + L2 1e-5 | 0.38912 | 0.0060 | -0.0202 | -0.01629 ± 0.00106 vs sub 2 | penalty hedge, keeps every weight. 0.00101 ± 0.00027 behind submission 1 |

Both CSVs change and need to be uploaded again. RMSE_norm ≈ 1 − 0.388 / 6.9676 ≈ 0.944.

Public leaderboard after upload (30% of test, about 1,657 rows): submission 1 0.39733, submission 2 0.39743 (round 2: 0.39971 / 0.40005). The order matches CV, and both files beat their round 2 counterparts.

The size of the public gain does not match CV. The paired CV gain over round 2 is 0.0166, with a standard deviation of about 0.0024 for a random set of 1,657 rows (fold differences scaled by row count). The public gain is 0.0024, about 6 sd short. Over rounds 1 to 3 the CV gain is 0.0213 (sd 0.0042 at 1,657 rows) against a public gain of 0.0023. The test features show no shift that would explain it: NaN rates within 0.4 points of train for every column, log `klausul_pelepasan` vs log `nilai_pasar` correlation 0.990 (test) vs 0.991 (train), log ratio 0.586 ± 0.187 vs 0.584 ± 0.183, and max KS 0.025. Possible causes, none confirmed: the public subset is not a random 30%, the row-level errors on test are heavier-tailed than in train, or the test targets relate to the features slightly differently (invisible without labels). The final choice stays with CV (no selection from the public score). By CV the third pick is round 2 submission 1 (0.40470), reproducible from commit `5523bec`, which hedges the case where the round 3 gain does not hold on the private split.

Side finding during this check: 77 training rows with a zero `nilai_pasar` or `gaji` (log 0 is far outside the usual 11 to 17) got worse with chained imputation (OOF seed 0: 0.45 to 0.67), because a zero is used as an observed predictor. Test has 29 such rows. Treating a zero money value as missing is an untested round 4 idea.

## Round 4

Same 15 folds as rounds 1 to 3. A change is real only when the paired difference exceeds 2 SE. Reference: `r3_pt` (0.38811, round 3 submission 1 features, configuration `PAT` in `exp_reg.py`). Runs are grouped as `r4_*`.

### R4 error analysis (OOF of `r3_pt`, all three seeds, RMSE 0.38815)

- **Tail:** the errors are not heavy-tailed. Residual kurtosis 0.54, |residual| 99th percentile 1.02, 99.9th 1.58. The worst 1% of rows (130) hold 10.8% of the squared error.
- **Per-fold stability of the round 3 gains** (from the logged folds): the two large steps improve every one of the 15 folds (chain imputation -0.0083, range -0.0112 to -0.0062; per-pattern imputation -0.0041, range -0.0057 to -0.0019), and the total gain over round 2 (-0.0166) ranges from -0.0188 to -0.0122 with no fold worse. The smaller steps are worse in 1 to 4 folds but have the same mean in each of the three repeats. No round 3 feature is fold-fragile.
- **Train-test similarity:** nearest-neighbour distances on the standardized attributes are the same from test rows to an 80% training sample as from a held-out 20% of train (median 2.543 vs 2.537, 1st percentile 1.790 vs 1.782, no row closer than 1). Test rows are like validation rows, so random K-fold is a fair proxy, and the small public gain of round 3 is not explained by near-duplicates inside train.
- **Floor:** every skill attribute is an integer, only `level_liga` and `klausul_pelepasan` are jittered. Within each of the 12 positions (rows with every column observed), our OOF RMSE is at or below the in-sample OLS fit on all numeric columns and three squares (dof-adjusted): for example `Bek Tengah` 0.357 vs 0.376, `Kiper` 0.418 vs 0.430, `Penyerang Tengah` 0.359 vs 0.377. The complete rows (10,153 rows, RMSE 0.376, 74% of the squared error) are at the linear floor, so a gain has to come from the weak segments.
- **Weak segments** (RMSE, bias = mean prediction minus target, share of squared error): zero market value or wage 77 rows (0.725, -0.02, 2.1%), NaN `level_liga` 61 (0.712, 1.6%; 61 of the 77 zero-money rows have no league level, so these are players without a club), both money columns missing 128 (0.625, **+0.163**, 2.6%), NaN position outfield 503 (0.521, -0.04, 7.0%), goalkeepers 1,460 (0.438, 14.5%), goalkeepers with a NaN GK attribute 51 (0.683, 1.2%), target 85 and above 65 (0.599, -0.26, 1.2%), reputation 3 to 5 322 (0.501, 4.2%).
- **Potential vs age:** from age 29 the target equals `potensi` in about 37% of rows, with mean difference near 0 and standard deviation 0.8. `potensi` is a noisy copy of the rating for older players; an age-specific potential slope was already rejected in round 1.

### R4 cycle 1: zero money as missing

Hypothesis: the 77 rows with a zero `nilai_pasar` or `gaji` are players without a club (61 of them have no `level_liga`, all 77 miss `klausul_pelepasan`). log1p(0) = 0 sits 11 to 17 units below every real value, so these rows are extreme leverage points for every money term, and with per-pattern imputation a zero market value is used as a predictor of the missing release clause. `money_zero_nan=True` turns a zero into NaN before the log: the value is imputed, a NaN indicator is added (a zero wage gets its own indicator, since `gaji` has no other NaN), and `gaji` stays an imputation predictor with the median for its zero rows.

| Run | CV | paired vs `r3_pt` | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| zero money as missing (`Z0`) | **0.38184** | -0.00627 ± 0.00087 * | 0.0065 | -0.0181 | real. Every one of the 15 folds improves (-0.0100 to -0.0023), repeat means -0.0069 / -0.0062 / -0.0057. New reference `r4_zero` |

Where the gain comes from (OOF, mean of three seeds, squared-error change per row): the zero rows go from 0.725 to 0.516 and the rows with NaN `level_liga` from 0.712 to 0.537, but they give only a third of the MSE gain (-0.00155 of -0.00482). The other two thirds come from rows without a zero: the 798 rows that miss only the release clause go from 0.380 to 0.350, rows with both money columns observed from 0.376 to 0.372, NaN position rows from 0.521 to 0.507. The 66 zero-value rows all miss the release clause, so their imputed clause was extrapolated from log value 0 and they dominated the imputed-clause slopes that the other clause-missing rows use. A row bootstrap gives a standard deviation of 0.00085 for the RMSE gain (0.0024 at the 1,657 rows of the public split). Test has 29 such rows (0.53% vs 0.60% in train), so the fix applies there in the same way.

### R4 cycle 2: weak segments on the new base (paired vs `r4_zero`)

Offline screens first (seed 0 folds, no CV run):

- **NaN position (503 rows):** with the 9 group predictions of each row held fixed, the current classifier gives RMSE 0.5254. Adding the 66 products of 12 position-defining attributes gives 0.5239 (C 1) and 0.5252 (C 0.5), a quartile thermometer of every input 0.5377. The best variant moves the total RMSE by about 0.0001, while the oracle (true best group) would give 0.302. The classifier is at its plateau; the direction is closed without a CV run.
- **Goalkeepers with a NaN GK attribute (51 rows):** hiding `kiper_posisi` or `kiper_refleks` on 300 complete goalkeepers, the per-pattern imputation misses by 2.66 points (the column's spread among keepers is 8.2). With a weight near 0.2 per GK attribute in the keeper rating, that alone explains the 0.68 RMSE of the segment. Closed.
- **Leverage and sentinels:** no other money value sits far from the rest (log wage minimum 6.2 is a wage floor of about 500, no |z| > 4). Age 25 has a spike (1,433 rows vs 527 at 24) but its RMSE (0.384) and bias (0.00) are normal. Imputed values outside the training range: 1 market value and 3 league levels, so clipping would change nothing.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| own intercept for rows missing both money columns (bias +0.13) | 0.38163 | -0.00021 ± 0.00026 | 0.0065 | -0.0182 | noise |
| L2 1e-5 instead of L1 (submission 2 family) | 0.38261 | +0.00077 ± 0.00029 - | 0.0063 | -0.0196 | worse, kept as the penalty hedge |
| re-check on `Z0`: imputed money gets its own thermometer weights | 0.38234 | +0.00050 ± 0.00023 - | 0.0066 | -0.0192 | worse |
| re-check on `Z0`: thermometer 20 bins | 0.38146 | -0.00038 ± 0.00050 | 0.0067 | -0.0191 | noise, larger fold spread |
| L1 2e-4 | 0.38182 | -0.00002 ± 0.00020 | 0.0066 | -0.0172 | noise |
| extra thermometer edges at the 1st and 3rd percentiles (predictions at or below 50: bias +0.11) | 0.38183 | -0.00001 ± 0.00019 | 0.0066 | -0.0187 | noise |
| **age slope varies with the potential and reactions level** (`thermo_x`: thermometer bits of `potensi` and `reaksi` x scaled `usia`) | **0.38001** | -0.00183 ± 0.00048 * | 0.0061 | -0.0191 | real. 14 of 15 folds better, repeat means -0.0015 / -0.0019 / -0.0021. New reference `r4_z_tx` (`TX`) |

Hypothesis behind `thermo_x`: among rows predicted above 78 (566 rows, RMSE 0.55 to 0.59 against 0.37 elsewhere) the residual correlates with age (-0.20), reactions (-0.17) and potential (-0.13), so older strong players were under-predicted. Below 78 no column correlates with the residual above 0.01. The rating gap between potential and current rating shrinks with age, and how fast it shrinks depends on the level, so the age slope should vary with the level (a varying-coefficient term, Hastie and Tibshirani, "Varying-coefficient models", JRSS-B 1993). The thermometer bits of `potensi` and `reaksi` give that slope one step per quantile, and the L1 on the thermometer block keeps the steps sparse.

### R4 cycle 3: more varying-coefficient pairs (paired vs `r4_z_tx`)

Each run adds `thermo_x` pairs (a, b) to `TX`: the thermometer bits of a multiply the scaled column b.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| + age bits x potensi, age bits x reaksi (the potential and reactions slopes vary with age) | 0.37946 | -0.00055 ± 0.00029 * | 0.0061 | -0.0204 | real |
| + potensi bits x reaksi, reaksi bits x potensi | 0.37947 | -0.00054 ± 0.00041 * | 0.0058 | -0.0199 | real |
| + potensi bits x reputation, reaksi bits x reputation (the reputation bonus depends on the level) | 0.38058 | +0.00057 ± 0.00022 - | 0.0062 | -0.0201 | worse: reputation one-hots already carry the bonus |
| + market value bits x age, wage bits x age (the age slope varies with the money level) | 0.37915 | -0.00086 ± 0.00031 * | 0.0060 | -0.0202 | real |
| all three real extensions together (`TXA`, 8 pairs) | **0.37791** | -0.00210 ± 0.00071 * | 0.0058 | -0.0221 | real, the gains add up (-0.00123 ± 0.00049 vs the money run alone). New reference `r4_txall` |

Against the round 3 submission features (`r3_pt`), `TXA` is -0.01020 in CV RMSE. The gap grows from -0.0187 to -0.0221 (the training RMSE falls faster than the validation RMSE), so the L1 strength is re-checked on this base below.

### R4 cycle 4: varying-coefficient pairs chosen by a score test (paired vs `r4_txall`)

`thermo_x_k = k` ranks every further (a, b) pair (a one of the 7 thermometer columns, b any numeric column) by the largest single-bit score statistic (r'v)² / v'v of (bit of a) x (scaled b) on the residuals of a light ridge fit of the current matrix, inside the training fold, and adds the k best pairs as whole thermometer blocks.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| `TXA` + 4 score-test pairs (`TK4`) | **0.37716** | -0.00076 ± 0.00039 * | 0.0060 | -0.0236 | real. New reference `r4_txk4` |

On the full training set the 4 pairs are age bits x `akselerasi`, `posisi_mental`, `tendangan_voli`, `penyelesaian`; in the first two seed-0 folds 3 of the 4 are the same (the fourth is `kecepatan_sprint` in fold 1). The weight of pace and finishing in the rating changes with age, which a single slope per position cannot express.

### R4 cycle 5: penalty and pair count on `TK4`

Paired vs `r4_txk4` (TK4, L1 1e-4):

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| 8 score-test pairs instead of 4 | 0.37747 | +0.00031 ± 0.00027 - | 0.0062 | -0.0249 | worse, larger gap |
| L1 2e-4 | **0.37678** | -0.00037 ± 0.00031 * | 0.0060 | -0.0216 | real, and the gap shrinks. New reference `r4_k4_l1_2e-4` |
| 3x L1 on the thermometer and varying-coefficient block | 0.37685 | -0.00031 ± 0.00009 * | 0.0060 | -0.0230 | real at L1 1e-4, but +0.00006 ± 0.00023 vs L1 2e-4: the same extra shrinkage |
| L2 1e-5 (submission 2 family) | 0.37926 | +0.00211 ± 0.00046 - | 0.0059 | -0.0271 | worse, the penalty hedge |
| + age bits x market value and x wage | 0.37720 | +0.00005 ± 0.00106 | 0.0059 | -0.0271 | noise with a very wide fold spread, larger gap |
| L1 5e-5 | 0.37780 | +0.00065 ± 0.00021 - | 0.0060 | -0.0251 | worse |

Paired vs `r4_k4_l1_2e-4`:

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| L1 3e-4 | 0.37713 | +0.00034 ± 0.00025 - | 0.0060 | -0.0203 | worse: 2e-4 is the optimum |
| L2 3e-5 | 0.37935 | +0.00257 ± 0.00069 - | 0.0059 | -0.0270 | worse, equal to L2 1e-5 |
| 6 score-test pairs at L1 2e-4 | 0.37688 | +0.00010 ± 0.00010 | 0.0060 | -0.0220 | noise: the stronger L1 does not carry more pairs |

### R4 cycle 6: re-checks and ablations on the final base (paired vs `r4_k4_l1_2e-4`)

The public split rewarded the round 3 gain far less than CV, so two round 3 features are ablated here: if a feature's gain were fragile, removing it on the new base would cost nothing.

| Run | CV | paired | std | gap | Decision |
| --- | --- | --- | --- | --- | --- |
| own intercept for rows missing both money columns | 0.37642 | -0.00037 ± 0.00040 | 0.0060 | -0.0217 | noise (11 of 15 folds better, just under 2 SE), not adopted |
| ablation: no thermometer edges at the 97th and 99th percentiles | 0.37756 | +0.00077 ± 0.00068 - | 0.0062 | -0.0204 | worse: the top edges still carry their round 3 gain |
| ablation: position classifier without money and level inputs | 0.37753 | +0.00075 ± 0.00030 - | 0.0060 | -0.0216 | worse: the round 3 classifier change is not fragile either |
| L2 1e-4 | 0.38057 | +0.00378 ± 0.00062 - | 0.0059 | -0.0268 | worse than L2 1e-5 (0.37926): 1e-5 stays the L2 hedge |

## Round 4 plateau check (regression)

After `r4_k4_l1_2e-4`, 11 runs in a row give no paired gain above 2 SE: 3x L1 on the thermometer block, age bits x money, L1 3e-4, L1 5e-5, L2 1e-5 / 3e-5 / 1e-4, 6 score-test pairs, the both-missing intercept, and the two ablations. Every direction of the round 4 brief was tried: zero money as missing (the largest gain of the round), the stability of the round 3 gains (every fold improves on the large steps; the two ablations show the smaller steps still hold), rows missing both money columns (an intercept, noise twice), NaN positions (classifier screen, closed), the top end (varying coefficients, real), and goalkeepers (imputation screen, closed). The ideas from the error analysis (leverage points, varying slopes for older strong players, a score-test search over further varying-coefficient pairs, bottom thermometer edges, age spike) were tried too. Regression is at its plateau.

## Round 4 final choice

Converged runs (`r4_final`, n_iter 60000, tol 1e-9) give the same CV as the tol 1e-7 runs. On the full training set GD stops on tolerance after 28,356 (L1) and 11,379 (L2) of 60,000 iterations. L1 sets 158 of the 724 weights to zero; the L2 model matches the normal equation within 7.1e-5 on test predictions. The four score-test pairs on the full training set are age bits x `akselerasi`, `posisi_mental`, `tendangan_voli`, `penyelesaian`. Shift: max KS over the 724 matrix columns 0.030 (`thr_potensi_5*usia`). Zero-money rows 0.60% (train) vs 0.53% (test); rows missing both market value and release clause after the zero-to-NaN step 1.51% vs 1.61%, closer than before the change (0.99% vs 1.25%), because 66 zero-value rows join that group in both sets. Test prediction mean 65.84 (train target 65.73); the [47, 91] clip binds on 2 and 3 test rows.

| Submission | Configuration | CV RMSE | std | gap | vs round 3 (paired) | Reason |
| --- | --- | --- | --- | --- | --- | --- |
| `regression_1.csv` | round 3 features + zero money as missing + 8 varying-coefficient pairs + 4 score-test pairs (`TK4`), GD + L1 2e-4, n_iter 60000, tol 1e-9 | **0.37678** | 0.0060 | -0.0216 | -0.01132 ± 0.00086 vs sub 1 (all 15 folds better) | best CV |
| `regression_2.csv` | same features, GD + L2 1e-5 | 0.37927 | 0.0059 | -0.0271 | -0.00985 ± 0.00116 vs sub 2 | penalty hedge, keeps every weight. 0.00248 ± 0.00073 behind submission 1 |

Both CSVs change and need to be uploaded again. RMSE_norm ≈ 1 - 0.377 / 6.9676 ≈ 0.946. By CV the third final pick is round 3 submission 1 (0.38811), already uploaded.

## Round 5 (K-04)

Same 15 folds as rounds 1 to 4. A change is real only when the paired difference exceeds 2 SE. Reference: `r4_k4_l1_2e-4` (0.37678, round 4 submission 1). Runs are grouped as `r5_*`. New code: `src/kaggle/svm.py` (SVR), `src/kaggle/knn.py` (KNN regression, CART regression tree), `LinearRegressionGD(round_sigma=...)` and `rounded_mean` in `src/kaggle/models.py`, analyses `src/kaggle/eda5_*.py` (output in `output/eda/r5_*`).

### R5 EDA

- **Reproduction:** `eda5_oof.py` re-runs `r4_k4_l1_2e-4` and gets 0.37678 exactly (`output/eda/oof_r4_reg.npz`).
- **Noise** (`r5_noise.txt`): only `level_liga` (jittered within 0.08 of 1 to 4) and `klausul_pelepasan` are non-integer. `potensi` is below the target in 1,308 rows (10%), although potential never falls below the current rating in the source game data: `potensi` carries added noise. Market value and wage are almost never multiples of 1,000 (0.7% and 1.3%), so the money columns carry multiplicative noise too; the release clause / market value ratio spreads from 1.33 to 2.39 (5% to 95%). Six attributes have test values one point outside the training range (for example `umpan_pendek` 93 vs 91), harmless for a linear model.
- **Near-duplicates and shift** (`r5_neighbors.txt`): validation-to-train-fold and test-to-80%-train nearest-neighbour distances match (median 2.781 vs 2.764). The closest pairs still differ by 1.05 rating points on average, so there are no near-copies to exploit. Distance-weighted KNN on the standardized numeric columns: RMSE 2.36 (k=1), 1.63 (5), 1.57 (15), 1.71 (50).
- **Error analysis of `r4_k4_l1_2e-4`** (`r5_errors.txt`): goalkeepers (RMSE 0.425, 14% of the squared error), missing position (0.492), money missing (0.422, 27%), targets of 80 and above (0.482). Unlike classification there is **no local structure** in the residuals (correlation with the mean residual of the nearest rows -0.01 at every k and distance), so an RBF kernel term has nothing to add. There is **rounding structure** instead: the target is an integer, and the mean residual depends on the fractional part of the prediction, from -0.12 at fractions 0.2 to 0.3 to +0.14 at 0.6 to 0.7. The prediction should be pulled towards the nearest integer, but only partly: hard rounding is worse (0.4224 vs 0.3751 OOF).

- **Pairwise interactions left** (`eda5_interactions.py`): the 4 x 4 quartile grids of every pair explain residual variance at the chance level (median 0.97x, 99th percentile 2.69x, strongest 3.4x). Together with the absent local structure, the latent part of the model is at its plateau; the rounding is the structure left.

### R5 cycle 1: rounded-mean prediction

If the rating is a rounded latent value, y = round(f) with f ~ N(Xw + b, sigma^2), the prediction with the smallest expected squared error is E[round(f)] = sum_k k P(k - 1/2 <= f < k + 1/2) (rounded / grouped data model, Heitjan, Statistical Science 1989). This is a fixed function of the linear prediction with one hyperparameter sigma; nothing else is learned, so applying it to the out-of-fold predictions gives exactly the CV of the model with this prediction rule (confirmed by the full runs below). sigma -> 0 is hard rounding, sigma -> infinity the plain prediction.

| Run | CV | paired vs `r4_k4_l1_2e-4` | gap | Decision |
| --- | --- | --- | --- | --- |
| sigma 0.15 / 0.2 / 0.25 / 0.3 / 0.4 (OOF) | 0.36946 / 0.36578 / 0.36656 / 0.36948 / 0.37460 | -0.0073 / -0.0110 / -0.0102 / -0.0073 / -0.0022 | | optimum near 0.2, every fold better |
| **sigma 0.22, L1 2e-4** (`r5_link_s0.22`, full run) | **0.36568** | **-0.01111 ± 0.00077** (15 of 15 folds better) | -0.0264 | real. sigma 0.2 full run 0.36578 |
| offset of the rounding grid ±0.02 / ±0.04 (OOF) | 0.3663 / 0.3684 | worse | | the grid is centred |
| logistic latent noise s 0.12 / Laplace b 0.18 (OOF) | 0.36572 / 0.36591 | +0.00004 / +0.00023 vs sigma 0.22 | | Gaussian is as good as logistic, better than Laplace |
| sigma grows with the distance of the prediction from 66 | 0.36554 | -0.00014 ± 0.00008 vs sigma 0.22 | | small |
| **own sigma for goalkeepers and rows without a position** (0.21 / 0.26, OOF grid 0.20 to 0.22 x 0.24 to 0.28) | **0.36527** | **-0.00041 ± 0.00014** vs sigma 0.22 (14 of 15 folds better) | | real: the two segments with the least precise latent prediction get a wider latent distribution. Own sigma for every row with a NaN (0.2 / 0.25) is noise (-0.0000) |

Penalty with the rounded-mean prediction (sigma 0.22, paired vs `r5_link_s0.22`): L1 1e-4 0.36645 (+0.00077 ± 0.00041, worse), L1 3e-4 0.36579 (+0.00011 ± 0.00034, noise), L2 1e-5 0.36920 (+0.00353 ± 0.00087, the L2 hedge).

### R5 cycle 2: other reference regressors

- **epsilon-SVR** (SMO, LIBSVM's 2l-variable form): on fold 0, a linear-kernel SVR on the round 4 feature map (C 0.1, epsilon 0.3) gives RMSE 0.404 against 0.379 for Linear Regression, after 1.26 million SMO iterations (374 s). The epsilon-insensitive loss is an absolute loss, less efficient than squared loss when the errors are Gaussian-like (kurtosis 0.54), and the residuals have no local structure for an RBF block to use. Not pursued further.
- **KNN regression** [21] (distance-weighted, on the 45 standardized numeric columns of the round 4 matrix): k = 10 RMSE 1.43339, k = 20 1.44493; with |correlation| feature weights learned on the training fold 1.20005 and 1.21396. Learned weights help a lot, but a local average cannot reproduce a weighted sum of 30 attributes.
- **CART regression tree** [23], [24] (variance reduction, same columns): depth 10 / leaf 10 RMSE 1.03856, depth 14 / leaf 5 1.06639. A tree approximates the linear rating formula with steps, so it stays about 0.67 RMSE behind.

Linear Regression with the rounded-mean prediction stays the regression model. SVR, KNN regression, and the tree are reported for the K-04 comparison.

### R5 final runs (exact submission pipeline, n_iter 60000, tol 1e-9; `python -m src.kaggle.exp5 final regression_1 regression_2`)

| Run | CV | std | gap | paired | Decision |
| --- | --- | --- | --- | --- | --- |
| `r5_final_regression_1`: round 4 features, GD + L1 2e-4, rounded mean sigma 0.21 / 0.26 (goalkeepers and missing position) | **0.36527** | 0.0067 | -0.0265 | -0.01152 ± 0.00076 vs `r4_k4_l1_2e-4` (15 of 15 folds better); -0.00041 ± 0.00014 vs `r5_link_s0.22` | submission 1 |
| `r5_final_regression_2`: same with GD + L2 1e-5 | 0.36880 | 0.0064 | -0.0332 | -0.01047 ± 0.00075 vs round 4 submission 2 (`r4_final_reg_2`); +0.00353 ± 0.00088 vs submission 1 | submission 2, the penalty hedge |

The OOF estimate of the segment-sigma link (0.36527) is reproduced exactly by the full run, as expected for a fixed prediction rule.

### R5 plateau check (paired vs `r5_final_regression_1`)

| Run | CV | paired |
| --- | --- | --- |
| L2 1e-5 (`r5_final_regression_2`) | 0.36880 | +0.00353 ± 0.00088 |
| L1 3e-4 | 0.36538 | +0.00012 ± 0.00034 |
| L1 1.5e-4 | 0.36552 | +0.00025 ± 0.00019 |
| 6 score-test varying-coefficient pairs | 0.36543 | +0.00016 ± 0.00013 |
| own intercept for rows missing both money columns | 0.36500 | -0.00027 ± 0.00044 (10 of 15 folds better, below 2 SE, as in round 4) |
| thermometer 20 bins | 0.36538 | +0.00011 ± 0.00051 |
| KNN regression k 10 / 20, plain and correlation-weighted (4 runs) | 1.200 to 1.445 | +0.83 to +1.08 |
| CART regression tree depth 10 / 14 (2 runs) | 1.039 / 1.066 | +0.67 / +0.70 |

Twelve runs in a row after the best give no paired gain above 2 SE, and every direction of the round 5 brief was tried: the deep EDA (noise, near-duplicates, shift, local and pairwise structure in the residuals), SVR, KNN regression with learned weights, a regression tree, and the integer structure of the target, which gave the gain of the round. Regression is at its plateau.

## Round 5 final choice (regression)

| Submission | Configuration | CV RMSE | vs round 4 (paired) |
| --- | --- | --- | --- |
| `regression_1.csv` | round 4 submission 1 features and GD + L1 2e-4, prediction E[round(f)], f ~ N(Xw + b, sigma^2), sigma 0.21 (0.26 for goalkeepers and rows without a position) | **0.36527** | -0.01152 ± 0.00076 vs submission 1 |
| `regression_2.csv` | same with GD + L2 1e-5 | 0.36880 | -0.01047 ± 0.00075 vs submission 2 |

RMSE_norm ≈ 1 - 0.3653 / 6.9676 ≈ 0.948. By CV the third final pick is round 4 submission 1 (0.37678), already uploaded.

Public leaderboard after upload (30% of test, about 1,657 rows; recorded 2026-11-28): submission 1 **0.35738**, submission 2 0.35946. The order matches CV (-0.00208 public, -0.00353 CV). Against the best earlier public score (round 3 submission 1, 0.39733) the gain is 0.040, larger than the 0.023 expected from CV (0.38811 → 0.36527); the public split is a small sample and in rounds 3 and 4 it sat above CV, now below. The choice stays CV-based: both round 5 files plus round 4 submission 1.

### R5b (after the upload): own rounding sigma per position group (OOF, 2026-11-28)

The two-segment sigma is generalized to one sigma per position group (9 groups + missing). To avoid choosing and scoring on the same predictions, sigma is chosen on the OOF of one seed and scored on the other two (10 folds): chosen on seed 0 → -0.00025 ± 0.00018 (7 of 10 folds better), on seed 1 → -0.00023 ± 0.00022, on seed 2 → -0.00023 ± 0.00014, all paired vs the submitted two-segment rule. The chosen values are stable (goalkeepers 0.27, missing position 0.29, defensive midfielders and wingers 0.25, the rest 0.19 to 0.21). The effect is real but tiny (about 0.00001 in the combined bonus score) for 10 extra hyperparameters, so it is recorded and not adopted on its own; it would go in only together with another change that forces new regression files.

### R5b cycle 2: the integer support restricted by `potensi` (from the visual EDA)

`eda5_visual.py` (`r5v_reg_potential_money.png`, hexbin of `potensi - target` by age with 10/50/90% lines) shows a hard structure: the rating is at most `potensi + 1` in 99.915% of the training rows (11 exceptions), and from age 29 it is within one point of `potensi` (age 29: 95.9%, 30: 98.1%, 31 to 38: 99.2 to 100%). `potensi` carries a ±1 jitter, but the true potential of a player at the end of his growth equals his rating. The rounded-mean prediction therefore keeps only the integers inside that range at full probability; integers outside keep a share eps (so the rare exceptions do not get a hard zero). Nothing is learned from the data (the bounds come from the row's own `potensi` and `usia`), and the age threshold and eps are chosen by CV. On the OOF latent predictions (exact CV for a fixed prediction rule), paired vs `r5_final_regression_1` (two-segment sigma, 0.36527):

| Variant | CV | paired |
| --- | --- | --- |
| upper bound only (<= potensi + 1, eps 0.01) | 0.36078 | -0.00449 ± 0.00060 (15/15 folds) |
| + within potensi ± 1 from age 29, eps 0.03 | 0.35773 | -0.00754 ± 0.00075 |
| same, with the gap distribution inside the range as a prior (fold-internal) | 0.35826 | worse than the plain support |
| grid age 28 / 29 / 30 x eps 0.03 / 0.06 / 0.1 x sigma (0.21 to 0.30) | best age 29, eps 0.06, sigma 0.21 / 0.26 | flat optimum |
| **chosen: age 29, eps 0.06, sigma 0.21 / 0.26** (exact pipeline `r5_final_regression_1`, logged again under the same name) | **0.35770** | **-0.00757 ± 0.00072 (15 of 15 folds); -0.01908 vs round 4 submission 1** |

Plateau check after it (paired vs the new `r5_final_regression_1`): sigma 0.20 / 0.26 +0.00006, sigma 0.22 / 0.28 +0.00004, sigma 0.21 / 0.30 -0.00003 ± 0.00012, eps 0.045 -0.00001, lower bound potensi - 2 for ages 27 and 28 +0.00227, potensi - 3 for ages 26 to 28 +0.00417, gap prior inside the range +0.00035, separate eps 0.02 above / 0.06 below -0.00006 ± 0.00008, eps 0.1 above +0.00015, and the L2 hedge (below): ten runs without a gain above 2 SE. Regression is at its plateau. The Q-Q plot of the residuals (`r5v_reg_residuals.png`) is S-shaped with plateaus at ±1: the remaining error is mostly a choice between neighbouring integers.

Public leaderboard of `regression_1.csv` with the `potensi` support (uploaded 2026-11-29): **0.35256**, -0.00482 vs the file without the support (0.35738); CV expected -0.00757. Recorded only.

## Round 5g (user, 2026-11-29): market-weighted regression

Idea and code by the user (`src/kaggle/audit_reg_market.py`, `submit_reg_market.py`). The market value and the release clause are almost a function of the rating, age, potential gap, and position, so they carry the rating. For each player, seven integer candidates around the rounded latent prediction get the prior of the final model (rounded mean, sigma 0.21 / 0.26, `potensi` support, eps 0.06). Each candidate is then weighted by a price likelihood: the 100 nearest training players in (age, rating, potential gap, position group) space, each neighbour's log price shifted to the candidate rating (slope 0.14 below 72, 0.24 from 72), and a Gaussian kernel on the player's own log market value (bandwidth 0.04) and log release clause (0.18, power 0.15, or 0.3 without a market value). The prediction is the posterior mean of the candidates. Under the team assumption Q-11 (`CONSTRAINT.md` section 6), this prior x likelihood is one model, not an ensemble.

- CV (same 15 folds, `python -m src.kaggle.audit_reg_market`): **0.30461**, 15 of 15 folds better than `r5_final_regression_1` (0.35770). About 15 constants were chosen by the user on these same folds, so the number is optimistic.
- The neighbour search uses SciPy's `cKDTree` (user decision 2026-11-29: SciPy counts as a mathematics library under the spec). A NumPy brute-force search was tried and reverted; it gave 0.30470 because of tie-breaking at the 100th neighbour.
- Public leaderboard (`output/submissions/regression_market_experimental.csv`, uploaded by the user): **0.29583**, sha256 `053d7985…`. The notebook and `python -m src.kaggle.submit_reg_market` reproduce it byte for byte with one BLAS thread (`threadpool_limits(1)`); with several threads the predictions move by up to 0.0036.

## 2026-12-02 — market valuation with uncertain observed age and potential

The submitted market-neighbour model scored 0.29583 publicly. The new public target is RMSE below 0.28564. On seed 0, tightening the neighbourhood reduced mean fold RMSE from 0.30469 to 0.29787. A smooth curve used to align neighbouring prices and an interval-loss latent regression did not improve that result.

The selected change replaces the market-value likelihood with a regularized log-price model conditional on candidate rating, position, age and potential gap. Nine age/potential combinations per player capture uncertainty of +/-1. An iterative fit weights the combinations by the observed market price. The output combines this likelihood (power 1.5) with the previous latent prior, potential support and release-clause likelihood. Nonpositive or missing market values contribute a factor of one. All price fits and clause neighbours use fold training players only.

| Mean fold RMSE | Seed 0 (selection) | Seed 1 (configuration fixed) | Seed 2 (configuration fixed) | All folds |
|---|---:|---:|---:|---:|
| Submitted reference | 0.30469 | 0.30405 | 0.30508 | 0.30461 |
| Uncertain age and potential | 0.27519 | 0.27421 | 0.27402 | **0.27448** |

Improved on 15/15 paired folds. Pooled RMSE among 10,951 players with positive prices fell from 0.27321 to 0.23268. The remaining 1,932 players scored 0.44284 in both models. All three seeds resplit the same dataset. Public score for the candidate is unverified.

Replay the paired comparison with `python -m src.kaggle.submit_reg_tiers` and fit the final CSV with `python -m src.kaggle.submit_reg_tiers --export`. The experiment notebook also contains the standalone export in section 12. The CSV is `output/submissions/regression_market_tiers.csv`.

## Round 6 (2026-12-03): uncertainty-aware prior, position mixture, league- and wage-matched release clause, tier ridge

Same 15 folds; a change counts only when its paired gain over the 15 folds is larger than two standard errors, measured against the reference of its time. Reference at the start: the uploaded tiers model (`submit_reg_tiers.predict`, CV 0.27448, public 0.27988). Code: `src/kaggle/exp6_reg.py` caches the components of every fold (candidates, latent prior, clause likelihood, tier likelihood; `output/eda/oof_r6_reg.npz`), so a new factor only costs its own computation; `src/kaggle/final_reg.py` (`FinalRegressor`: fit, predict, save, load) is the final model, used by `python -m src.kaggle.submit_final reg` and the final notebook. `FinalRegressor` reproduces the cached fold 0 RMSE exactly (0.279318).

### R6 analysis

- The latent Linear Regression is at its noise floor: per-position OLS on the raw attributes is worse everywhere, and its residual (0.36 for outfield players) matches a Gaussian latent spread of about 0.21 plus the rounding of the true rating.
- The latent residual is much larger where an informative column is missing: no market value 0.435 (against 0.349), no league level 0.600, goalkeeper without `kiper_posisi` 0.711, no position 0.495. The prior used one spread for all of them.
- From age 31 `potensi - target` is -1, 0, or +1 with shares 0.31 / 0.37 / 0.31: a uniform jitter of one step (this is what the `potensi` support assumes).
- Price residual at the true rating (best of the nine age / potential combinations): median |r| 0.0076, 99% below 0.10; the largest spread is at age 34 and over. Wider price noise for old players was worse (below).
- Error before round 6 by segment: players without a position but with a market value had RMSE 0.450 against 0.218 with a known position, because the price model priced them in a mixed group "?".

### R6 runs that passed (each paired against the reference of its time)

| Step | Run | Change | CV | gain ± 2 SE | folds better |
| --- | --- | --- | --- | --- | --- |
| 1 | `r6_sigma_rows_a0.3` | latent spread 30% wider without a market value | 0.27367 | +0.00081 ± 0.00030 | 15/15 |
| 2 | `r6_pos_mix_drop0.0` | rows without a position: tier likelihood mixed over the four price groups by P(group \| attributes) (from-scratch softmax regression, accuracy 0.93) | 0.26869 | +0.00498 ± 0.00105 | 15/15 |
| 3 | `r6_sigma_base_s00.235_sgk0.32_sna0.36_a0.25` | spreads re-tuned next to the price likelihood: outfield 0.235, goalkeeper 0.32, no position 0.36, x1.25 without a market value (grid of 16) | 0.26756 | +0.00113 ± 0.00038 | 15/15 |
| 4 | `r6_clause_league_league4.0_bw0.045` | release-clause neighbours share the league level; bandwidth 0.18 -> 0.04 | 0.26666 | +0.00088 ± 0.00025 | 15/15 |
| 5 | `r6_clause_wage_ws12.0` | neighbours also match the log wage (x10). Interpretation (the data has no club column): league and wage level point to the club, and players of one club share its clause / value ratio | 0.26612 | +0.00056 ± 0.00024 | 13/15 |
| 6 | `r6_powers_cn0.5` | clause likelihood power 0.3 -> 0.5 without a market value | 0.26587 | +0.00025 ± 0.00013 | 13/15 |
| 7 | `r6_tiers_kw_ridge0.2` | tier price model ridge 0.45 -> 0.2 | 0.26190 | +0.00398 ± 0.00073 | 15/15 |
| 8 | `r6_tiers_kw_ridge0.1` | ridge 0.1 (paired vs ridge 0.2: better in every fold) | 0.26031 | +0.00556 ± 0.00067 vs step 6 | 15/15 |
| 9 | `r6_tiers_kw_ridge0.05` | ridge 0.05 (vs ridge 0.1: +0.00032 ± 0.00028, 11/15); ridge 0.02 gives the same 0.25999 | 0.25999 | +0.00588 ± 0.00071 vs step 6 | 15/15 |
| 10 | `r6_tiers_kw_fl0.007` | floor of the market-value likelihood 0.014 -> 0.007 | 0.25945 | +0.00028 ± 0.00020 | 12/15 |

The `tiers_kw` runs before 06:00 kept the clause power 0.3 of step 5 for rows without a market value instead of the 0.5 of step 6, so steps 7 to 9 understate the model with both changes; the cached reference with ridge 0.05 and power 0.5 is 0.25973 (`python -m src.kaggle.exp6_reg cache`), and step 10 is paired against it.

### R6 runs that did not pass

| Run | Idea | gain ± 2 SE |
| --- | --- | --- |
| `r6_age_uniform`, `r6_age_wide`, `r6_tiers_kw_a00.1`, `a00.15` | age-offset prior of the tier model uniform / wider / narrower than (0.2, 0.6, 0.2) | -0.0010, -0.0004, -0.0020, -0.0005 |
| `r6_clause_tiers` | tier log-price model on the release clause for rows without a market value | -0.0011 |
| `r6_old_sigma_*` | wider price noise from age 32 / 34 | -0.0006 to -0.0031 |
| `r6_fine_groups_scheme1.0` / `2.0` | 12 price groups / wide-mid-striker split | -0.0028 / +0.00001 |
| `r6_powers_tp1.25` / `tp1.75`, `cv0.0` / `cv0.3`, `cn1.0`, `cn0.7` | other likelihood powers | none above 2 SE |
| `r6_support_*` | `potensi` support age 28 / 30, eps 0.03 / 0.12 | all worse or equal |
| `r6_group_sigma_*` | own latent spread per outfield price group | all worse |
| `r6_wage_*` | wage likelihood (neighbours by league) | -0.00014 to -0.00045 |
| `r6_clause_cfg_*` | 40 / 200 neighbours, floor 0.01, distance scale 2 | +0.00001 / +0.00001 / -0.00012 / -0.00029 |
| `r6_sigma_base_*_a0.4` / `a0.55` | wider spread without a market value on the step 6 model | +0.00003 / -0.00009 |
| `r6_clause_softpos` | soft position coordinates in the clause search for rows without a position | +0.00007 ± 0.00008 |
| `r6_gk_price_sigma_*` | own final price noise for goalkeepers (x1.4 / x0.75), final noise 0.03 | -0.00023 / -0.00012 / -0.00010 |
| `r6_tiers_kw_ridge0.05_ra1.0` / `rg1.0` | full rating x age / rating x potential-gap tables in the price model | -0.0048 / -0.0030 vs ridge 0.05 |
| `r6_tiers_kw_ridge0.05_fs0.03` / `fs0.04` | final price noise 0.03 / 0.04 with ridge 0.05 | +0.00022 ± 0.00031 / worse |
| `r6_powers_tp1.75` / `tp1.25` | market-value likelihood power on the ridge 0.05 model | -0.00046 / -0.00103 |
| `r6_tiers_kw_a00.25` / `a00.15` | age-offset prior on the ridge 0.05 model | -0.00026 / -0.00087 |
| `r6_powers_cn0.4` / `cn0.65` / `cv0.25`, `r6_sigma_base_s00.26_...` | clause powers, 10% wider latent spreads on the final reference | -0.00005 to -0.00056 |
| `r6_wage_noprice_wp0.3` / `wp0.7` | wage likelihood only for players with neither a market value nor a release clause | -0.00002 / -0.00007 |
| `r6_prior_tail_w0.1_k3.0` / `w0.05_k4.0` / `w0.2_k2.0` | heavier-tailed latent prior: (1 - w) N(sigma) + w N(k sigma) | -0.0055 / -0.0046 / -0.0035 |

### Round 6 plateau and final choice (regression)

After step 10, thirteen runs in a row give no paired gain above 2 SE (the last eight rows above, the two wage runs, and the three heavy-tailed priors). Regression is at its plateau and the search stops.

| File | Model | CV RMSE |
| --- | --- | --- |
| `regression_final.csv` | `FinalRegressor` (`src/kaggle/final_reg.py`): round 4 Linear Regression latent rating; prior over seven integers with spreads 0.235 / 0.32 / 0.36 (outfield / goalkeeper / no position), x1.25 without a market value, cut by the `potensi` support; x release-clause likelihood (100 neighbours matched by age, rating, potential gap, position, league x4, log wage x10; bandwidth 0.04; power 0.15, or 0.5 without a market value); x market-value tier likelihood^1.5 (ridge 0.05, floor 0.007, mixed over position groups where the position is missing) | **0.25945** (from 0.27448 at the start of the round: -0.0150) |

Public leaderboard: the step 3 file (CV 0.26756) scored 0.27214 (previous 0.27988). The public score of the final file is recorded in `output/submissions/submitted.json`.

## Round 7 (2026-12-03): no helper models (assistant's answer, CONSTRAINT Q-16)

The course assistants answered that the five from-scratch models of the spec (KNN, DTL, Logistic Regression, Naive Bayes, Linear Regression) are allowed, so SVM is not; an auxiliary model that corrects the residuals of the Linear Regression (HistGradientBoosting) and an auxiliary market-value estimator used to calibrate the rating are not allowed; a from-scratch logistic regression that estimates the probabilities of a missing position as features for the Linear Regression, without the rating target and with the rating from one predict call, is allowed (`docs/CONSTRAINT.md`, Q-16; the last answer came at 18.21, after the safest-reading runs below). The round 6 `FinalRegressor` breaks that rule four times: the market-value tier regression, the release-clause neighbour likelihood, the softmax position classifier (position mixture), and the per-pattern least squares imputation of the money and goalkeeper columns. Round 7 removes all of them, and also the rounded-mean posterior and the `potensi` support layer built on top of the latent regression, and submits one Linear Regression (`FinalLinReg`, `src/kaggle/final_reg.py`).

Pipeline: the round 4 feature map `TK4` (position group x skill attributes, money x age / level / potential, thermometer codes on the key columns, varying coefficients with four score-test pairs, standardized), median imputation with missing indicators, zero money as missing, a missing position as its own level except the fixed goalkeeper rule (mean `kiper_*` > 40 -> Kiper, nothing fitted), and Linear Regression with gradient descent (Nesterov), L1 alpha 2e-4, prediction clipped to 47..91.

The first clean run lost most of the round 4 accuracy, because the imputation models had carried it: with linear imputation and the position classifier round 2 had 0.42266, with linear imputation alone 0.49169, with the median 0.572. The loss can only be won back inside the one regression, so round 7 screened interaction columns on the five folds of the first repeat (paired against the same folds of `r7_lr_clean`, `RegPrep(money_cross_x=...)` added to `src/kaggle/prep.py`):

| Run | Change | CV RMSE | Paired vs `r7_lr_clean` (seed-0 folds) |
| --- | --- | --- | --- |
| `r7_lr_clean` | median imputation, GK rule, no helper models (15 folds) | 0.55529 (std 0.0180) | reference (seed-0 folds 0.55571) |
| `r7_s0_cross` | indicator of a missing money column x every column built from the other money columns | 0.54562 (5 folds) | -0.0101 +/- 0.0056, 5/5 |
| `r7_s0_nanall` | indicator x every column built from a column with NaN (money, `kiper_*`, size, pace): a goalkeeper-specific offset where a `kiper_*` value is the outfield median | 0.52757 (5 folds) | -0.0281 +/- 0.0021, 5/5 |
| `r7_s0_cross_nanall` | both | 0.51988 (5 folds) | -0.0358 +/- 0.0046, 5/5 |
| `r7_s0_cross_nanall_thr` | both, plus the thermometer bits of the filled value (identical folds: those copies duplicate the indicator) | 0.51988 (5 folds) | -0.0358 +/- 0.0046, 5/5 |
| final (`FinalLinReg`) | `r7_s0_cross_nanall_thr`, live 15-fold CV in the notebook | 0.51931 (std 0.0211, train 0.46008; vs round 4 +0.1425 +/- 0.0101, 0 of 15 folds better) | |

References on the same 15 folds: round 4 Linear Regression with the helper imputations 0.37678, round 5 submission 0.35770, round 6 `FinalRegressor` 0.25945 (all no longer allowed); KNN regression k=10 with correlation weights 1.20005 and the CART regression tree (depth 10, leaf 10) 1.03856 (round 5, from scratch), so Linear Regression stays the model.

Public leaderboard (30% of test, recorded only): `r7_lr_clean` 0.51555 (ref 59296466), final 0.46962 (ref 59296948); round 6 0.26354 is no longer a valid model. The rule change costs about 0.21 RMSE on public. Stopped at 17:05 WIB by the time box (the position of the 566 players without one is the largest remaining loss: the classifier that guessed it was worth about 0.07 and has no in-model substitute yet).

### Round 7 restoration (user ruling, 17:45 WIB): round 5b is the final regression

The user ruled that the per-pattern imputation regressions, the softmax position classifier, the rounded-mean output, and the `potensi` support are allowed; only the price / market-value likelihood models of rounds 5g and 6 stay forbidden (CONSTRAINT Q-16). The final regression is therefore the round 5b submission again: `FinalLinReg` (`src/kaggle/final_reg.py`) = `RegPrep(TK4)` (identical to the round 5 `REG_PREP`; the three extra keys there are defaults) + `LinearRegressionGD(l1 2e-4, n_iter 60000, tol 1e-9)` + E[round(f)] with sigma 0.21 (0.26 for goalkeepers and a missing position) and the `potensi` support (age 29, eps 0.06), clipped to 47..91.

| File | CV RMSE (15 folds) | Public | Kaggle ref | sha256 |
| --- | --- | --- | --- | --- |
| `regression_final.csv` (round 5b, `r5_final_regression_1`) | 0.35770 | 0.35256 | 59080264 (2026-11-29) | `9f4aabc5...` |
| round 7 in-model slopes (`r7_s0_cross_nanall`) | 0.51931 | 0.46962 | 59296948 | `5c0819cb...` |
| round 7 median only (`r7_lr_clean`) | 0.55529 | 0.51555 | 59296466 | `15f3f033...` |

The file is reproduced byte for byte with the library's default BLAS thread count (the round 5 `submit.py` set no limit; the 1- and 2-thread checks were stopped before they finished). `submit_final.py reg` and the notebook therefore fit it without a thread limit, and `submitted.json` records `blas_threads: null`.

Notebook re-run 18:01-18:48 WIB (nbconvert, 146 cells, 0 errors): the live 15-fold CV reproduces the logged run exactly (0.35770, std 0.0067; paired vs `r4_k4_l1_2e-4` -0.0191 +/- 0.0010 and vs `r7_lr_clean` -0.1976 +/- 0.0076, 15 of 15 folds), and the written file is identical to the uploaded one (sha256 `9f4aabc5...`). Information-only variants on the same fit were prepared but not uploaded (the upload was blocked by the agent's permission check): round 6 spreads 0.235 / 0.32 / 0.36 with x1.25 without a market value, sigma x1.3 without a market value, and no `potensi` support.

Informational uploads after the restoration (the user asked to use the remaining uploads; none has a CV score, so none can replace the CV-chosen, notebook-reproduced final 59080264):

| Kaggle ref | Variant of the round 5b model | Public RMSE |
| --- | --- | --- |
| 59300756 | rounding spreads 0.235 / 0.32 / 0.36, x1.25 without a market value (the non-price prior of round 6) | 0.35351 |
| 59300759 | rounding sigma x1.3 for rows without a market value | 0.35196 |
| 59300768 | without the `potensi` support | 0.35738 |

The `potensi` support is confirmed on public (0.35256 with it, 0.35738 without); the two spread variants move the public score by less than 0.001, inside its noise.
