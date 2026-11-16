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
