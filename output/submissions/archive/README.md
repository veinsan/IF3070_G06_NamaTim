# Archived Submission Files

Files written by experiment scripts that are now in `src/kaggle/archive/`, and the two earlier uploads of the final classification model. The uploaded ones keep their public scores on Kaggle. The supervised-interval upload (AUC 0.99262) has no local copy.

| File | Written by | Public score |
| --- | --- | --- |
| `regression_market_experimental.csv` | `submit_reg_market.py` (round 5g market model) | RMSE 0.29583 |
| `submission.csv` | `submit_cls_domain.py` (relative domain block) | AUC 0.99242 |
| `submission_domain_sharp.csv` | `audit_cls_domain_pairs.py --export sharp` (NCA power 1.5) | AUC 0.99243 |
| `classification_hist.csv` | `exp_cls_rank_features.py --export hist` | AUC 0.99255 |
| `classification_hist_bounded.csv`, `classification_hist_hard_light.csv` | `exp_cls_bounded.py`, `exp_cls_landmarks.py` | not uploaded |
| `classification_final_7block.csv` | `python -m src.kaggle.submit_final cls`, `FinalSVM` before the group block (2026-12-03 04:40 WIB) | AUC 0.99267 |
| `classification_final_8block.csv` | same, with the group block, before the index-copy scale (10:48 WIB) | AUC 0.99259 |

The final files are `../classification_final.csv` and `../regression_final.csv`; `../submitted.json` records their hashes.
