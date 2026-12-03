# Archived Kaggle Experiments

These scripts produced experiments that are logged in `output/experiments/classification_log.md` and
`output/experiments/regression_log.md`, but no final model, notebook, or test imports them any more. They are kept
unchanged as the record of those experiments. Their imports still point at their old place (`src.kaggle.<name>`),
so they do not run from this folder without editing.

| Script | Experiment | Where it went |
| --- | --- | --- |
| `submit_cls_domain.py` | domain-profile kernel block, the 0.99242 / 0.99243 public uploads (round 5g) | `domain_profile` copied into `src/kaggle/final_cls.py`, `domain_svm_kernel` into `src/kaggle/exp6.py` |
| `audit_cls_similarity.py`, `audit_cls_domain_pairs.py` | domain / HTML / host similarity ablations (round 5g) | rejected or folded into the domain block |
| `exp_cls_rank_features.py` | rank, histogram and evidence kernels (2026-12-03) | `map_features` copied into `final_cls.py`; histogram block kept |
| `exp_cls_landmarks.py` | landmark kernel, adaptive margins (2026-12-03) | rejected; `hist_add` copied into `exp6.py` |
| `exp_cls_intervals.py` | supervised-interval kernel (2026-12-03, public 0.99262) | `adaptive_bins` copied into `final_cls.py`, `interval_blocks` into `exp6.py` |
| `exp_cls_bounded.py`, `exp_cls_local_fisher.py`, `exp_cls_rank_loss.py`, `cls_structural_features.py` | bounded distance, local Fisher metric, pairwise ranking loss, structural URL/page features (2026-12-03) | rejected |
| `audit_reg_market.py`, `submit_reg_market.py` | market-weighted regression: neighbour price likelihood (round 5g, public 0.29583) | `PRICE_GROUP` and `price_likelihood` copied into `src/kaggle/final_reg.py` |
| `reg_price_tiers.py`, `submit_reg_tiers.py` | tier log-price model with age and potential jitter (2026-12-02, public 0.27988) | `price_design`, `fit_tiers`, `tier_likelihood`, `tier_prices` copied into `final_reg.py` (with the round 6 options) |
