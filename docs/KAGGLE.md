# KAGGLE — Competition Context

> **Last updated** 2026-12-03 · **Owner** Riantama · Copied from the two competition pages (opened 2026-11-16) and checked against the downloaded files. If a competition page changes, update this file.

Both competitions were written by the course assistants. They replace the dataset described in the spec's "Deskripsi Dataset" section (lodging cancellations), which answers Q-01.

## 1. At a Glance

| | Classification | Regression |
| --- | --- | --- |
| Title | Tugas Besar 2 IF3070: Klasifikasi Phishing | Tugas Besar 2 IF3070: Prediksi Bola |
| URL | <https://www.kaggle.com/competitions/t2-if3070-c-2026-2027> | <https://www.kaggle.com/competitions/t2-if3070-r-2026-2027> |
| Local data | `data/t2-if3070-c-2026-2027/` | `data/t2-if3070-r-2026-2027/` |
| Task | Probability that a URL is phishing | Overall rating of a football player |
| Target | `target`: 1 phishing, 0 legitimate | `target`: overall rating, 47–91 |
| Rows (train / test) | 8,021 / 3,409 | 12,883 / 5,522 |
| Features | 81, all numeric | 48: 45 numeric, 3 categorical |
| Metric | ROC AUC (higher is better) | RMSE (lower is better) |
| Baseline | 0.5 is a random guess | 6.9676, the mean-prediction RMSE |
| Weight in the leaderboard bonus | 70% | 30% |
| Final model (round 7, section 10) | `FinalKNN`: one KNN (k 91, similarity^8 votes, NCA feature weights, Manhattan distance) | `FinalLinReg`: one Linear Regression (GD + L1) |

The pages stress unseen data. The classification page says predictions must stay useful when URL patterns differ from the training examples. The regression page says predictions must hold for players from other positions and league levels. Treat local validation that looks too good as a warning sign, and check for distribution shift between train and test during D-01.

## 2. Submission Format

Both competitions use the same format. `sample_submission.csv` is a valid template.

```text
id,target
a1b2c3d4,0.87
```

- One row per `id` in `test.csv`, each `id` exactly once.
- Read `id` as text (`dtype={"id": str}`). IDs are 8-character hex strings, and some may look numeric.
- Classification: `target` is a probability in [0, 1], not a 0/1 label. Use `predict_proba(X)[:, 1]` with the phishing class as column 1. AUC only depends on the ranking, so hard labels throw away score.
- Regression: `target` is a rating number.

## 3. Leaderboard and Scoring

- Public leaderboard: 30% of the test data. Private leaderboard: 70%. The final rank uses the private one.
- The rules allow 10 submissions per day per competition, but the API answered "2 submissions remaining today" after the third upload of 2026-12-02 (UTC) in each competition, so the effective limit is 5 per day. The day resets at 00:00 UTC (07:00 WIB).
- Select 2 final submissions; if fewer are selected, Kaggle fills them from the best scoring submissions. Final picks (2026-12-03): legal files only, one with the best public score and one with the best CV: classification 59296558 (KNN, best public 0.99110, CV 0.99037) and the round 4 Logistic Regression (best legal CV 0.99056, public 0.98862, uploaded 2026-11-20); regression 59300759 (round 5b with sigma x1.3 without market value, best legal public 0.35196, no CV) and 59080264 (round 5b, best legal CV 0.35770, public 0.35256); the notebooks reproduce only 59296558 and 59080264.
- The final score for the Kaggle bonus combines both tracks:

```text
AUC_norm  = clip((AUC - 0.5) / 0.5, 0, 1)
RMSE_norm = clip(1 - RMSE / 6.9676, 0, 1)
Score     = 0.7 * AUC_norm + 0.3 * RMSE_norm
```

What this means for the plan:

- Classification counts more than twice as much as regression. K-01 gets the tuning time first.
- A regression model that only predicts the mean scores 0 on RMSE_norm. RMSE 3.5 gives about 0.5. RMSE 2.0 gives about 0.71.
- Final picks come from local cross-validation, not from the public score (`CONSTRAINT.md` section 1). The public split is only 30% and is noisy.

## 4. Competition Rules

These are the rules from both competition pages. `CONSTRAINT.md` adds the course rules on top.

- Open to IF3070 2026/2027 students. Teams of at most five, one team per student.
- Kaggle team name format: `[GXX]-[Nama Kelompok]`, and on the leaderboard ours is `G06 - NamaTim` (Q-09). The spec says one member in the Kaggle team is enough.
- Use only the data on the competition page. External data, including the original public dataset, must not be used to reconstruct test labels.
- Hand-labeling test data is forbidden.
- The final score must be reproducible from the submitted code. Assistants may rerun it, and a non-reproducible submission can be disqualified.
- No sharing of code, predictions, or submission files between teams.
- Violations can lead to disqualification and an academic integrity case.

Citations for the report:

- Adinda, Fathur, rzi, and Steven Owen. *Tugas Besar 2 IF3070: Klasifikasi Phishing*. <https://www.kaggle.com/competitions/t2-if3070-c-2026-2027>, 2026. Kaggle.
- Adinda, Fathur, rzi, and Steven Owen. *Tugas Besar 2 IF3070: Prediksi Bola*. <https://www.kaggle.com/competitions/t2-if3070-r-2026-2027>, 2026. Kaggle.

## 5. Classification Data — Phishing URLs

### Data dictionary

All 81 features are numeric. Column names are in Indonesian, exactly as in the CSV.

**URL structure**

| Feature | Meaning |
| --- | --- |
| `panjang_url`, `panjang_hostname` | Length of the URL and of the hostname, in characters |
| `alamat_ip` | 1 if the hostname is an IP address |
| `jumlah_titik`, `jumlah_tanda_hubung`, `jumlah_at`, `jumlah_tanda_tanya`, `jumlah_dan`, `jumlah_sama_dengan`, `jumlah_garis_bawah`, `jumlah_tilde`, `jumlah_persen`, `jumlah_garis_miring`, `jumlah_bintang`, `jumlah_titik_dua`, `jumlah_koma`, `jumlah_titik_koma`, `jumlah_dolar`, `jumlah_spasi` | Count of `.` `-` `@` `?` `&` `=` `_` `~` `%` `/` `*` `:` `,` `;` `$` and spaces in the URL |
| `jumlah_www`, `jumlah_com`, `jumlah_garis_miring_ganda` | Count of `www`, `.com`, and `//` |
| `http_di_path` | Count of `http` in the URL path |
| `token_https` | 1 if the URL contains the token `https` |
| `rasio_digit_url`, `rasio_digit_host` | Share of digits in the URL and in the hostname |
| `domain_punycode` | 1 if the domain uses punycode |
| `port_nonstandar` | 1 if the URL uses a nonstandard port |
| `tld_di_path`, `tld_di_subdomain` | 1 if a top-level domain appears in the path or in a subdomain |
| `subdomain_abnormal` | 1 if the subdomain structure is abnormal |
| `jumlah_subdomain` | Number of subdomains |
| `awalan_akhiran` | 1 if the domain has a hyphenated prefix or suffix |
| `domain_acak` | 1 if the domain looks randomly generated |
| `layanan_pemendek` | 1 if the URL uses a URL shortener |
| `ekstensi_path` | 1 if the path ends with a file extension |
| `jumlah_redirect`, `jumlah_redirect_eksternal` | Number of redirects, and of redirects to an external domain |

**Domain and text**

| Feature | Meaning |
| --- | --- |
| `panjang_kata_mentah` | Total word length in the raw URL |
| `pengulangan_karakter` | Number of repeated characters |
| `kata_terpendek_mentah`, `kata_terpendek_host`, `kata_terpendek_path` | Shortest word length in the raw URL, hostname, and path |
| `kata_terpanjang_mentah`, `kata_terpanjang_host`, `kata_terpanjang_path` | Longest word length in the raw URL, hostname, and path |
| `rata_kata_mentah`, `rata_kata_host`, `rata_kata_path` | Average word length in the raw URL, hostname, and path |
| `petunjuk_phishing` | Number of keywords common on phishing sites |
| `domain_di_merek`, `merek_di_subdomain`, `merek_di_path` | 1 if a brand name appears in the domain, subdomain, or path |
| `tld_mencurigakan` | 1 if the top-level domain is in a suspicious category |
| `laporan_statistik` | Listed in phishing statistics reports (dictionary says 0/1, data has 0–3) |

**Page content**

| Feature | Meaning |
| --- | --- |
| `jumlah_hyperlink` | Number of hyperlinks on the page |
| `rasio_hyperlink_internal`, `rasio_hyperlink_eksternal` | Share of hyperlinks to internal and external domains |
| `jumlah_css_eksternal` | Number of external CSS files |
| `rasio_redirect_eksternal`, `rasio_error_eksternal` | Share of external redirects and external errors |
| `formulir_login` | 1 if the page has a login form |
| `favicon_eksternal` | 1 if the favicon loads from an external domain |
| `tautan_dalam_tag` | Share of links inside tags (0–100) |
| `rasio_media_internal`, `rasio_media_eksternal` | Share of internal and external media (0–100) |
| `penggunaan_iframe`, `jendela_popup`, `event_onmouseover`, `klik_kanan` | 1 if the page uses iframes, popups, onmouseover, or disables right-click |
| `anchor_aman` | Share of anchors with safe links (0–100) |
| `judul_kosong`, `domain_di_judul`, `domain_dengan_copyright` | Empty title, domain in title, domain in the copyright text |

**External signals**

| Feature | Meaning |
| --- | --- |
| `domain_terdaftar_whois` | 1 if the domain is registered in WHOIS |
| `durasi_registrasi_domain` | Domain registration length, -1 if not available |
| `usia_domain` | Domain age, -1 if not available |
| `lalu_lintas_web` | Web traffic rank, -1 if not available |
| `catatan_dns` | 1 if the domain has DNS records |
| `indeks_google` | 1 if the domain is indexed by Google |
| `peringkat_halaman` | PageRank, -1 if not available |

### Observed in the files (2026-11-16)

- Classes are balanced: 4,027 phishing and 3,994 legitimate. Imbalance handling is probably unnecessary, but D-03 should say so with this evidence.
- Missing values (NaN) in 8 columns, train / test: `jumlah_css_eksternal` 949 / 398, `jumlah_redirect` 743 / 319, `jumlah_garis_miring` 648 / 302, `panjang_url` 343 / 163, `formulir_login` 327 / 129, `jumlah_titik` 304 / 136, `rasio_digit_url` 260 / 111, `jumlah_hyperlink` 233 / 105. These columns load as float because of the NaN.
- Sentinel -1 means "not available": `usia_domain` 1,211 rows, `durasi_registrasi_domain` 31 rows. `lalu_lintas_web` and `peringkat_halaman` never contain -1 in the files, even though the dictionary allows it. Treat -1 as missing or add an indicator, never as a real age.
- 32 columns are binary 0/1. No constant columns. No duplicate rows. No ID overlap between train and test.
- Several columns are heavily skewed (`panjang_url` up to 1,659, `jumlah_hyperlink` up to 4,608, `lalu_lintas_web` up to about 10.8 million). Logistic regression will likely need a log transform before standardization.

## 6. Regression Data — Football Player Ratings

### Data dictionary

**Profile**

| Feature | Meaning |
| --- | --- |
| `potensi` | Maximum potential rating |
| `nilai_pasar`, `gaji`, `klausul_pelepasan` | Market value, wage, and release clause, in euro |
| `usia`, `tinggi_cm`, `berat_kg` | Age in years, height in cm, weight in kg |
| `level_liga` | League level the player plays in |
| `kaki_lemah`, `gerakan_skill`, `reputasi_internasional` | Weak foot, skill moves, international reputation (1–5) |

**Technical and physical attributes** (each roughly 1–99)

`akselerasi`, `kecepatan_sprint`, `penyelesaian`, `kekuatan_tembakan`, `tembakan_jarak_jauh`, `posisi_mental`, `tendangan_voli`, `penalti`, `umpan_silang`, `umpan_pendek`, `umpan_panjang`, `visi`, `akurasi_tendangan_bebas`, `lengkung_bola`, `skill_dribel`, `kontrol_bola`, `kelincahan`, `keseimbangan`, `reaksi`, `ketenangan`, `intersepsi`, `akurasi_sundulan`, `kesadaran_menjaga`, `tekel_berdiri`, `tekel_meluncur`, `lompatan`, `stamina`, `kekuatan`, `agresivitas`.

**Goalkeeper attributes**

`kiper_menyelam`, `kiper_menangkap`, `kiper_menendang`, `kiper_posisi`, `kiper_refleks`. Every player has them, not only goalkeepers.

**Categorical**

| Feature | Values in the files |
| --- | --- |
| `posisi_utama` | 12 positions plus NaN: Bek Tengah, Bek Kanan, Bek Kiri, Gelandang Tengah, Gelandang Bertahan, Gelandang Serang, Gelandang Kanan, Gelandang Kiri, Penyerang Tengah, Penyerang Sayap Kanan, Penyerang Sayap Kiri, Kiper. The dictionary says 4 groups, the data is finer. |
| `kaki_dominan` | Kanan, Kiri. No missing values. |
| `tipe_badan` | Body type with a height band plus NaN: Normal, Kurus, Kekar, each with (170-), (170-185), (185+), and Unik. |

### Observed in the files (2026-11-16)

- Target mean 65.73, standard deviation 6.99, median 66. The 6.9676 baseline is about one standard deviation.
- Missing values, train / test: `nilai_pasar` 1,866 / 822, `tipe_badan` 1,427 / 622, `klausul_pelepasan` 992 / 442, `posisi_utama` 566 / 222, `berat_kg` 520 / 213, `tinggi_cm` 512 / 234, `akselerasi` 385 / 180, `kiper_posisi` 282 / 108, `kiper_refleks` 139 / 58, `level_liga` 61 / 28.
- `level_liga` is noisy: only 39% of its values are whole numbers. The rest sit near 1, 2, 3, or 4 (for example 1.0145 or 2.9944). Rounding recovers four levels (9,421 / 2,045 / 894 / 462 rows). D-02 should decide whether to round it and treat it as ordinal or categorical.
- `klausul_pelepasan` also has non-integer values. `nilai_pasar` and `gaji` contain zeros (66 and 61 rows), which matters for a log transform.
- Money columns are heavily skewed (`nilai_pasar` up to 174.5 million, `klausul_pelepasan` up to 370.8 million). Log transform before standardization.
- Strong single predictors: `reaksi` (correlation 0.88 with the target) and `potensi` (0.66). Expect a large gain over the baseline from linear regression alone.
- No negative values, no duplicate rows, no ID overlap between train and test.

## 7. Implications for the Pipeline

These feed D-01 to D-05, K-01, K-02, and C-01. They are starting points, not decisions.

| Topic | Classification | Regression |
| --- | --- | --- |
| Missing values | Impute for logistic regression. The tree handles NaN natively (T-02). Naive Bayes needs a rule. | Impute numerics. Treat NaN in `posisi_utama` and `tipe_badan` as its own category or impute. |
| Sentinels and noise | Map -1 in `usia_domain` and `durasi_registrasi_domain` to missing, or add an indicator. | Round `level_liga`. |
| Encoding | None needed, everything is numeric. `categorical_features` for the tree and Naive Bayes is empty unless binary columns are passed as categorical. | One-hot `posisi_utama`, `kaki_dominan`, `tipe_badan`. Consider splitting `tipe_badan` into type and height band. |
| Scaling | Log-transform skewed counts, then standardize. | Log-transform money columns, then standardize. Required by FR-11. |
| Imbalance | Classes are balanced. Document it and skip resampling. | Not applicable. |
| Output | Probabilities from `predict_proba`. | Rating numbers. Clipping to 47–91 is safe. |
| Cost-sensitive bonus (C-01) | Positive class is phishing (1). A False Negative, a phishing site that gets through, costs twice a False Positive (spec v1.2). | Not applicable. |

## 8. Findings from Round 5 (2026-11-28)

The round 5 EDA scripts and figures were removed in the round 7 freeze; the findings stay here. Test features were only described, nothing was fitted on them.

| Topic | Classification | Regression |
| --- | --- | --- |
| Noise | Ratio and average columns are fractional by nature; no new sentinel. 16 columns have test values outside the training range (for example `kata_terpanjang_mentah` up to 843 in test, 509 in train). | `potensi` is below the target in 10% of rows (impossible in the source game data), and money values are almost never round numbers: both carry added noise. `level_liga` jitter is at most 0.08. |
| Near-duplicates | None that leak: validation-to-train and test-to-train nearest-neighbour distances match. | Same. The closest pairs still differ by about one rating point. |
| Local structure | OOF residuals of the round 4 model correlate with the residuals of the nearest rows (0.31 in the closest quartile). A local kernel term can use this. | None (-0.01). |
| Target structure | | The target is an integer: residuals depend on the fractional part of the prediction. Predicting the mean of the rounded latent rating lowers CV RMSE by about 0.011. The rating is at most `potensi + 1` (99.9%) and within `potensi ± 1` from age 29 (96 to 100%); restricting the rounded value to that range lowers it by another 0.0076. |
| Market-weighted regression (round 5g, user) | | The rounded-mean posterior over seven integer candidates is reweighted by a nearest-neighbour price likelihood (market value and release clause given rating, age, potential gap, position). CV RMSE 0.30461 (optimistic: about 15 constants chosen on the same folds), public 0.29583. One model under assumption Q-11. |
| Model used (round 5) | One SVM (SMO) with one combined kernel: linear on the round 4 feature map + RBF on the raw space with NCA feature weights + RBF on the feature map + NCA-weighted Laplacian (rounds 5b to 5e). | Linear Regression (GD + L1) with the rounded-mean prediction. |

Round 5 CV (repeated 5-fold x3): classification submission 1 AUC 0.99285 after rounds 5b to 5e added an RBF block on the LR map and an NCA-Laplacian block (uploaded two-block version 0.99259; round 4: 0.99056), submission 2 0.99166; regression submission 1 RMSE 0.35770 after round 5b cut the integer support with `potensi` (uploaded version 0.36527; round 4: 0.37678), submission 2 0.36062. Public leaderboard (30% of test, recorded only, never used for choices): classification final submission 1 0.99139 (two-block version 0.99050, submission 2 0.98982; best earlier 0.98805), regression final submission 1 0.35256 (version without the support 0.35738, submission 2 0.35946; best earlier 0.39733); the order of the two files matches CV in both. Details in `output/experiments/*_log.md`, section Round 5.

**Kaggle notebooks (2026-11-28).** Both notebooks are pushed as private kernels (`riantamaputra/if3070-g06-namatim-phishing-classification`, `riantamaputra/if3070-g06-namatim-football-rating-regression`, metadata removed in the round 7 freeze). The Kaggle API accepts the push but silently drops `competition_sources` for both IF3070 competitions (the stored metadata shows `[]`, and `kaggle kernels list --competition <slug>` answers "Not found", while other kernels of the same account keep their competition sources). A Kaggle run therefore sees an empty `/kaggle/input` and stops at the Settings cell. The cause is on the host side: the competition pages have no Code tab (Overview, Data, Discussion, Leaderboard, Rules only, and `/code` answers "We can't find that page", checked 2026-11-29), so notebooks are disabled for both competitions and no notebook, through the API or the editor, can attach their data. Decision (user, 2026-11-29): run locally. **Superseded 2026-12-01 (user), then superseded again 2026-12-03 (user): the final notebooks run locally** (A-8 in `ARCHITECTURE.md`); the 2026-12-01 setup was: the final notebooks run on Kaggle as private kernels `riantamaputra/if3070-g06-namatim-final-classification` and `-final-regression`, with two private datasets attached: `riantamaputra/tubes-dai` (the competition CSVs, one folder per slug) and `riantamaputra/if3070-g06-src` (the repository's `src/models/`, a new version whenever an owner's model changes). The Settings cell finds `train.csv` under the folder named after the competition slug and puts the folder that holds `src/models/` on `sys.path`.

## 9. Round 6 and the Final Models (2026-12-03)

> **Superseded by section 10.** The assistants answered on 2026-12-03 that only the five from-scratch models of the spec are allowed (so no SVM) and that a market-value estimator may not calibrate the rating (`CONSTRAINT.md`, Q-16), so both round 6 models below are withdrawn and their code is deleted. The section stays as the record.

Logs: `output/experiments/*_log.md`, section Round 6. The final models are classes in `src/kaggle/`, used by the final notebooks and by `python -m src.kaggle.submit_final cls|reg`; `output/submissions/submitted.json` records the sha256 of every uploaded final file, and each notebook checks its own output against it.

| Topic | Classification | Regression |
| --- | --- | --- |
| Final model | `FinalSVM`: one SVM (SMO) with an eight-block kernel: linear on the round 4 Logistic Regression map (its `indeks_google` copy counted half), RBF on the map, NCA-weighted RBF and Laplacian on the raw space, domain-record block, histogram block, interval block, and an RBF inside each `indeks_google` group with an NCA metric learned on that group | `FinalRegressor`: round 4 Linear Regression latent rating, a Gaussian rounding prior over seven integers (spread per segment, `potensi` support), times a release-clause likelihood (neighbours matched by position, league, and wage) and a market-value likelihood (tier log-price regression with age and potential jitter, mixed over position groups where the position is missing), in one formula (Q-11, Q-13) |
| Error analysis | The 100 hardest rows carry 39% of the misordered pairs; they are exceptions inside their domain group (their domain neighbours mostly carry the other label). NaN rows are not harder. No leak through `id` or row order. | The latent model is at its noise floor; the error sat where the prior was too narrow for the information left (missing market value, goalkeepers, missing position) and where the price model mixed positions |
| Main gains of the round | NCA-Laplacian weight 300 -> 450 (+0.000022 ± 0.000018), the group block with its own NCA metric per `indeks_google` group (+0.000051 ± 0.000026, 14 of 15 folds), the index copy x 0.5 in the linear block (+0.000021 ± 0.000018) | position mixture (+0.0050), segment spreads (+0.0019 together), release-clause neighbours matched by league and wage (+0.0017 together), tier ridge 0.45 -> 0.05 (about +0.006) |
| Tried and rejected | C scaling (no bounded support vectors) and a real soft margin (worse), other block weights, NCA power 2, product kernels, self-training with pseudo-labelled test rows, a domain block conditioned on or signed by the Google index (never above 2 SE), other histogram bins and interval penalties, cosine kernel normalization, every local block damped between index groups, second group blocks on `alamat_ip` or `domain_di_judul`, L1-NCA weights for the Laplacian block | other age priors, wider price noise for old players, finer price groups, wage likelihood, rating x age and rating x gap price tables, other neighbour settings, heavier-tailed latent priors |
| Plateau | 22 runs without a gain above 2 SE after the Laplacian step, then the group block and the index-copy scale passed; 10 runs without a gain above 2 SE after that (11:16 WIB); CV 0.993228 -> 0.993322 over the round | 13 runs without a paired gain above 2 SE after the floor step; CV 0.27448 -> 0.25945 over the round |

Public leaderboard (recorded, never used for choices): classification `classification_final.csv` 0.99258 (CV 0.993322); the seven-block file of the morning scored 0.99267 (CV 0.993250), the eight-block file without the index-copy scale 0.99259 (CV 0.993301), all within the public noise of about ±0.003; the 0.99304 of another team stays 0.00037 above our best public score. Regression `regression_final.csv` 0.26354 (CV 0.25945; start of the round 0.27988 public, 0.27448 CV).

## 10. Round 7: Final Models after the Assistants' Answer (2026-12-03)

The assistants answered (`CONSTRAINT.md`, Q-16): the five from-scratch models of the spec (KNN, DTL, Logistic Regression, Naive Bayes, Linear Regression) are allowed, so SVM is not; an auxiliary model that corrects the residuals of the Linear Regression (HistGradientBoosting) and an auxiliary market-value estimator used to calibrate the rating are not allowed; a from-scratch logistic regression that estimates the probabilities of a missing position as features for the Linear Regression, without the rating target and with the rating from one predict call, is allowed. NCA weights inside KNN are part of the KNN, and the imputation regressions follow answer (8) (user decision): the classification pipeline uses the median (it was rebuilt under the safest reading), and the regression keeps its round 5b preprocessing. Logs: `output/experiments/*_log.md`, section Round 7; harness `src/kaggle/exp7.py`.

| Topic | Classification | Regression |
| --- | --- | --- |
| Final model | `FinalKNN` (`src/kaggle/final_cls.py`): log1p, median imputation, z-score, NaN indicators (91 columns); diagonal NCA weights on the training rows; Manhattan distance; the 91 nearest rows vote with weight (1 / (1 + d))^8 | `FinalLinReg` (`src/kaggle/final_reg.py`): the round 5b Linear Regression (GD + L1 2e-4, bias not penalized) on the round 4 map, with per-pattern imputation regressions and a softmax position classifier in the preprocessing (allowed by the user's decision, Q-16); it predicts the mean of the rounded rating (Gaussian noise, sigma 0.21, 0.26 for goalkeepers and missing positions) inside the `potensi` support, clipped to 47..91 |
| Search | Grid of 729 settings (k 15 to 301, power 0 to 32, Euclidean / Manhattan / cosine, no weights / NCA / NCA^1.5) and a fine sweep of 192 around the best, all on the same 15 folds | First the safest reading (median imputation, no position classifier): 0.55529, then slope columns for the imputed values inside the regression: 0.51931 (public 0.46962); after the user's decision the round 5b model was restored |
| Main steps | classmate's start (k 91, power 8, Euclidean, no weights) 0.98084 -> NCA weights 0.98801 -> Manhattan 0.99037 (+0.00954 +/- 0.00097 over the start, 15 of 15 folds) | round 4 Linear Regression 0.37678 -> mean of the rounded rating (round 5) -> `potensi` support (round 5b) 0.35770; the price likelihoods of rounds 5g and 6 (down to 0.25945) stay withdrawn |
| Compared models (same folds) | Logistic Regression on the round 4 map with median imputation 0.99037 (tie, +0.00000 +/- 0.00058), C4.5 0.96943, Naive Bayes 0.9476 | KNN regression 1.20 and CART 1.04 (round 5 logs); the safest-reading Linear Regression 0.51931 |
| CV (repeated 5-fold x3) | AUC 0.99037 (std 0.00148) | RMSE 0.35770 (std 0.00672; the live 15-fold run in the notebook reproduces the logged CV exactly) |
| Public leaderboard | AUC 0.99110 (ref 59296558, `classification_final.csv`, sha256 `eaeb9efe...`) | RMSE 0.35256 (ref 59080264, uploaded 2026-11-29; `regression_final.csv` reproduces it byte for byte, sha256 `9f4aabc5...`); the round 7 uploads 0.51555 and 0.46962 (refs 59296466, 59296948) are information only |

CV and public agree in both tasks (classification public 0.0007 above CV). The remaining uploads of the day went to information only: Logistic Regression on the median map (CV 0.99037, public 0.98842, ref 59298616) and the classmate's untuned KNN (CV 0.98084, public 0.97860, ref 59298624); regression variants of round 5b without CV: rounding spreads 0.35351, sigma x1.3 without market value 0.35196, no `potensi` support 0.35738 (refs 59300756, 59300759, 59300768). Earlier uploads of the SVM and of the price-likelihood regression scored higher on the public split (0.99267 and 0.26354) but are not allowed; the final picks are selected by hand before 22.22 WIB (legal files only, one with the best public score and one with the best CV: classification 59296558 (KNN, best public 0.99110, CV 0.99037) and the round 4 Logistic Regression (best legal CV 0.99056, public 0.98862, uploaded 2026-11-20); regression 59300759 (round 5b with sigma x1.3 without market value, best legal public 0.35196, no CV) and 59080264 (round 5b, best legal CV 0.35770, public 0.35256); the notebooks reproduce only 59296558 and 59080264), because automatic selection takes the best public score.
