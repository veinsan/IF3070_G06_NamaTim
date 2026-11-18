# Ringkasan Sesi: Kaggle K-01 sampai K-03 (Tugas Besar 2 IF3070, G06 IndomaretLabtekV)

> Dibuat 2026-11-17. Ringkasan kronologis seluruh percakapan, ditulis supaya bisa dilanjutkan di room chat lain. Hanya versi terakhir dari setiap keputusan yang dicantumkan.

## 1. Tugas awal (via `/goal`)

Kerjakan K-01, K-02, dan K-03: dorong CV lokal klasifikasi dan regresi sampai mentok, lalu buat 2 submission per task dan 1 notebook per task.

Aturan keras dari user:
- Setiap submission = 1 model from scratch (NumPy saja), dilatih sekali di seluruh train.
  - Klasifikasi: C4.5, Logistic Regression (L1/L2/EN), atau Naive Bayes.
  - Regresi: Linear Regression GD (L2/L1, bias tidak diregularisasi).
- Dilarang ensemble, blending, bagging, boosting, rata-rata seed/fold, pseudo-label, semi-supervised, data eksternal, leaderboard probing, dan menggabungkan train dengan test.
- Preprocessing di-fit di fold train saja. Test boleh dilihat untuk cek shift, tapi tidak boleh di-fit.
- Pilihan model hanya dari CV lokal. User yang submit, agent tidak submit dan tidak commit.
- sklearn hanya untuk preprocessing dan model pembanding. Semua yang random pakai seed tetap.
- Jangan sentuh `src/models/` (milik anggota lain). Kode agent ada di `src/kaggle/`, tesnya di `tests/test_kaggle_*.py`.
- Validasi: split train/val sesuai template. Keputusan diambil dari repeated (Stratified)KFold 5x3 dengan seed 0, 1, 2.
- Definisi mentok: semua kategori ide sudah dicoba, dan 10 eksperimen terakhir tidak naik melebihi noise antar-fold.
- Output yang diminta:
  - 4 CSV di `output/submissions/`.
  - 2 notebook via builder script, dengan section persis seperti template (prosa Inggris, section KNN "tidak dipilih").
  - Notebook menulis ulang keempat CSV, dan hasilnya harus byte-identik saat dijalankan di kernel bersih.
  - Log eksperimen di `output/experiments/<task>_log.md`.
  - Update K-01 sampai K-03 di `docs/TODO.md`.

## 2. Setup dan lingkungan

- `requirements.txt` berisi numpy, pandas, matplotlib, scikit-learn, jupyter, dan pytest, dan sudah terinstall.
- Python 3.13.17 di Windows.
- Keanehan lingkungan:
  - `jupyter.exe` dan `pytest.exe` diblokir Windows Application Control. Pakai `python -m nbconvert ...` dan `python -m pytest`. Di Bash, awali dengan `rtk bypass` kalau output terpotong atau diblokir.
  - Pada nbconvert di Windows, pesan `KeyError joblib_memmapping_folder` hanya warning, bukan error.
- Skill autoresearch dipakai untuk pola loop dalam dan loop luar saja. Git commit otomatis, `/loop`, dan penulisan paper sengaja tidak dipakai, karena bertentangan dengan CLAUDE.md.

## 3. EDA (`python -m src.kaggle.eda` → `output/eda/`)

**Klasifikasi** (8.021 train / 3.409 test, 81 fitur numerik, 31 di antaranya biner):
- Kelas seimbang, 50,2% phishing. `indeks_google` sendirian memberi AUC 0,856.
- NaN di 8 kolom dengan rasio NaN yang sama di kedua kelas.
- Sentinel -1: `usia_domain` 1.211 baris, `durasi_registrasi_domain` 31 baris.
- Tidak ada duplikat. Near-duplicate di blok URL ada 28 baris, 10 di antaranya label konflik.
- Shift kecil (KS maksimum 0,026). `id` tidak membawa sinyal.
- `rasio_redirect_eksternal` punya 143 nilai sedikit di atas 1 (jitter).

**Regresi** (12.883 / 5.522):
- Korelasi: `reaksi` r 0,88, log `klausul` 0,86.
- Atribut GK di atas 40 mengidentifikasi kiper dengan akurasi 99,98%.
- Korelasi berubah total antara kiper dan non-kiper, artinya rating adalah formula per posisi.
- `level_liga` ber-jitter di sekitar 1 sampai 4. `Unik` punya rata-rata rating 80.
- Selisih potensi−rating turun dari 18,5 (usia 16) menjadi sekitar 0 sejak usia 29.
- Tidak ada duplikat, shift kecil (KS maksimum 0,025), `id` tidak bersinyal.

## 4. Kode yang dibuat

| File | Isi |
|---|---|
| `src/kaggle/models.py` | `LogisticRegressionGD`, `LinearRegressionGD` (batch GD dengan Nesterov/FISTA plus restart, prox L1, bias tidak dipenalti, `solver="normal"` sebagai pembanding), `NaiveBayes` (Gaussian dan kategorikal, log-space, NaN dimarginalkan), `C45Tree` (gain ratio, MDL, missing value fraksional, pessimistic pruning, Laplace). Semua punya `save`/`load` (pickle). Sumber dicantumkan di komentar. |
| `src/kaggle/prep.py` | `ClsPrep` (sentinel, NaN indicator, log1p, median, z-score, bins/thermometer/spline, pairs top-k, split_by, select_topk, PCA) dan `RegPrep` (round level, log money, split body, imputasi linear, posisi gk/centroid/clf/soft, interaksi posisi x atribut, poly, age one-hot, rep one-hot, final_scale, PCA). |
| `src/kaggle/cv.py` | `repeated_cv` (5x3, paralel via joblib, 1 thread BLAS per worker), `paired`, `log_result`, `load_results` |
| `src/kaggle/exp_cls.py`, `exp_reg.py` | Grup eksperimen: `python -m src.kaggle.exp_cls <grup>` dan `python -m src.kaggle.exp_reg <grup>` |
| `src/kaggle/summary.py` | `python -m src.kaggle.summary cls|reg <ref>` untuk selisih paired per fold |
| `src/kaggle/eda.py` | Script EDA |
| `src/kaggle/submit.py` | `FINAL` (4 konfigurasi), `fit_predict`, `validate`, `write`. Jalankan `python -m src.kaggle.submit`. |
| `src/experiments/nbtools.py`, `build_kaggle_classification.py`, `build_kaggle_regression.py` | Builder untuk `kaggle_classification.ipynb` dan `kaggle_regression.ipynb` |
| `tests/test_kaggle_models.py`, `test_kaggle_prep.py`, `test_kaggle_submit.py` | 26 tes, semua lulus |

Aturan noise yang dipakai: perubahan dianggap nyata hanya jika selisih paired (15 fold yang sama) melebihi 2 SE.

## 5. Riset klasifikasi (log lengkap: `output/experiments/classification_log.md`)

- **Baseline:** LR dengan log1p 0,9820, C4.5 0,967, NB-bins 0,948, NB Gaussian 0,905.
- **Pembersihan:** sentinel→NaN membantu (-1 sebagai nilai turun 0,0007). NaN indicator, clipping, ambang log, dan alpha semuanya setara noise.
- **Lompatan terbesar:** bentuk per fitur.
  - Bins10 + raw: 0,9870.
  - Thermometer 32 bins (L2 berfungsi sebagai prior kehalusan): 0,9875.
  - Thermometer32 + pairs top-15: **0,98806**.
- **Gagal atau tidak membantu:**
  - PCA turun 0,001 sampai 0,014.
  - Pairs tanpa bins: 0,9840.
  - Top-40 features turun.
  - Split per `indeks_google`, membuang konflik, top-60: semuanya noise.
- **C4.5 terbaik** (cf 0,5, leaf 5): 0,969. Laplace krusial (tanpa Laplace 0,919).
- **NB terbaik** (10 bins): 0,948.
- **Mentok:** 12 run berturut-turut tanpa gain di atas 2 SE.
- **Konvergensi:** n_iter dinaikkan ke 20.000. GD berhenti di sekitar 3.700–4.400 iterasi dan cocok dengan objektif sklearn lbfgs sampai 9 digit.
- **5 repo referensi** (Lab AI Task 2, kompetisi pinjaman, bukan kompetisi ini):
  - Skor top-nya berasal dari data eksternal, kebocoran ID, dan pseudo-label, semuanya dilarang.
  - Satu-satunya ide yang diadopsi adalah thermometer encoding (Kurt-Mikhael), dan sudah disitasi di kode.
  - `id` di data kita sudah dicek dan tidak bocor.

## 6. Riset regresi (log lengkap: `output/experiments/regression_log.md`)

Jalur RMSE:

| Langkah | RMSE |
|---|---|
| Linear polos | 1,70 |
| Log money | 1,41 |
| Semua pembersihan | 1,33 |
| Interaksi GK | 1,23 |
| Grup posisi x semua numerik | 0,580 |
| `final_scale` | 0,572 |
| Imputasi posisi via centroid | 0,523 |
| Imputasi linear least-squares | 0,492 |
| Posisi via classifier hard | 0,428 |
| Posisi via soft probability | 0,4227 |
| Interaksi hanya atribut skill + L1 + kuadrat + age one-hot | sekitar 0,417 |
| Money x usia/level + money² | 0,4098 |
| + money x potensi | 0,40946 |
| + cross antar kolom money | **0,40937** |

- **Gagal:** 12 posisi (kalah dari 9 grup), drop money (+0,012), slope money per usia, money x posisi, slope potensi per usia, PCA (0,90–1,88), dan L1 terlalu kuat.
- **Mentok:** perbaikan setelah cycle 8 hanya 0,0001, sedangkan std antar-fold 0,006.
- **Konvergensi:** GD cocok dengan normal equation (selisih prediksi maksimum 1e-5 pada tol 1e-9).

## 7. Konfigurasi final (di `src/kaggle/submit.py` → `FINAL`)

| File | Konfigurasi | CV | std | gap | Public LB |
|---|---|---|---|---|---|
| `classification_1.csv` | LR L2 α=3e-3, thermometer 32 + pairs top-15, n_iter 20000 | AUC 0,98806 | 0,0015 | +0,006 | 0,98454 |
| `classification_2.csv` | LR L2 α=2e-3, thermometer 32 saja | AUC 0,98754 | 0,0013 | +0,005 | 0,98474 |
| `regression_1.csv` | GD + L1 α=1e-4, `REG_PREP`, n_iter 60000, tol 1e-9 | RMSE 0,40937 | 0,0059 | -0,015 | 0,39960 |
| `regression_2.csv` | fitur yang sama, GD + L2 α=1e-5 | RMSE 0,40988 | 0,0059 | -0,016 | 0,39966 |

`REG_PREP` terdiri dari:
- round level, log1p money, split `tipe_badan`;
- imputasi linear, posisi soft (9 grup);
- interaksi grup posisi x atribut skill;
- kuadrat reaksi/potensi/ketenangan, potensi x usia, usia²;
- money x {usia, level, money, potensi} dan cross antar money;
- age one-hot (17–33), reputasi one-hot;
- `final_scale`, clip [47, 91].

Alasan memilih submission ke-2:
- Klasifikasi: model aditif, lebih sederhana dengan gap lebih kecil (hedge terhadap shift).
- Regresi: L2 mempertahankan semua bobot.

Public LB konsisten dengan CV. Selisih klasifikasi sekitar 0,003 masih dalam noise untuk sekitar 1.000 baris public.

**Status Kaggle:** keempat file sudah di-upload user. Saran: pilih kedua file di setiap kompetisi sebagai final selection. Kaggle memakai skor private terbaik dari submission yang dipilih, dan pilihan ini didasarkan pada CV, bukan public LB.

## 8. Notebook dan reproducibility

- `src/experiments/kaggle_classification.ipynb` dan `kaggle_regression.ipynb` sudah dieksekusi di kernel bersih (`python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 <nb>`). Tidak ada sel error.
- Heading klasifikasi identik dengan template. Regresi menambah satu sub-section, `## Linear Regression`, di bawah Modeling. Section DTL/LR/NB diisi "tidak dipakai, ada di notebook klasifikasi", dan KNN diisi "not chosen".
- Notebook regresi berisi GD (tanpa penalti, L2, L1), normal equation, perbandingan LinearRegression/Ridge/Lasso (MAE, RMSE, R², plot predicted vs actual dan residual), dan save/load.
- Lasso pembanding memakai `precompute=True`. Tanpa itu, coordinate descent butuh berjam-jam.
- Hash CSV dari `submit.py` dan dari kedua notebook identik. Hash tersimpan di `output/experiments/submission_hashes_script.sha`:
  - classification_1 `e14a27095239b8270fc1b9dac440b33c737efd8a6ad0fa5e71b4e18cfca42b5c`
  - classification_2 `09c0b31f21a772567c4338e9cd33f7c7fcfb3937f59b9c3b34f1fd1beb4084e0`
  - regression_1 `8892afcdbaf4091cf5ddcea1542f50bf0b766b15e5f3ea37f57b3d24dccd4c84`
  - regression_2 `2c9dcff0da1e11c56b3186f1a24b21376a12554b34cec52fbc1e2c39947eea04`
- Output lain: figur di `output/classification/`, `output/regression/`, dan `output/eda/`. Model tersimpan di `output/models/*.pkl`.

## 9. `docs/TODO.md` (versi terakhir)

- K-01, K-02, dan K-03 berstatus **Done**, dengan bukti verifikasi tertulis.
- Untuk K-03, nama tim di leaderboard dicek user saat upload (Q-09).
- Progress Riantama: 10/34 poin.

## 10. Diskusi sklearn (Q-04)

- sklearn untuk pembanding memang diwajibkan spec.
- sklearn untuk preprocessing diizinkan oleh template asisten sendiri ("Preparation steps may use `sklearn`").
- **Area abu-abu:** submission regresi memakai sklearn `LogisticRegression` sebagai imputer posisi. Classifier ini hanya di-fit pada fitur, bukan target. Risikonya rendah, tapi bukan nol.
- **Tawaran yang belum dijawab:** ganti dengan softmax regression from scratch (NumPy). CV kemungkinan hampir tidak berubah, tapi kedua CSV regresi harus dibuat ulang dan di-submit ulang.
- Submission klasifikasi tidak memakai sklearn di preprocessing.

## 11. Git (belum di-commit, user yang menjalankan)

Branch `feat/kaggle-classification` sama dengan `dev` (5306af2), sedangkan `chore/project-setup` sudah 2 commit di depan. Karena itu dipakai `-C` (aman, branch feat belum punya commit sendiri, dan push tetap fast-forward):

```bash
git switch -C feat/kaggle-classification
```

```bash
git add -- requirements.txt src/__init__.py src/kaggle src/experiments tests/test_kaggle_models.py tests/test_kaggle_prep.py tests/test_kaggle_submit.py output docs/TODO.md
```

```bash
git diff --cached
```

```bash
git commit -m "feat(kaggle): add from-scratch models, CV experiments, submissions, and notebooks for K-01 to K-03"
```

```bash
git push origin feat/kaggle-classification
```

Catatan:
- Template `.ipynb` milik asisten sengaja tidak di-add. Putuskan sendiri apakah mau dimasukkan.
- File ringkasan ini (`docs/session-summary-kaggle.md`) juga belum di-add. Tambahkan kalau ingin ikut di-commit.

## 12. Sisa pekerjaan

**Riantama (24 poin tersisa):**
1. **S-01:** `src/models/base.py` (save/load bersama) dan scaffold. Ini paling mendesak karena empat anggota lain bergantung padanya. Baru `requirements.txt` yang selesai.
2. **D-06:** `src/validation.py`, bisa diadaptasi dari `src/kaggle/cv.py`.
3. **D-01 sampai D-05:** `src/preprocessing.py` beserta section notebook. Bahannya sudah ada di `output/eda/`, kedua log, dan `prep.py`.
4. **N-01:** rakit notebook final setelah model anggota lain siap.
5. **R-01:** bagian laporan (problem, preprocessing, Kaggle) dalam bahasa Indonesia. Bahannya ada di kedua log.

**Tim (0/84 poin):**
- Mishael: C4.5.
- Irghi: LR beserta video dan optimizer.
- Levina: NB, graf, optimizer, dan cost-sensitive.
- Tiara: LinReg dan optimizer.
- Lalu: laporan PDF, form AI, README, kurasi output, dan release (repo public, tag, Edunex).

**Keputusan untuk tim:**
- Kaggle memakai `src/kaggle/models.py`, bukan `src/models/`. Rekomendasi: pertahankan `src/kaggle/` sebagai bagian Kaggle yang dijelaskan Riantama saat demo. Anggota lain menulis model mereka sendiri dan tidak menyalin dari `src/kaggle/` (CONSTRAINT §5).
- Pertanyaan terbuka yang perlu ditanyakan di Teams: Q-02, Q-03, Q-04, Q-05, Q-06, Q-07, dan Q-09.

**Deadline:**
- M1: Minggu 22 Nov 2026.
- Final: Kamis 3 Des 2026, 22.22 WIB.

**Tawaran terbuka dari agent:**
- (a) Ganti imputer posisi dengan versi from scratch (Q-04).
- (b) Mulai S-01.

## 13. Putaran 2 (2026-11-18)

Tujuan: dorong CV lokal melewati putaran 1 sampai mentok, dengan aturan yang sama (1 model from scratch, fold 5x3 yang sama, gain nyata hanya jika selisih paired > 2 SE). Log lengkap ada di section "Round 2" pada kedua log eksperimen.

**Analisis error (OOF seed 0):**
- Klasifikasi: log loss terbagi rata antara `indeks_google` 0 dan 1. 19 dari 20 error terburuk melawan arah flag ini. Ada celah prep: kolom dengan 3–32 nilai unik (24 kolom hitungan) tidak mendapat thermometer saat bins = 32.
- Regresi: target selalu integer, tapi pembulatan memperburuk (0,409 → 0,470). OLS per posisi in-sample pun ~0,40, jadi atribut ber-noise dan baris berposisi diketahui sudah di lantai. Sisa error: posisi NaN (RMSE 0,58), money hasil imputasi (0,43), dan ujung atas rating (underpredict 0,39 di prediksi > 83). Aturan "rating = posisi terbaik" gagal (0,76 vs soft 0,60).

**Yang menang nyata:**

| Task | Perubahan | Selisih paired |
|---|---|---|
| Klasifikasi | thermometer juga untuk kolom > 10 nilai unik | +0,00058 ± 0,00011 |
| Klasifikasi | salinan blok thermometer untuk `indeks_google = 1` (bentuk terpisah per grup), lalu pairs tidak diperlukan lagi | +0,00065 ± 0,00019 (vs aditif) |
| Regresi | imputer posisi softmax from scratch (Q-04) | sama dengan sklearn (+0,00001 ± 0,00002) |
| Regresi | thermometer 16 pada reaksi, potensi, ketenangan, usia, money | −0,00276 ± 0,00091 |
| Regresi | slope terpisah untuk money hasil imputasi | −0,00128 ± 0,00042 |
| Regresi | kaki dominan + build di classifier posisi | −0,00029 ± 0,00016 |

**Yang gagal / noise:** score-test pairs (GA2M FAST) borderline di semua ukuran, edge uniform, EN, 24/48 bins, flag kedua, NaN × flag, near-duplicate (tidak ada di blok konten), kiper terpisah (age/money/square dan thermometer, yang terakhir tidak stabil), pembulatan, thermometer di semua kolom (overfit), 8/12/32 bins, L1/L2 lain, reputasi × rating.

**Mentok:** kedua task punya 11 run berturut-turut tanpa gain > 2 SE setelah model terbaiknya.

**Konfigurasi final putaran 2 (`FINAL` di `src/kaggle/submit.py`):**

| File | Konfigurasi | CV | std | gap | vs putaran 1 | Public LB |
|---|---|---|---|---|---|---|
| `classification_1.csv` | LR L2 3e-3, `CLS_PREP` (thermometer 32 untuk kolom > 10 nilai unik + salinan untuk `indeks_google = 1`) | AUC 0,98899 | 0,0012 | +0,006 | +0,00094 ± 0,00044 | 0,98569 |
| `classification_2.csv` | sama + 30 pairs score-test | AUC 0,98934 | 0,0011 | +0,007 | +0,00128 ± 0,00047 | 0,98834 |
| `regression_1.csv` | GD L1 1e-4, `REG_PREP` putaran 2 | RMSE 0,40470 | 0,0060 | −0,018 | −0,00468 ± 0,00118 | 0,39971 |
| `regression_2.csv` | sama, GD L2 1e-5 | RMSE 0,40542 | 0,0060 | −0,019 | −0,00447 ± 0,00118 | 0,40005 |

Hash baru (`output/experiments/submission_hashes_script.sha`):
- classification_1 `1b31e08c35786ff247340f1dd38654b46d89a236829f9d0d3be6780c61c86a79`
- classification_2 `c38372782b96414819535b71d2e3cfd5614fa7799b990931077df69cc746eaae`
- regression_1 `48fda834c22f24ececff4f217ac426f55d339c4445ddb395adbbbaf0eb60fa92`
- regression_2 `2493575d9ce72b69f7f741592aea10631ba4c6c62e524a9315f636da02806d7d`

**Risiko shift:** kecil. KS kolom maksimum 0,026–0,034 (klasifikasi) dan 0,025 (regresi). Proporsi `indeks_google` 0,536 vs 0,524 dan rata-rata prediksi test sedikit lebih rendah (0,491 vs 0,502). Proporsi posisi NaN dan money NaN sama di train dan test. Clip [47, 91] mengenai 4 baris test.

**Kode baru:** `SoftmaxRegressionGD` (models.py); opsi `ClsPrep`: `bins_min_unique`, `bins_edges`, `pairs_score`, `split_what`, `split_by` multi-flag; opsi `RegPrep`: `pos_clf`, `pos_C`, `pos_feats`, `thermo`, `thermo_bins`, `money_nan_x`, `nan_x_thr`, `gk_x`. Grup eksperimen `r2_*` di `exp_cls.py` dan `exp_reg.py`. Tes baru untuk softmax dan opsi prep baru.

**Public LB putaran 2** (public = 30% test, sekitar 1.023 baris klasifikasi dan 1.657 baris regresi):
- Klasifikasi naik dari 0,98454 / 0,98474 ke 0,98569 / 0,98834, dengan urutan sama seperti CV (submission 2 tertinggi). Selisih sub 1 vs sub 2 di public (0,0027) lebih besar daripada di CV (0,0004), tapi masih dalam noise AUC public (sekitar ±0,003).
- Regresi praktis tidak berubah: 0,39960 / 0,39966 → 0,39971 / 0,40005 (RMSE_norm ≈ 0,943). Gain CV 0,0047 lebih kecil dari noise RMSE di subset public (sekitar ±0,01), jadi tidak terlihat di sana.
- Pilihan tetap dari CV. Tidak ada submission tambahan berdasarkan public LB (larangan leaderboard probing).

**Status:** keempat CSV putaran 2 sudah di-upload user. Final selection: kedua file per kompetisi. Q-04 untuk Kaggle selesai (tidak ada model sklearn di pipeline submission). Pertanyaan Q-04 untuk library lain tetap terbuka.
