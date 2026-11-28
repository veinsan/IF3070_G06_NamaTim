# Ringkasan Sesi: Kaggle K-01 sampai K-03 (Tugas Besar 2 IF3070, G06 IndomaretLabtekV)

> Dibuat 2026-11-17, diperbarui 2026-11-18 (putaran 2, §13; putaran 3, §14) dan 2026-11-20 (putaran 4, §15). Ringkasan kronologis keempat sesi chat Kaggle, ditulis supaya bisa dilanjutkan di room chat lain. Hanya versi terakhir dari setiap keputusan yang dicantumkan. Bagian 1–7 adalah konteks putaran 1; konfigurasi dan file yang sekarang berlaku ada di §15, dengan konteks putaran 2 dan 3 di §8–§14.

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

## 7. Konfigurasi final putaran 1 (sudah diganti putaran 2, lihat §13.6)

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

File putaran 1 sudah di-upload dan kemudian digantikan file putaran 2 (§13.9).

## 8. Notebook dan reproducibility (versi terbaru, putaran 2)

- `src/experiments/kaggle_classification.ipynb` dan `kaggle_regression.ipynb` dibangun dari builder (`python src/experiments/build_kaggle_classification.py`, `python src/experiments/build_kaggle_regression.py`, dijalankan sebagai skrip, bukan `-m`), lalu dieksekusi di kernel bersih:
  `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 <nb>` (dari folder `src/experiments`). Klasifikasi 36 sel kode dan regresi 33 sel kode, 0 error, semua tereksekusi.
- Heading klasifikasi identik dengan template. Regresi menambah satu sub-section, `## Linear Regression`, di bawah Modeling. Section DTL/LR/NB di notebook regresi diisi "tidak dipakai, ada di notebook klasifikasi", dan KNN diisi "not chosen". Prosa dalam bahasa Inggris.
- Notebook regresi berisi GD (tanpa penalti, L2, L1), normal equation, perbandingan LinearRegression/Ridge/Lasso (MAE, RMSE, R², plot predicted vs actual dan residual), dan save/load. Lasso pembanding memakai `precompute=True` (tanpa itu butuh berjam-jam).
- Notebook membaca `FINAL` dari `src/kaggle/submit.py` dan menulis ulang keempat CSV. Hash dari `submit.py` dan dari notebook **identik**. Hash tersimpan di `output/experiments/submission_hashes_script.sha`:
  - classification_1 `1b31e08c35786ff247340f1dd38654b46d89a236829f9d0d3be6780c61c86a79`
  - classification_2 `c38372782b96414819535b71d2e3cfd5614fa7799b990931077df69cc746eaae`
  - regression_1 `48fda834c22f24ececff4f217ac426f55d339c4445ddb395adbbbaf0eb60fa92`
  - regression_2 `2493575d9ce72b69f7f741592aea10631ba4c6c62e524a9315f636da02806d7d`
- Output lain: figur di `output/classification/`, `output/regression/`, `output/eda/`. Model di `output/models/*.pkl`. Semua sudah diregenerasi di putaran 2.

## 9. `docs/TODO.md` (versi terbaru)

- K-01, K-02, K-03 berstatus **Done**, berisi CV putaran 2, public LB putaran 2 dan putaran 1, dan catatan bahwa keempat file sudah di-upload 2026-11-18 dengan final selection kedua file per kompetisi.
- Q-04 tetap **Open** untuk library lain (imbalanced-learn, graphviz, networkx, ffmpeg, dan sebagainya), dengan catatan: submission Kaggle tidak lagi bergantung pada scikit-learn.
- Untuk K-03, nama tim di leaderboard dicek user saat upload (Q-09).

## 10. sklearn dan Q-04 (versi terbaru)

- sklearn untuk pembanding diwajibkan spec. sklearn untuk preprocessing diizinkan template asisten ("Preparation steps may use `sklearn`").
- **Selesai di putaran 2:** imputer posisi regresi sekarang `SoftmaxRegressionGD` from scratch (NumPy). Tidak ada model sklearn yang di-fit di pipeline submission mana pun. sklearn di `prep.py` hanya tersisa untuk opsi eksperimen (PCA, spline, `pos_clf="sklearn"`), yang tidak dipakai di `FINAL`.

## 11. Git (versi terbaru)

- Commit putaran 1 sudah ada di branch: `fd12bfb feat(kaggle): add from-scratch models, CV experiments, submissions, and notebooks for K-01 to K-03`, lalu `2b07053 docs(spec): update spec to v1.2`.
- Perubahan putaran 2 **belum di-commit**. User yang menjalankan (branch `feat/kaggle-classification`):

```bash
git add -- src/kaggle/models.py src/kaggle/prep.py src/kaggle/exp_cls.py src/kaggle/exp_reg.py src/kaggle/submit.py tests/test_kaggle_models.py tests/test_kaggle_prep.py src/experiments/build_kaggle_classification.py src/experiments/build_kaggle_regression.py src/experiments/kaggle_classification.ipynb src/experiments/kaggle_regression.ipynb output docs/TODO.md docs/session-summary-kaggle.md
```

```bash
git diff --cached
```

```bash
git commit -m "feat(kaggle): round 2 features, from-scratch position imputer, and new submissions for K-01 to K-03"
```

```bash
git push origin feat/kaggle-classification
```

Catatan: perubahan pada `docs/Spesifikasi ... .md` dan file template `docs/Notebook Template ... .ipynb` sudah ada sebelum sesi putaran 2 dan sengaja tidak masuk `git add`. Putuskan sendiri.

## 12. Sisa pekerjaan

**Riantama:**
1. **S-01:** `src/models/base.py` (save/load bersama) dan scaffold. Paling mendesak karena empat anggota lain bergantung padanya.
2. **D-06:** `src/validation.py`, bisa diadaptasi dari `src/kaggle/cv.py`.
3. **D-01 sampai D-05:** `src/preprocessing.py` dan section notebook. Bahannya ada di `output/eda/`, kedua log, dan `prep.py`.
4. **N-01:** rakit notebook final setelah model anggota lain siap.
5. **R-01:** bagian laporan (problem, preprocessing, Kaggle) dalam bahasa Indonesia. Bahannya ada di kedua log (termasuk section Round 2).

**Tim:**
- Mishael: C4.5. Irghi: LR beserta video dan optimizer. Levina: NB, graf, optimizer, dan cost-sensitive. Tiara: LinReg dan optimizer. Lalu: laporan PDF, form AI, README, kurasi output, dan release.

**Keputusan untuk tim:**
- Kaggle memakai `src/kaggle/models.py`, bukan `src/models/`. Rekomendasi: pertahankan `src/kaggle/` sebagai bagian Kaggle yang dijelaskan Riantama saat demo. Anggota lain menulis modelnya sendiri dan tidak menyalin dari `src/kaggle/` (CONSTRAINT §5).
- Pertanyaan terbuka untuk Teams: Q-02, Q-03, Q-04 (library lain), Q-05, Q-06, Q-07, Q-09.

**Deadline:** M1 Minggu 22 Nov 2026. Final Kamis 3 Des 2026, 22.22 WIB.

**Tawaran terbuka dari agent:** mulai S-01.

## 13. Putaran 2 (sesi chat 2026-11-18), kronologis

### 13.1 Tugas (via `/goal`)

Lanjutkan K-01 sampai K-03: dorong CV lokal klasifikasi dan regresi melewati putaran 1 sampai benar-benar mentok, ganti submission hanya jika menang nyata, lalu regenerasi notebook dan CSV.

Aturan keras tetap sama seperti §1, ditambah:
- Validasi: repeated (Stratified)KFold 5x3, seed 0/1/2, fold sama dengan putaran 1. Perubahan nyata hanya jika selisih paired di 15 fold > 2 SE. Cek juga std dan gap train-val.
- Mulai dari analisis error model terbaik, lalu turunkan hipotesis dari situ.
- Arah klasifikasi: bin per fitur, quantile vs uniform, interaksi bin x bin atau NaN indicator, top-k pairs + alpha, EN di basis thermometer, near-duplicate.
- Arah regresi: rating sebagai formula per posisi (bobot per grup, kiper terpisah), target integer (uji pembulatan), error di posisi ambigu, dan imputer posisi softmax from scratch (Q-04, wajib).
- Mentok = semua arah sudah dicoba, dan 10 eksperimen terakhir tanpa gain paired > 2 SE.
- Output: `FINAL` + 4 CSV (jika menang), builder dan notebook diregenerasi dengan hash identik, pytest lulus, log "Round 2", TODO dan ringkasan ini diperbarui, perintah git.

### 13.2 Cara kerja dan catatan lingkungan

- Skill autoresearch hanya dipakai untuk pola loop dalam/luar. Tanpa auto-commit, tanpa `/loop`, tanpa paper. Log tetap di `output/experiments/`.
- Eksperimen dijalankan lewat grup: `python -m src.kaggle.exp_cls <grup>` dan `python -m src.kaggle.exp_reg <grup>`. Grup putaran 2 semuanya diawali `r2_`. Selisih paired dicek dengan `python -m src.kaggle.summary cls|reg <ref>` atau `src.kaggle.cv.paired`.
- Satu run CV memakan 2–15 menit (15 fold paralel, 22 core). Jangan jalankan sklearn `LogisticRegression` pada fitur polinomial tanpa membatasi thread, karena menghabiskan semua core.
- `pytest` via `rtk` kadang diblokir Application Control. Pakai `rtk bypass python -m pytest`. Pesan `KeyError joblib_memmapping_folder` di nbconvert hanya warning.
- Skrip analisis sementara disimpan di scratchpad, bukan di repo.

### 13.3 Analisis error (OOF seed 0, model terbaik putaran 1)

**Klasifikasi** (OOF AUC 0,9883, log loss 0,136):
- Log loss terbagi rata antara `indeks_google = 1` (52%, AUC dalam segmen 0,977) dan `= 0` (48%, 0,963). Kolom NaN dan sentinel tidak jelas lebih buruk.
- 19 dari 20 error terburuk adalah prediksi yakin (p < 0,02 atau > 0,98) yang melawan arah `indeks_google`.
- Celah prep: thermometer hanya dibuat untuk kolom dengan > 32 nilai unik. 24 kolom hitungan dengan 3–32 nilai unik masuk model hanya sebagai satu suku linear.

**Regresi** (OOF RMSE 0,409):
- Target selalu integer, tapi pembulatan memperburuk (0,409 → 0,470).
- OLS per posisi exact in-sample (atribut lengkap) pun ~0,38–0,41 (GK 0,45). Artinya atribut ber-noise, rating bukan formula persis, dan baris dengan posisi diketahui sudah di lantai.
- Per segmen: posisi NaN 566 baris RMSE 0,584 (9% error kuadrat), GK 0,448, winger 0,433, reputasi 3–5 sekitar 0,55–0,63, `nilai_pasar` NaN 0,432 (16% error kuadrat).
- Per level prediksi: bias +0,11 sampai +0,21 di prediksi 75–80, −0,39 di atas 83. Ujung atas tidak linear.
- Aturan posisi untuk baris NaN (503 baris non-GK): soft mixing 0,598, maksimum dari 9 grup 0,763, top class classifier 0,697, oracle 0,319. Posisi tercatat adalah grup dengan rating tertinggi hanya di 68% baris. Jadi soft mixing tetap benar, dan perbaikan harus datang dari probabilitas posisi yang lebih baik.

### 13.4 Eksperimen regresi (urutan waktu)

1. **Imputer softmax from scratch (Q-04):** `SoftmaxRegressionGD` cocok dengan sklearn yang dikonvergenkan ketat (selisih probabilitas maks 3e-5, objektif sama). CV 0,40939 vs 0,40937 (+0,00001 ± 0,00002). C 0,3/3/10 tidak membantu, jadi C = 1 dipakai. Referensi baru `r2_sm_C1`.
2. **Screen input classifier (offline):** + kaki kiri dan build: RMSE baris NaN 0,598 → 0,594. Semua kolom numerik: log loss lebih baik tapi RMSE sama. Hanya 34 atribut skill: lebih buruk. 12 posisi lalu dijumlahkan ke grup: sama.
3. **Fitur dari analisis error:**
   - Slope terpisah untuk money hasil imputasi: −0,00128 ± 0,00042 (menang).
   - Thermometer 16 pada reaksi, potensi, ketenangan, usia, dan 3 kolom money: −0,00276 ± 0,00091 (menang).
   - Kiper dengan age/money/square sendiri: noise.
   - Pembulatan: +0,062 (jauh lebih buruk).
4. **Input classifier di CV penuh:** kaki + build −0,00032 ± 0,00018 (menang kecil). Semua numerik: noise.
5. **Kombinasi:**
   - Thermometer 16 + slope money imputasi = 0,40498 (gain menumpuk).
   - Lalu + classifier kaki/build = **0,40470** (`r2_t16_nanx_pf`, terbaik).
   - Yang tidak membantu: 8/12/32 bins, thermometer di semua kolom (0,414, overfit), thermometer di 5 atribut skill tambahan, L1 3e-4, slope imputasi untuk semua kolom.
6. **Run plateau** pada basis terbaik:
   - Lebih buruk: L2 1e-5 (+0,00072, dipakai sebagai hedge), L1 5e-5, ablation tanpa thermometer money.
   - Noise: L1 2e-4, reputasi × potensi/reaksi, tanpa age one-hot, thermometer untuk money imputasi.
   - Kiper dengan thermometer sendiri: tidak stabil (dua fold 0,627).
   - Hasil: 11 run tanpa gain, regresi **mentok**.
7. **Finalis dikonvergenkan** (n_iter 60000, tol 1e-9): CV 0,40470 (L1) dan 0,40542 (L2). Di full train GD berhenti di 6.590 / 8.275 iterasi, L2 cocok dengan normal equation (maks 2e-5), dan L1 menolkan 45 dari 499 bobot.

### 13.5 Eksperimen klasifikasi (urutan waktu)

1. **Shape untuk kolom low-cardinality** (`bins_min_unique`): +0,00058 ± 0,00011 (menang). Referensi baru `r2_thp15_mu10` (0,98863). Versi aditif juga naik +0,00073 dibanding submission 2 putaran 1.
2. **Pairs via score test (GA2M FAST, Lou et al. KDD 2013):** 30/60/105/200 pairs naik di mean, tapi variansi antar fold besar sehingga tidak lolos 2 SE. Ditolak.
3. **Tuning basis baru:** alpha 2e-3/5e-3, 24/48 bins, top-20 pairs, edge uniform, EN l1_ratio 0,2. Semuanya noise atau lebih buruk. Optimum datar di 32 bins, alpha 3e-3 sampai 5e-3.
4. **Near-duplicate:** blok konten dan "semua kolom kecuali 3" tidak punya duplikat sama sekali (kolom kontinu ber-jitter). Arah ditutup tanpa run.
5. **Interaksi dengan `indeks_google`:**
   - Salinan blok thermometer untuk `indeks_google = 1` (bentuk terpisah per grup) dengan pairs15: +0,00020 pada alpha 3e-3. Dikonfirmasi pada alpha 5e-3: +0,00025 ± 0,00017 (2,9 SE), gap tidak naik.
   - NaN × flag: noise.
6. **Aditif + bentuk per grup (tanpa pairs):** +0,00065 ± 0,00019 dibanding aditif biasa, dan setara dengan versi + pairs15. Alpha 3e-3 = **0,98899** (`r2_split_add_a3e-3`, terbaik terkonfirmasi). Alpha 1e-2 lebih buruk. Flag kedua (`domain_di_judul`) noise.
7. **Run plateau** pada basis terbaik:
   - +30/20/45 score-test pairs: +0,00034 ± 0,00033 / +0,00021 ± 0,00029 / +0,00037 ± 0,00037. Borderline dan tidak terkonfirmasi, tapi kandidat hedge.
   - Noise: bins untuk semua kolom non-biner, 48 bins.
   - Lebih buruk: split pakai `alamat_ip` sebagai kontrol (membuktikan gain spesifik `indeks_google`), EN, tanpa log1p.
   - Hasil: 11 run tanpa gain terkonfirmasi, klasifikasi **mentok**.
8. **Konvergensi dan shift:** kedua finalis berhenti di sekitar 4.400 dari 20.000 iterasi. KS kolom maksimum 0,026 / 0,034.

### 13.6 Konfigurasi final (versi terbaru, `src/kaggle/submit.py`)

```python
CLS_PREP = dict(bins=32, bins_mode="thermo", bins_min_unique=10, split_by="indeks_google", split_what="thermo")
FINAL["classification_1"] = dict(prep=CLS_PREP, model=dict(penalty="l2", alpha=3e-3, n_iter=20000))
FINAL["classification_2"] = dict(prep=dict(CLS_PREP, pairs_score=30, pairs_alpha=3e-3),
                                 model=dict(penalty="l2", alpha=3e-3, n_iter=20000))
# REG_PREP = konfigurasi putaran 1 + tambahan putaran 2:
#   pos_clf="scratch", pos_feats="attrs_cat", thermo=("reaksi","potensi","ketenangan","usia") + money, thermo_bins=16, money_nan_x=True
FINAL["regression_1"] = dict(prep=REG_PREP, model=dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9))
FINAL["regression_2"] = dict(prep=REG_PREP, model=dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9))
```

| File | Isi | CV | std | gap | vs putaran 1 (paired) | Public LB |
|---|---|---|---|---|---|---|
| `classification_1.csv` | aditif + bentuk per `indeks_google` | AUC 0,98899 | 0,0012 | +0,006 | +0,00094 ± 0,00044 | 0,98569 |
| `classification_2.csv` | sama + 30 score-test pairs | AUC 0,98934 | 0,0011 | +0,007 | +0,00128 ± 0,00047 | 0,98834 |
| `regression_1.csv` | GD L1 1e-4 | RMSE 0,40470 | 0,0060 | −0,018 | −0,00468 ± 0,00118 | 0,39971 |
| `regression_2.csv` | GD L2 1e-5 (hedge penalti) | RMSE 0,40542 | 0,0060 | −0,019 | −0,00447 ± 0,00118 | 0,40005 |

Alasan pilihan:
- Klasifikasi 1 adalah model terbaik yang terkonfirmasi dan paling sederhana. Klasifikasi 2 punya mean CV tertinggi tapi tidak terkonfirmasi lebih baik, jadi dipakai sebagai hedge interaksi.
- Regresi 1 punya CV terbaik. Regresi 2 adalah hedge penalti yang mempertahankan semua bobot.

Validasi lokal di satu split template (notebook): klasifikasi LR L2 AUC 0,9886. Regresi GD L1 RMSE 0,4055 (R² 0,9966), GD L2 0,4058.

**Risiko shift:** kecil.
- KS maksimum 0,026–0,034 (klasifikasi) dan 0,025 (regresi).
- `indeks_google` 0,536 di train vs 0,524 di test, sehingga rata-rata prediksi test 0,491 vs 0,502.
- Proporsi posisi NaN dan money NaN sama di train dan test.
- Clip [47, 91] mengenai 4 baris test.

### 13.7 Kode yang diubah atau ditambah

- `src/kaggle/models.py`: `SoftmaxRegressionGD` (L2, bias tidak dipenalti, Nesterov + restart, alpha = 1/(C·n) setara sklearn C, sumber Böhning 1992 dicantumkan).
- `src/kaggle/prep.py`:
  - `ClsPrep`: `bins_min_unique`, `bins_edges` (quantile/uniform), `pairs_score` + `pairs_alpha` (`_score_pairs`, sumber Lou et al. 2013), `split_what` (raw/thermo/nan), `split_by` bisa beberapa flag.
  - `RegPrep`: `pos_clf` (sklearn/scratch), `pos_C`, `pos_tol`, `pos_feats` (attrs/all, opsi `_cat`, lewat `_clf_matrix`), `thermo` (None = semua kolom), `thermo_bins`, `money_nan_x` (True atau "all"), `nan_x_thr`, `gk_x`.
  - Default lama tidak berubah.
- `src/kaggle/exp_cls.py`, `exp_reg.py`: grup `r2_*`, konstanta `TH10`, `SPA`, `L2C` (klasifikasi), `SM`, `TK`, `T16`, `TP` (regresi), dan opsi pembulatan di `make_fp`.
- `src/kaggle/submit.py`: `CLS_PREP`, `REG_PREP` putaran 2, dan `FINAL` baru.
- Tes: `test_softmax_matches_sklearn_multinomial` serta parameter baru untuk ClsPrep (split + pairs_score) dan RegPrep (scratch + thermo + money_nan_x). `python -m pytest`: **29 passed**.
- Builder kedua notebook: prosa Approach, Attribute Construction, Missing Values, target integer, Improvements, LR penalties, dan Error Analysis diperbarui ke putaran 2. `cv_table` memuat run `r2_*`. Plot bentuk menampilkan dua kurva per `indeks_google`. Key pipeline `lr_additive` diganti `lr_pairs`. Notebook dieksekusi dua kali: run pertama untuk membaca output nyata, run kedua setelah angka di prosa disesuaikan.

### 13.8 Dokumen yang diperbarui

- `output/experiments/classification_log.md` dan `regression_log.md`: section **Round 2** lengkap (analisis error, tiap cycle dengan CV, paired ± 2 SE, gap, keputusan, plateau check, final choice, dan public LB setelah upload).
- `docs/TODO.md`: K-01 sampai K-03 dan Q-04 (lihat §9).
- File ini.

### 13.9 Hasil upload (public LB, 30% test)

| File | Putaran 2 | Putaran 1 |
|---|---|---|
| classification_1 | 0,98569 | 0,98454 |
| classification_2 | **0,98834** | 0,98474 |
| regression_1 | **0,39971** | 0,39960 |
| regression_2 | 0,40005 | 0,39966 |

Interpretasi:
- Klasifikasi naik, dengan urutan yang sama seperti CV. Selisih sub 1 vs sub 2 di public (0,0027) masih dalam noise AUC public (sekitar ±0,003 untuk ~1.023 baris).
- Regresi sama dalam noise. Gain CV 0,0047 lebih kecil dari noise RMSE public (sekitar ±0,01 untuk ~1.657 baris). RMSE_norm ≈ 0,943.
- Keputusan: final selection kedua file per kompetisi. Tidak ada submission tambahan berdasarkan public LB (larangan leaderboard probing). Kaggle memakai skor private terbaik dari file yang dipilih.

### 13.10 Status akhir sesi

- Keempat CSV putaran 2 sudah di-upload user.
- Semua dokumen terkait sudah diperbarui.
- Commit putaran 2 belum dijalankan (perintah di §11).
- Riset Kaggle dinyatakan mentok untuk kedua task. Pekerjaan berikutnya ada di §12 (S-01 paling mendesak).

## 14. Putaran 3 (sesi chat 2026-11-18), kronologis

### 14.1 Tugas (via `/goal`)

Lanjutkan K-01 sampai K-03 putaran 3: dorong CV lokal klasifikasi dan regresi melewati FINAL putaran 2 sampai benar-benar mentok, wajib improve kedua task, ganti submission hanya jika menang nyata, lalu regenerasi notebook dan CSV. Aturan keras sama dengan §1 dan §13.1. Titik awal: klasifikasi `r2_split_add_a3e-3` 0,98899 (sub 1) dan `r2_spa_sc30` 0,98934 (sub 2); regresi `r2_t16_nanx_pf` 0,40470 (sub 1) dan L2 0,40542 (sub 2).

### 14.2 Cara kerja

- Skill autoresearch hanya dipakai untuk pola loop dalam/luar (tanpa auto-commit, `/loop`, atau paper). Grup eksperimen putaran 3 diawali `r3_`. Skrip analisis sementara disimpan di scratchpad.
- Satu grup klasifikasi dan satu grup regresi dijalankan paralel (dua kali 15 worker di 22 core). Satu run memakan 6–20 menit.
- Run PAT regresi sempat tercatat dengan nama `r3_pat_*` yang bentrok dengan run basis pattern. Tujuh baris itu di-rename ke `r3_pt_*` di `regression_results.jsonl` dan di `exp_reg.py` (isi baris tidak berubah).

### 14.3 Analisis error (OOF seed 0, FINAL putaran 2)

**Klasifikasi** (OOF AUC 0,9891):
- 36 dari 40 error terburuk melawan arah `indeks_google`.
- Segmen dengan loss tertinggi setelah split indeks: `formulir_login = 1` (557 baris) dan `judul_kosong = 1`.
- Kolom NaN hanya diisi median, padahal bisa diprediksi dari kolom yang lengkap: `panjang_url` R² 0,90, `rasio_digit_url` 0,71, `jumlah_garis_miring` 0,57, `usia_domain` 0,45.

**Regresi** (OOF RMSE 0,4041):
- 1.738 baris kehilangan `nilai_pasar` tapi punya `klausul_pelepasan` (log keduanya berkorelasi 0,991). Imputer lama tidak memakai klausul karena kolom itu juga punya NaN.
- Kiper dengan atribut GK NaN: RMSE 0,66–0,79.
- Bias di ujung atas masih ada (+0,33 untuk rating ≥ 85).
- Pemain usia 35+ RMSE 0,45, sedangkan age one-hot berhenti di 33.
- `potensi` bukan batas atas yang keras: clip prediksi ke potensi memperburuk RMSE dari 0,404 ke 0,491.

### 14.4 Eksperimen klasifikasi (urutan waktu)

1. **Penalti per blok** (`block_scale`: kolom dikali s, setara penalti alpha/s²) untuk salinan indeks, thermometer bersama, dan slope raw. Semuanya noise atau lebih buruk.
2. **Menstabilkan score-test pairs:**
   - 30 pairs dengan L2 4x di blok pair: +0,00032 ± 0,00011 vs sub 2 putaran 2 (menang).
   - L2 8x: **0,98975**, +0,00010 lagi.
   - Pairs per grup `indeks_google` dan stability selection lebih buruk. 60/100 pairs noise.
3. **Imputasi regresi kolom NaN** (`impute="linear"` / `"pattern"`):
   - Di model aditif hanya +0,0001.
   - Bersama pairs: +0,00021 ± 0,00012 → **0,98996** (`r3_sp3_imp`, terbaik). Produk dengan nilai median adalah interaksi palsu.
4. **Flag kedua** (`formulir_login`, `judul_kosong`), slope linear per grup indeks, alpha 4e-3: semuanya noise.
5. **Plateau:** 10 run setelah model terbaik tanpa gain > 2 SE, jadi klasifikasi **mentok**. Run-nya: alpha base model 5e-3/2e-3, pair 16x, 60 pairs, rank transform, `judul_kosong`, 48 bins, alpha 2e-3, imputasi linear, `bins_min_unique` 5.

### 14.5 Eksperimen regresi (urutan waktu)

1. **Imputasi berantai money:** −0,00830 ± 0,00084, gain tunggal terbesar sejak putaran 1. Imputasi terpisah untuk kiper −0,00062. Gabungan keduanya 0,39590.
2. **Satu regresi per pola missing** (pattern submodel, Mercaldo & Blume 2020): −0,00405 → 0,39184. Dengan kiper terpisah 0,39151.
   - Gain terbesar justru di baris tanpa money NaN (0,397 → 0,385). Thermometer money dipakai bersama oleh nilai asli dan nilai imputasi, jadi imputasi yang buruk membengkokkan bentuknya.
3. **Dari analisis error:**
   - Kuadrat di classifier posisi −0,00109 (screen offline: RMSE baris posisi NaN 0,584 → 0,567).
   - Tepi thermometer di persentil 97/99 −0,00104.
   - Age one-hot sampai 38 −0,00113.
   - Slope terpisah untuk baris dua-money-NaN: noise. Tanpa slope imputasi: +0,006 (jauh lebih buruk).
4. **Kombinasi:** `PGSTA` 0,38878. Plateau pertama memunculkan dua gain lagi:
   - Classifier memakai semua kolom numerik + kuadrat: −0,00053.
   - L1 2x di blok thermometer: −0,00014.
5. **PAT** (gabungan keduanya): **0,38811** (`r3_pt`).
6. **Plateau:** 11 run setelah PAT tanpa gain > 2 SE, jadi regresi **mentok**. Run-nya: penalti thermometer 3x, L1 2e-4, tepi 95/98/99,5, penalti blok kiper, slope split, 20 bins, thermometer untuk money imputasi, usia 16–40, reputasi × money, C classifier 3 / 0,3.

### 14.6 Konfigurasi final (versi terbaru, `src/kaggle/submit.py`)

```python
CLS_PAIRS = dict(CLS_PREP, pairs_score=30, block_scale={"pair": 0.35})
FINAL["classification_1"] = dict(prep=dict(CLS_PAIRS, impute="pattern"), model=dict(penalty="l2", alpha=3e-3, n_iter=20000))
FINAL["classification_2"] = dict(prep=CLS_PAIRS, model=dict(penalty="l2", alpha=3e-3, n_iter=20000))
# REG_PREP = putaran 2 + impute_chain="pattern", impute_gk=True, thermo_top=(0.97, 0.99), age_hi=38,
#            block_scale={"thr_": 0.5}, pos_feats="all_sq_cat"
FINAL["regression_1"] = dict(prep=REG_PREP, model=dict(penalty="l1", alpha=1e-4, n_iter=60000, tol=1e-9))
FINAL["regression_2"] = dict(prep=REG_PREP, model=dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9))
```

| File | Isi | CV | std | gap | vs putaran 2 (paired) | CV putaran 2 |
|---|---|---|---|---|---|---|
| `classification_1.csv` | 30 pairs (L2 8x) + imputasi per pola | AUC **0,98996** | 0,0011 | +0,006 | +0,00097 ± 0,00022 vs sub 1 | 0,98899 |
| `classification_2.csv` | sama, imputasi median | AUC 0,98975 | 0,0011 | +0,006 | +0,00041 ± 0,00017 vs sub 2 | 0,98934 |
| `regression_1.csv` | PAT, GD L1 1e-4 | RMSE **0,38811** | 0,0059 | −0,019 | −0,01659 ± 0,00099 vs sub 1 | 0,40470 |
| `regression_2.csv` | PAT, GD L2 1e-5 (hedge penalti) | RMSE 0,38912 | 0,0060 | −0,020 | −0,01629 ± 0,00106 vs sub 2 | 0,40542 |

Alasan pilihan:
- Klasifikasi 1 adalah model terbaik yang terkonfirmasi. Klasifikasi 2 adalah model terbaik kedua (juga terkonfirmasi lebih baik dari kedua file putaran 2), dipakai sebagai hedge jika imputasi kurang transfer ke test.
- Regresi 1 punya CV terbaik. Regresi 2 adalah hedge penalti yang mempertahankan semua bobot (−0,00101 ± 0,00027 di belakang sub 1).

Konvergensi di full train:
- Klasifikasi: 4.351 / 4.377 dari 20.000 iterasi.
- Regresi: L1 43.797 dan L2 15.265 dari 60.000 iterasi (berhenti di tol 1e-9). L2 cocok dengan normal equation (selisih prediksi maks 1,4e-4), dan L1 menolkan 65 dari 518 bobot.

**Risiko shift:** kecil.
- KS maksimum 0,034 untuk klasifikasi (1.237 kolom matriks) dan 0,025 untuk regresi (518 kolom).
- Rata-rata prediksi test klasifikasi 0,491 vs 0,502 di train, selaras dengan `indeks_google` 0,524 vs 0,536.
- Regresi: baris dengan kedua money NaN sedikit lebih banyak di test (1,25% vs 0,99%, sekitar 69 baris), dan itu segmen terlemah. Dampaknya paling banyak sekitar 0,001 RMSE.
- Clip [47, 91] mengenai 3 baris test.

### 14.7 Kode yang diubah atau ditambah

- `src/kaggle/prep.py`:
  - `ClsPrep`: `impute="linear"/"pattern"` (`_fit_impute`, `_fill`, nilai imputasi di-clip ke rentang train), `block_scale` (raw/thr/split/pair), `pairs_seg`, `pairs_stable` (stability selection), `rank_raw`, `split_what="thermo_raw"`.
  - `RegPrep`: `impute_chain` (True = berantai money, `"pattern"` = per pola), `impute_gk`, `money_nan_x="split"`, `thermo_top`, `block_scale` (diterapkan setelah `final_scale`), dan `pos_feats` dengan `_sq`.
  - Default lama tidak berubah: output FINAL putaran 2 direproduksi persis (selisih maks 0,0).
- `src/kaggle/exp_cls.py`, `exp_reg.py`: grup `r3_*`, konstanta `B3` (klasifikasi) serta `PT`, `PGS`, `PGSTA`, `PA`, `PAT` (regresi).
- `src/kaggle/submit.py`: `CLS_PAIRS`, `REG_PREP` putaran 3, dan `FINAL` baru.
- Tes: parameter baru di `tests/test_kaggle_prep.py` (ClsPrep pattern + block_scale, pairs_seg + pairs_stable; RegPrep pattern + gk + split + `_sq`) dan `test_reg_chain_imputation_uses_other_money_column`.
- Builder kedua notebook: prosa Approach, Missing Values (cek pemulihan nilai imputasi), Attribute Construction, Feature Scaling, Improvements, dan Error Analysis diperbarui ke putaran 3. `cv_table` memuat run `r3_*`, dan key pipeline `lr_pairs` diganti `lr_median`.

### 14.8 Dokumen yang diperbarui

- `output/experiments/classification_log.md` dan `regression_log.md`: section **Round 3** (analisis error, tiap cycle, plateau check, final choice).
- `docs/TODO.md`: K-01 sampai K-03.
- File ini.

### 14.9 Status akhir sesi

- Keempat CSV putaran 3 sudah di-upload user (hasil di §14.10). Final selection dipilih berdasarkan CV, bukan public LB.
- Commit putaran 3 belum dijalankan (user yang commit).

### 14.10 Hasil upload (public LB, 30% test)

| File | Putaran 3 | Putaran 2 | CV putaran 3 |
|---|---|---|---|
| classification_1 | **0,98805** | 0,98569 | 0,98996 |
| classification_2 | 0,98781 | 0,98834 | 0,98975 |
| regression_1 | **0,39733** | 0,39971 | 0,38811 |
| regression_2 | 0,39743 | 0,40005 | 0,38912 |

Interpretasi:
- **Klasifikasi:** urutan sub 1 > sub 2 sama dengan CV. Sub 1 naik 0,0024 dari sub 1 putaran 2. Sub 2 turun 0,0005 dari sub 2 putaran 2, sekitar 2 sd di bawah ekspektasi CV, tapi masih dalam noise AUC public.
- **Regresi:** urutan sama dengan CV dan keduanya lebih baik dari putaran 2. Tapi gain public (0,0024) jauh di bawah gain CV (0,0166, sd sekitar 0,0024 untuk 1.657 baris), sekitar 6 sd. Dari putaran 1 ke 3: CV −0,0213, public −0,0023.
- Fitur test tidak menunjukkan shift yang bisa menjelaskannya (laju NaN per kolom selisih ≤ 0,4 poin, korelasi log klausul–nilai 0,990 vs 0,991, KS maks 0,025). Penyebab belum diketahui: subset public mungkin tidak acak, error test lebih berekor, atau hubungan target–fitur di test sedikit berbeda.
- Temuan sampingan: 77 baris train dengan `nilai_pasar` atau `gaji` = 0 memburuk setelah imputasi berantai (OOF 0,45 → 0,67), karena nilai 0 dipakai sebagai prediktor. Test punya 29 baris seperti ini. Memperlakukan money 0 sebagai NaN belum diuji (ide putaran 4).

Keputusan:
- Tidak ada pilihan berdasarkan public LB (larangan leaderboard probing).
- Kaggle mengizinkan 3 final pick. Pilih berdasarkan CV: kedua file putaran 3 plus file dengan CV terbaik ketiga, yaitu sub 2 putaran 2 untuk klasifikasi (0,98934) dan sub 1 putaran 2 untuk regresi (0,40470). Keduanya bisa direproduksi dari commit `5523bec`. Pick ketiga regresi juga menjadi hedge jika gain putaran 3 tidak bertahan di private.

## 15. Putaran 4 (sesi chat 2026-11-19 sampai 2026-11-20), kronologis

### 15.1 Tugas (via `/goal`)

Lanjutkan K-01 sampai K-03 putaran 4: dorong CV lokal klasifikasi dan regresi melewati FINAL putaran 3 sampai benar-benar mentok, wajib improve kedua task, ganti submission hanya jika menang nyata, lalu regenerasi notebook dan CSV. Aturan keras sama dengan §1, §13.1, dan CONSTRAINT.md §1–3. Titik awal: klasifikasi `r3_sp3_imp` 0,98996 (sub 1) dan `r3_sc30_ps0.35` 0,98975 (sub 2); regresi `r3_pt` 0,38811 (sub 1) dan L2 1e-5 0,38912 (sub 2). Top 1 public klasifikasi 0,98856 (kita 0,98805) hanya motivasi, bukan target tuning.

### 15.2 Cara kerja

- Skill autoresearch hanya untuk pola loop dalam/luar (tanpa auto-commit, `/loop`, atau paper). Grup eksperimen diawali `r4_`. Skrip analisis sementara di scratchpad.
- Satu grup klasifikasi dan satu grup regresi jalan paralel. Satu run memakan 15–30 menit. Output `exp_*` sekarang dijalankan dengan `python -u` supaya log tidak ter-buffer.
- Sesi sempat dijeda atas permintaan user (CPU penuh). Antrean dihentikan setelah run yang sedang jalan selesai, lalu dilanjutkan esok paginya.
- Kode baru dicek dulu: keempat CSV putaran 3 direproduksi persis oleh kode putaran 4 (selisih maksimum 0,0).

### 15.3 Analisis error (OOF 3 seed, FINAL putaran 3)

**Klasifikasi** (OOF AUC 0,9900):
- `indeks_google = 1` justru grup yang 83% phishing. Baris yang melawan arah ini (1.152 baris, 14%) membawa 60% log loss dan 59% pasangan salah urut.
- 34 baris salah dengan yakin di ketiga seed (17% pasangan salah urut). Rata-ratanya lebih mirip kelas lawan, jadi kemungkinan noise label.
- Baris dengan NaN tidak lebih buruk. Score-test pairs ternyata sudah dipilih setelah imputasi sejak putaran 3.

**Regresi** (OOF RMSE 0,3882):
- Error tidak berekor (kurtosis 0,54). Gain putaran 3 stabil per fold: dua langkah besar memperbaiki semua 15 fold.
- Jarak tetangga terdekat test→train sama dengan val→train, jadi tidak ada near-duplicate yang menjelaskan selisih gain public putaran 3.
- Semua atribut skill integer. Di baris lengkap, OOF sudah di bawah batas OLS per posisi, jadi ruang perbaikan hanya di segmen lemah: money nol (77 baris, 0,725), `level_liga` NaN (61), dua money NaN (128, bias +0,16), posisi NaN (503, 0,521), kiper dengan atribut GK NaN (51, 0,683), prediksi > 78 (residual berkorelasi dengan usia, reaksi, potensi).

### 15.4 Eksperimen regresi (urutan waktu)

1. **Money nol sebagai NaN** (`money_zero_nan`): −0,00627 ± 0,00087, semua fold membaik. Dua pertiga gain ada di baris lain: 66 baris nilai nol semuanya tanpa klausul, sehingga klausul imputasinya diekstrapolasi dari log 0 dan membengkokkan slope imputasi klausul.
2. **Screen offline:** classifier posisi baru (produk 12 atribut, thermometer) tidak membantu, sedangkan oracle 0,30. Imputasi atribut GK meleset 2,66 poin, cukup menjelaskan RMSE 0,68. Tidak ada outlier money lain, dan lonjakan usia 25 tidak bermasalah. Arah posisi NaN dan kiper ditutup.
3. **Koefisien bervariasi** (`thermo_x`: bit thermometer a × kolom b terstandar, Hastie dan Tibshirani 1993):
   - Slope usia bervariasi menurut potensi dan reaksi: −0,00183 ± 0,00048.
   - Ditambah slope potensi/reaksi menurut usia, potensi × reaksi, dan slope usia menurut money: total −0,00210 ± 0,00071 (`TXA`, 8 pasangan).
   - Reputasi menurut level: lebih buruk.
4. **Seleksi otomatis** (`thermo_x_k`, score test pada residual ridge di fold train): 4 pasangan −0,00076 ± 0,00039. Di full train pasangan yang terpilih adalah bit usia × `akselerasi`, `posisi_mental`, `tendangan_voli`, `penyelesaian`. 8 pasangan lebih buruk.
5. **L1 2e-4:** −0,00037 ± 0,00031, gap mengecil → **0,37678** (`r4_k4_l1_2e-4`, terbaik). L1 3e-4 dan 5e-5 lebih buruk. L2 terbaik adalah 1e-5 (3e-5 dan 1e-4 lebih buruk).
6. **Noise atau lebih buruk:**
   - Intercept dua-money-NaN (dua kali noise), thermometer imputasi, 20 bins, tepi bawah 1/3%, L1 3x di blok thermometer (setara L1 2e-4), bit usia × money, 6 pasangan.
   - Ablation tepi atas dan input money di classifier sama-sama lebih buruk, jadi fitur putaran 3 tidak rapuh.
7. **Plateau:** 11 run setelah model terbaik tanpa gain > 2 SE → regresi **mentok**.

### 15.5 Eksperimen klasifikasi (urutan waktu)

1. **Opsi baru di `ClsPrep`:** `pairs2_pool`/`pairs2_k` (tahap pair kedua dengan score test di atas model yang sudah punya 30 pair), `thr_imp`, `split_what="thermo_pair"`, dan `block_l1` (`l1_ratio` per kolom di `LogisticRegressionGD`).
2. **Siklus 1–3:**
   - NaN × kolom lebih buruk, thermometer khusus imputasi noise, L1 di blok pair lebih buruk, EN seluruh model setara dengan gap lebih kecil, L1 pilih 100 pair lebih buruk.
   - Bit × bit (kuadran) +0,00005, bobot pair per grup `indeks_google` noise.
   - **Bit thermometer × kolom** (koefisien bervariasi) naik terus: 30 +0,00011, 60 +0,00019, 100 +0,00027, 150 +0,00034 (`P150` 0,99030). 200 dan 300 noise.
3. **Tuning `P150`:**
   - Base model score test dengan alpha 5e-3 untuk kedua tahap: +0,00015 ± 0,00013 (`PA5` 0,99046).
   - Di atas PA5, 200 produk: +0,00008 ± 0,00003 (`PB` 0,99053).
4. **Di atas PB:** EN l1_ratio 0,05 setara (+0,00003 ± 0,00009), gap 0,0062 vs 0,0068, dan bobot lebih jarang. Menurut aturan "setara → gap dan kompleksitas lebih kecil", ini jadi sub 1 (`r4_pb_en`, **0,99056**). Imputasi median 0,99037 tetap lebih baik dari kedua file putaran 3, jadi dipakai sebagai hedge sub 2.
5. **Plateau:** 10 run setelah PB tanpa gain > 2 SE (alpha, EN 0,1, 300 produk, 45 pair, median, 48 bins, alpha base 1e-2, dll.) → klasifikasi **mentok**.

### 15.6 Konfigurasi final (versi terbaru, `src/kaggle/submit.py`)

```python
CLS_POOL = dict(CLS_PAIRS, impute="pattern", pairs_alpha=5e-3, pairs2_pool="thr", pairs2_k=200,
                block_scale={"pair": 0.35, "pair2": 0.35})
FINAL["classification_1"] = dict(prep=CLS_POOL, model=dict(penalty="elasticnet", alpha=3e-3, l1_ratio=0.05, n_iter=20000))
FINAL["classification_2"] = dict(prep=dict(CLS_POOL, impute="median"), model=dict(penalty="l2", alpha=3e-3, n_iter=20000))
# REG_PREP = putaran 3 + money_zero_nan=True, thermo_x=(8 pasangan), thermo_x_k=4
FINAL["regression_1"] = dict(prep=REG_PREP, model=dict(penalty="l1", alpha=2e-4, n_iter=60000, tol=1e-9))
FINAL["regression_2"] = dict(prep=REG_PREP, model=dict(penalty="l2", alpha=1e-5, n_iter=60000, tol=1e-9))
```

| File | Isi | CV | std | gap | vs putaran 3 (paired) | CV putaran 3 |
|---|---|---|---|---|---|---|
| `classification_1.csv` | + base alpha 5e-3 + 200 produk bit × kolom, EN 5% L1 | AUC **0,99056** | 0,0011 | +0,0062 | +0,00059 ± 0,00017 vs sub 1 | 0,98996 |
| `classification_2.csv` | sama, imputasi median, L2 | AUC 0,99037 | 0,0011 | +0,0068 | +0,00062 ± 0,00017 vs sub 2 | 0,98975 |
| `regression_1.csv` | + money nol NaN + 12 pasangan koefisien bervariasi, GD L1 2e-4 | RMSE **0,37678** | 0,0060 | −0,0216 | −0,01132 ± 0,00086 vs sub 1 | 0,38811 |
| `regression_2.csv` | sama, GD L2 1e-5 (hedge penalti) | RMSE 0,37927 | 0,0059 | −0,0271 | −0,00985 ± 0,00116 vs sub 2 | 0,38912 |

Konvergensi di full train:
- Klasifikasi: 4.139 / 4.349 dari 20.000 iterasi. EN menolkan 404 dari 1.437 bobot.
- Regresi: L1 28.356 dan L2 11.379 dari 60.000 iterasi. L2 cocok dengan normal equation (selisih prediksi maks 7,1e-5), dan L1 menolkan 158 dari 724 bobot.

**Risiko shift:** kecil.
- KS maksimum 0,034 untuk klasifikasi (1.437 kolom matriks) dan 0,030 untuk regresi (724 kolom).
- Rata-rata prediksi test klasifikasi 0,492 vs 0,502 di train, selaras dengan `indeks_google` 0,524 vs 0,536.
- Regresi: baris money nol 0,60% vs 0,53%. Baris dua money hilang (setelah nol→NaN) 1,51% vs 1,61%, lebih dekat dari sebelumnya.
- Gap train-val regresi naik (−0,019 → −0,022) karena kolom koefisien bervariasi. Itu sebabnya L1 digandakan.

**Tiga final pick per kompetisi menurut CV:** kedua file putaran 4 plus sub 1 putaran 3 (klasifikasi 0,98996, regresi 0,38811), yang sudah di-upload.

### 15.7 Kode yang diubah atau ditambah

- `src/kaggle/prep.py`:
  - `ClsPrep`: `pairs2_pool` (`thr`, `nan`, `thr_nan`, `thr_best`, `thr2`), `pairs2_k`, `_score_pairs2`, `_bit`, `thr_imp`, `split_what="thermo_pair"`, dan `kinds_` (blok per kolom).
  - `RegPrep`: `money_zero_nan`, `nan_both`, `thermo_x`, `thermo_x_k` (`_score_thermo_x`).
  - Default lama tidak berubah.
- `src/kaggle/models.py`: `l1_ratio` boleh berupa vektor per kolom (untuk skalar hasilnya identik).
- `src/kaggle/exp_cls.py`:
  - `make_fp` mendukung `block_l1`.
  - Grup `r4_a` sampai `r4_i`, dengan konstanta `P150`, `PA5`, `PB`.
- `src/kaggle/exp_reg.py`: grup `r4_*`, dengan konstanta `Z0`, `TX`, `TXA`, `TK4`.
- `src/kaggle/submit.py`: `CLS_POOL`, `REG_PREP` putaran 4, dan `FINAL` baru.
- Tes:
  - `test_logreg_per_column_l1_ratio`.
  - Parameter ClsPrep baru (`pairs2_pool="thr_nan"`, `thr_imp`) dan RegPrep (`money_zero_nan`).
  - `test_reg_thermo_x_score_selection`.
- Builder kedua notebook:
  - Prosa Approach, Missing Values, Attribute Construction, Feature Scaling, dan Improvements diperbarui ke putaran 4, dan `cv_table` memuat run `r4_*`.
  - Model EN di notebook klasifikasi sekarang EN yang disubmit (alpha 3e-3, 5% L1).
  - L1 di notebook regresi 2e-4.

### 15.8 Dokumen yang diperbarui

- `output/experiments/classification_log.md` dan `regression_log.md`: section **Round 4** (analisis error, siklus 1–6, plateau check, final choice).
- `docs/TODO.md`: K-01 sampai K-03.
- File ini.

### 15.9 Status akhir sesi

- Keempat CSV berubah dan perlu di-upload ulang oleh user. Final selection dipilih berdasarkan CV, bukan public LB.
- Commit putaran 3 dan 4 belum dijalankan (user yang commit).
