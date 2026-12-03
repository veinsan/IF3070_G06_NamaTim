# Implementasi Algoritma Pembelajaran Mesin (IF3070 G06 NamaTim)

Kumpulan algoritma *supervised learning* yang ditulis dari nol dengan NumPy untuk Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027. Repositori ini juga memuat perbandingan setiap algoritma dengan scikit-learn dan *notebook* yang mereproduksi submisi kelompok G06 NamaTim untuk dua kompetisi Kaggle.

## Persoalan

Spesifikasi tugas meminta setiap kelompok mengimplementasikan sendiri algoritma *supervised learning*, membuktikan bahwa hasilnya setara dengan scikit-learn, lalu memakainya pada dua kompetisi Kaggle berikut.

| Tugas | Kompetisi | Target | Metrik |
| --- | --- | --- | --- |
| Klasifikasi | [Tugas Besar 2 IF3070: Klasifikasi Phishing](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027) | Peluang sebuah URL merupakan *phishing* | ROC AUC |
| Regresi | [Tugas Besar 2 IF3070: Prediksi Bola](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027) | *Overall rating* pemain sepak bola | RMSE |

Skor Kaggle saja tidak menunjukkan dari mana sebuah prediksi berasal. Karena itu, kode di repositori ini menulis ulang kedua berkas submisi dari data mentah, dan *notebook* final berhenti dengan galat jika berkas yang dihasilkan tidak identik dengan berkas yang diunggah.

## Fitur utama

- Lima algoritma ditulis hanya dengan NumPy di `src/models/`.

  | Algoritma | Berkas | Bonus |
  | --- | --- | --- |
  | Decision Tree Learning (C4.5) | `src/models/decision_tree.py` | Gambar pohon dengan *top-N* cabang (`src/viz/tree_plot.py`) |
  | Logistic Regression dengan L1, L2, dan Elastic Net | `src/models/logistic_regression.py` | Video kontur *log loss* (`src/viz/logloss_video.py`) dan *optimizer* Adam |
  | Naive Bayes | `src/models/naive_bayes.py` | Graf fitur-kelas (`src/viz/nb_graph.py`) dan Naive Bayes berbobot atribut dengan L-BFGS (`src/models/weighted_naive_bayes.py`) |
  | Linear Regression dengan *batch* dan *mini-batch gradient descent*, L2, dan L1 | `src/models/linear_regression.py` | Akselerasi Nesterov |
  | KNN dengan jarak Euclidean, Manhattan, dan Minkowski | `src/models/knn.py` | |

- Setiap model dapat disimpan dan dimuat kembali melalui `src/models/base.py`.
- Setiap model dibandingkan dengan padanannya di scikit-learn. scikit-learn hanya dipakai di luar `src/models/`, yaitu untuk model pembanding, praproses, dan metrik.
- *Pipeline* Kaggle di `src/kaggle/` menangani pembersihan data, transformasi, seleksi fitur, PCA, dan validasi silang.
- *Notebook* klasifikasi memuat bonus *cost-sensitive classification* untuk KNN, Logistic Regression, dan Naive Bayes.
- Kedua *notebook* final menulis ulang berkas submisi dan mencocokkan SHA-256-nya dengan berkas yang diunggah ke Kaggle.

## Hasil

Sesuai jawaban asisten pada 3 Desember 2026, setiap submisi berasal dari satu model *from scratch*, yaitu KNN, DTL, Logistic Regression, Naive Bayes, atau Linear Regression. Submisi tidak memakai *ensemble*, SVM, atau model kedua yang mengoreksi maupun mengalibrasi prediksi.

| Tugas | Model final | Validasi silang (5-*fold*, diulang 3 kali) | *Public leaderboard* |
| --- | --- | --- | --- |
| Klasifikasi | `FinalKNN` (`src/kaggle/final_cls.py`). Satu KNN dengan k = 91, suara berbobot (1 / (1 + d))^8, dan jarak Manhattan pada fitur yang sudah ditransformasi log, diimputasi median, dan distandardisasi. Bobot fiturnya dipelajari dengan NCA pada data latih. | AUC 0,99037 | AUC 0,99110 |
| Regresi | `FinalLinReg` (`src/kaggle/final_reg.py`). Linear Regression putaran 5b (*gradient descent* dengan L1) pada log nilai uang, fitur interaksi, dan kode termometer. Praprosesnya memakai regresi imputasi dan pengklasifikasi posisi. Prediksinya adalah rata-rata rating bulat di dalam rentang `potensi`. | RMSE 0,35770 | RMSE 0,35256 |

![Kurva ROC lima pengklasifikasi pada data validasi](output/classification/all_roc_validation.png)

Kurva ROC pada data validasi klasifikasi. KNN final dan Logistic Regression Elastic Net berada di atas C4.5 dan Naive Bayes.

![Prediksi dan residu Linear Regression from scratch dibandingkan dengan Lasso scikit-learn](output/regression/linreg_pred_vs_actual_residuals.png)

Prediksi terhadap rating sebenarnya beserta residunya, untuk Linear Regression *from scratch* (kiri) dan Lasso scikit-learn (kanan).

Gambar lainnya ada di `output/classification/`, `output/regression/`, dan `output/eda/`. Video kontur *log loss* ada di `output/classification/logreg_loss_contour.mp4`. Catatan setiap putaran eksperimen ada di `output/experiments/classification_log.md` dan `output/experiments/regression_log.md`. Penjelasan lengkapnya ada di [laporan](docs/Laporan_IF3070_G06_NamaTim.pdf).

## Teknologi dan alasannya

| Teknologi | Peran dan alasan |
| --- | --- |
| Python 3.13 | Bahasa pemrograman seluruh kode dan *notebook*. |
| NumPy | Satu-satunya pustaka di dalam `src/models/`. Spesifikasi meminta algoritma ditulis sendiri, dan NumPy cukup untuk operasi matriksnya. |
| pandas | Membaca berkas CSV Kaggle dan mengolah tabel di *pipeline* serta *notebook*. |
| scikit-learn | Model pembanding yang diminta spesifikasi, ditambah praproses dan metrik di luar `src/models/`. |
| SciPy | Pengelompokan hierarkis korelasi dan matriks jarak pada eksplorasi data di *notebook*. |
| matplotlib | Semua gambar dan video kontur *log loss*. |
| threadpoolctl | Membatasi jumlah *thread* BLAS saat KNN final dilatih ulang sehingga berkas submisi tetap identik byte demi byte. |
| Jupyter | Format *notebook* final yang diminta spesifikasi. |
| pytest | Uji dasar untuk setiap model dan *pipeline* Kaggle. |

## Instalasi dan cara menjalankan

Semua perintah dijalankan dari akar repositori.

1. Pasang Python 3.13.
2. Buat *virtual environment*, lalu pasang pustakanya.

   ```bash
   python -m venv .venv
   .venv\Scripts\activate             # Windows
   source .venv/bin/activate          # Linux atau macOS
   pip install -r requirements.txt
   ```

3. Unduh `train.csv`, `test.csv`, dan `sample_submission.csv` dari tab Data di setiap kompetisi, lalu letakkan di `data/`.

   ```text
   data/
     t2-if3070-c-2026-2027/   train.csv, test.csv, sample_submission.csv
     t2-if3070-r-2026-2027/   train.csv, test.csv, sample_submission.csv
   ```

   Folder `data/` diabaikan Git sehingga berkas kompetisi tidak ikut tersebar, sesuai aturan Kaggle.

4. Jalankan pengujian.

   ```bash
   pytest
   ```

5. Jalankan setiap *notebook* final dari *kernel* baru, baik lewat Jupyter dengan "Restart and run all" maupun lewat baris perintah.

   ```bash
   jupyter nbconvert --to notebook --execute --inplace src/notebook_classification.ipynb
   jupyter nbconvert --to notebook --execute --inplace src/notebook_regression.ipynb
   ```

   Setiap *notebook* menyimpan gambar ke `output/classification/` atau `output/regression/`, model ke `output/models/`, dan berkas submisi ke `output/submissions/` (`classification_final.csv` dan `regression_final.csv`). Bagian Kaggle Submission membandingkan SHA-256 berkas tersebut dengan nilai di `output/submissions/submitted.json` dan berhenti dengan galat jika keduanya berbeda. Jadi, *notebook* yang selesai tanpa galat membuktikan bahwa submisi dapat direproduksi.

   Pada CPU 22 inti, *notebook* regresi selesai dalam sekitar 30 menit dan *notebook* klasifikasi dalam sekitar 75 hingga 105 menit. Waktu terlama dipakai untuk Logistic Regression versi kuliah, seleksi fitur *score test* untuk Logistic Regression, dan validasi silang model final.

Kedua berkas submisi juga dapat ditulis tanpa *notebook*.

```bash
python -m src.kaggle.submit_final cls
python -m src.kaggle.submit_final reg
```

*Notebook* final dibuat oleh skrip pembangunnya. Untuk mengubah isinya, sunting `src/build_notebook_classification.py` atau `src/build_notebook_regression.py`, lalu jalankan skrip itu untuk membangun ulang *notebook*.

## Struktur repositori

```text
src/models/                          algoritma versi kuliah (hanya NumPy)
src/viz/                             gambar pohon, video log loss, graf Naive Bayes
src/kaggle/                          pipeline Kaggle: praproses, validasi, model final, skrip eksperimen
src/build_notebook_classification.py pembangun notebook klasifikasi final
src/build_notebook_regression.py     pembangun notebook regresi final
src/notebook_classification.ipynb    notebook klasifikasi final
src/notebook_regression.ipynb        notebook regresi final
tests/                               pengujian pytest
output/                              gambar, berkas submisi, dan catatan eksperimen
docs/                                laporan akhir (PDF)
data/                                data Kaggle, diabaikan Git
```

## Pembagian tugas

| Nama | NIM | Tugas |
| --- | --- | --- |
| Mishael Gilland | 18224005 | Decision Tree Learning (C4.5), mencakup algoritma inti, penanganan nilai kosong, pengendalian *overfitting*, simpan dan muat, serta perbandingan dengan scikit-learn. Bonus gambar pohon *top-N*. Bagian DTL di laporan. Rilis dan pengumpulan di Edunex. |
| Irghi Satya Priangga | 18224041 | Logistic Regression, mencakup algoritma inti, L1, L2, Elastic Net, simpan dan muat, serta perbandingan dengan scikit-learn. Bonus video kontur dan lintasan *log loss*. Bonus algoritma optimasi. Bagian Logistic Regression di laporan. Formulir penggunaan AI generatif dan bagian pembagian tugas. |
| Levina Nathania Bunardi | 18224057 | Naive Bayes, mencakup algoritma inti, simpan dan muat, serta perbandingan dengan scikit-learn. Bonus graf fitur-kelas, algoritma optimasi, dan *cost-sensitive classification*. Bagian Naive Bayes dan *cost-sensitive* di laporan. Penyusunan laporan dan ekspor PDF. |
| Tiara Kusuma Wardhani | 18224059 | Linear Regression, mencakup algoritma inti, L2 dan L1, pembanding *normal equation*, simpan dan muat, serta perbandingan dengan tiga model scikit-learn beserta grafiknya. Bonus algoritma optimasi. Bagian Linear Regression di laporan. `README.md` dan kurasi `output/`. |
| Riantama Putra | 18224061 | Kerangka repositori dan fungsi simpan dan muat bersama. EDA, pembersihan, transformasi, seleksi fitur, PCA, dan kerangka validasi. Kaggle klasifikasi dan regresi, submisi, serta reproduksibilitas. Penyusunan *notebook* final. KNN beserta perbandingannya dengan scikit-learn (SVM sempat dibuat, lalu dihapus setelah jawaban asisten). Bagian persoalan, praproses, Kaggle, dan KNN di laporan. |
