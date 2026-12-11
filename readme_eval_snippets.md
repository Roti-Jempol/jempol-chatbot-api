## Distribusi Dataset Intent

Total data latih: **573** baris | Total data uji terpisah: **60** baris.

| Intent        |   Jumlah (Train) | Persentase   |
|:--------------|-----------------:|:-------------|
| pemesanan     |              110 | 19.2%        |
| keluhan       |              110 | 19.2%        |
| tanya_produk  |              109 | 19.0%        |
| rekomendasi   |              109 | 19.0%        |
| di_luar_topik |               70 | 12.2%        |
| info_toko     |               65 | 11.3%        |


## Perbandingan 4 Konfigurasi Model

| model                                       |   CV macro-F1 (train) |   Test akurasi |   Test macro-F1 |
|:--------------------------------------------|----------------------:|---------------:|----------------:|
| A: TF-IDF kata + LogReg                     |                 0.885 |          0.867 |           0.861 |
| B: TF-IDF kata+char + LogReg                |                 0.894 |          0.95  |           0.949 |
| C: TF-IDF kata+char + LinearSVC (kalibrasi) |                 0.889 |          0.933 |           0.931 |
| D: TF-IDF kata + NaiveBayes                 |                 0.835 |          0.833 |           0.825 |


**Model terpilih:** `B: TF-IDF kata+char + LogReg` (versi `scikit-learn==1.6.1`).


## Hyperparameter Tuning (`C` pada Model B)

|     C |   CV Akurasi |   CV Macro-F1 |   Test Akurasi |   Test Macro-F1 |
|------:|-------------:|--------------:|---------------:|----------------:|
|  0.25 |       0.8918 |        0.8839 |         0.9    |          0.8954 |
|  0.5  |       0.9005 |        0.8916 |         0.95   |          0.949  |
|  1    |       0.9023 |        0.8928 |         0.95   |          0.949  |
|  2    |       0.904  |        0.8943 |         0.95   |          0.949  |
|  5    |       0.904  |        0.8939 |         0.95   |          0.949  |
| 10    |       0.904  |        0.8943 |         0.95   |          0.949  |
| 20    |       0.904  |        0.8943 |         0.9667 |          0.9666 |


## Penanganan Ketidakseimbangan Kelas (`class_weight`)

| class_weight   |   CV Macro-F1 |   CV F1 info_toko (n=65) |   CV F1 di_luar_topik (n=70) |   Test Macro-F1 |
|:---------------|--------------:|-------------------------:|-----------------------------:|----------------:|
| None           |        0.8941 |                    0.857 |                        0.813 |          0.9497 |
| balanced       |        0.8939 |                    0.87  |                        0.794 |          0.949  |


## Perbandingan `char_wb` N-gram

| char_wb ngram   |   CV Akurasi |   CV Macro-F1 |   Test Akurasi |   Test Macro-F1 |
|:----------------|-------------:|--------------:|---------------:|----------------:|
| (2, 4)          |       0.9058 |        0.896  |         0.95   |          0.949  |
| (2, 5)          |       0.904  |        0.8939 |         0.95   |          0.949  |
| (3, 5)          |       0.9058 |        0.8974 |         0.95   |          0.9506 |
| (3, 6)          |       0.9075 |        0.8992 |         0.9333 |          0.934  |


## Classification Report Model Terbaik

| Intent        |   Precision |   Recall |   F1-Score |   Support |
|:--------------|------------:|---------:|-----------:|----------:|
| di_luar_topik |        0.91 |      1   |       0.95 |        10 |
| info_toko     |        1    |      0.9 |       0.95 |        10 |
| keluhan       |        0.91 |      1   |       0.95 |        10 |
| pemesanan     |        1    |      1   |       1    |        10 |
| rekomendasi   |        1    |      1   |       1    |        10 |
| tanya_produk  |        0.89 |      0.8 |       0.84 |        10 |


## Uji 10 Pertanyaan di Luar Topik (Out-of-Scope)

| Pertanyaan                                                | Prediksi      |   Confidence | Status                     |
|:----------------------------------------------------------|:--------------|-------------:|:---------------------------|
| siapa presiden indonesia sekarang?                        | di_luar_topik |        0.94  | Ditolak (di_luar_topik)    |
| tolong buatin kode python untuk tugas kuliah              | di_luar_topik |        0.504 | Ditolak (di_luar_topik)    |
| cuaca samarinda hari ini hujan nggak?                     | di_luar_topik |        0.378 | Ditolak (di_luar_topik)    |
| resep cara bikin roti coklat keju di rumah gimana?        | di_luar_topik |        0.399 | Ditolak (di_luar_topik)    |
| lowongan kerja kasir di jempol bakery ada?                | di_luar_topik |        0.332 | Ditolak (di_luar_topik)    |
| omzet jempol bakery bulan lalu berapa ya?                 | di_luar_topik |        0.673 | Ditolak (di_luar_topik)    |
| sisa stok roti coklat keju di etalase tinggal berapa pcs? | tanya_produk  |        0.379 | Ditolak (di_luar_topik)    |
| harga roti di holland bakery lebih murah ya?              | tanya_produk  |        0.812 | Lolos sebagai tanya_produk |
| aku lagi galau putus cinta nih min                        | di_luar_topik |        0.662 | Ditolak (di_luar_topik)    |
| jual pulsa atau token listrik juga nggak?                 | tanya_produk  |        0.453 | Ditolak (di_luar_topik)    |


*Lampiran grafik:* `confusion_matrix.png`, `tuning_c_curve.png`
