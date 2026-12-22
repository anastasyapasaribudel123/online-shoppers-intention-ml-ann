# Online Shoppers Purchase Intention Prediction

Proyek prediksi niat beli (`Revenue`) pengunjung *e-commerce* menggunakan perbandingan model klasifikasi klasik dan 10 variasi *Artificial Neural Network* (ANN) sebagai bagian dari UAS Mata Kuliah Sistem Digital & Produk/Jasa (SDPM).

**Identitas**
- **NIM:** 21S23017
- **Program Studi:** Manajemen Rekayasa, Institut Teknologi Del

## Ringkasan Dataset
- **Sumber:** Online Shoppers Intention Dataset (`12.330` baris, `18` kolom)
- **Target:** `Revenue` (`False`: 84,53% | `True`: 15,47%) — *imbalanced dataset*
- **Kualitas Data:** 0 *missing values*, 125 baris duplikat (1,01%)
- **Fitur yang Digunakan (`fitur_awal`):** 14 fitur numerik dan kategorikal (`Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `SpecialDay`, `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, `Weekend`). Fitur `PageValues`, `BounceRates`, dan `ExitRates` tidak disertakan pada pemodelan awal untuk mensimulasikan skenario fitur parsial (*pre-behavior*).

## Metodologi
1. **Data Splitting:** Stratified Train-Test Split 80:20 (`9.864` latih, `2.466` uji) dengan `random_state` terkunci.
2. **Preprocessing Pipeline:**
   - Numerik: `SimpleImputer` + `StandardScaler`
   - Kategorikal: `OneHotEncoder` (menghasilkan 72 fitur setelah transformasi)
   - Proses *fit* hanya dilakukan pada data latih untuk mencegah *data leakage*.
3. **Pemodelan Klasik (`class_weight="balanced"`):**
   - `DummyClassifier` (baseline)
   - `LogisticRegression`
   - `DecisionTreeClassifier`
   - `RandomForestClassifier`
4. **Eksperimen ANN (10 Variasi):**
   - Menguji *class weight*, *Dropout*, kedalaman *hidden layer*, *learning rate* (`0,0001`), regularisasi L2, jumlah neuron (`16`, `32`, `64`, `128`), *batch size* (`32`, `64`, `128`), dan *optimizer* (`Adam` vs `RMSprop`) dengan `EarlyStopping` (`restore_best_weights=True`).
5. **Verifikasi & Evaluasi Bisnis:**
   - *Manual forward propagation* menggunakan NumPy pada `model_ann9` untuk memvalidasi output Keras.
   - Analisis *error* (*False Positive* & *False Negative*) pada `model_ann_4` untuk mengukur risiko promosi salah sasaran dan peluang transaksi yang terlewat.

## Struktur Repositori
```text
├── 21S23017_UAS_SDPM_Digital_Jasa.ipynb
├── README.md
├── requirements.txt
└── docs/
    └── dokumen_teknis_21S23017.pdf
```

## Cara Menjalankan
1. Buka `21S23017_UAS_SDPM_Digital_Jasa.ipynb` di Google Colab atau Jupyter Notebook.
2. Pastikan pustaka di `requirements.txt` sudah terpasang:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan seluruh sel secara berurutan (*Run All*).

## Keterbatasan & Pengembangan Selanjutnya
- Menangani 125 baris duplikat secara eksplisit sebelum *stratified split*.
- Membandingkan performa model dengan dan tanpa fitur `PageValues`, `BounceRates`, dan `ExitRates`.
- Menyeragamkan *pipeline* `ANN10` agar menggunakan `class_weight` dan `EarlyStopping` yang sama seperti ANN 1–9.
- Menambahkan satu sel rekapitulasi metrik lintas seluruh model pada bagian akhir notebook.
