# UAS Pembelajaran Mesin Gasal 2026/2027 — Preferensi Belajar & Prediksi IPK

Proyek kelompok: **Proyek A (Klasifikasi)** dan **Proyek B (Regresi IPK)** memakai framework **Felder–Silverman**
(32 item Likert 1–5) dari dataset survei hasil UTS.

| Proyek | Target | Model dibandingkan | Model tersimpan |
|---|---|---|---|
| A — Klasifikasi | Active / Reflective / Setara (sumbu Active–Reflective) | SVM, Random Forest Classifier | `Model_klasifikasi.joblib` |
| B — Regresi | IPK numerik (skala 4.0) | Linear Regression, Random Forest Regressor (+ baseline rerata) | `Model_regresi.joblib` |

## Struktur berkas
```
app.py                       # aplikasi Streamlit (tab Klasifikasi & tab Regresi)
requirements.txt             # dependencies
Model_klasifikasi.joblib     # pipeline klasifikasi (imputer + scaler + model)
Model_regresi.joblib         # pipeline regresi
Mapping_fitur_FS.csv         # teks 32 item (fs_q01..fs_q32) untuk form aplikasi
info_model_*.json            # ringkasan metrik test yang ditampilkan aplikasi
Notebook_A_Klasifikasi.ipynb # EDA → preprocessing → label → training → evaluasi
Notebook_B_Regresi_IPK.ipynb # EDA → preprocessing → target IPK → training → evaluasi
Dataset_klasifikasi.csv      # 32 fitur + y (tanpa identitas)
Dataset_regresi.csv          # 32 fitur + ipk (tanpa identitas)
```

## Menjalankan aplikasi secara lokal
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Aplikasi memuat model dari berkas `.joblib` (tanpa training ulang), tidak meminta identitas, dan tidak menyimpan jawaban.
Versi `scikit-learn` dikunci (`==`) karena berkas `.joblib` hanya dijamin kompatibel dengan versi yang dipakai saat training.

## Menjalankan ulang notebook
Letakkan `KelpML_survey_prepared.csv` dan `KelpML_data_dictionary.xlsx` (data UTS) di folder yang sama dengan notebook,
lalu jalankan *Run All* (`random_state = 42`). Notebook A menghasilkan `Dataset_klasifikasi.csv`, `Model_klasifikasi.joblib`,
`Mapping_fitur_FS.csv`; Notebook B menghasilkan `Dataset_regresi.csv` dan `Model_regresi.joblib`. Jalankan Notebook A
terlebih dahulu karena Notebook B memakai `Mapping_fitur_FS.csv` untuk EDA.

## Deploy ke Streamlit Community Cloud
1. Buat repository GitHub berisi `app.py`, `requirements.txt`, kedua `.joblib`, `Mapping_fitur_FS.csv`, dan `info_model_*.json`
   (data mentah UTS **jangan** di-commit — lihat `.gitignore`).
2. Masuk ke share.streamlit.io → *New app* → pilih repository, branch, dan `app.py` sebagai *main file* → *Deploy*.
3. Salin tautan aplikasi dan repository ke `anggota_dan_tautan.txt` dan laporan.

## Catatan interpretasi
- Klasifikasi: label dihitung dari item yang sama dengan fitur, sehingga model meniru aturan skoring; bukan bukti kebenaran teori gaya belajar.
- Regresi: model hanya memeriksa hubungan statistik jawaban survei dengan IPK; bukan sebab-akibat. Pada data uji, model tidak lebih baik dari prediksi rerata.
- Prediksi IPK bukan nilai resmi dan bukan jaminan akademik.
