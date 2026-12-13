# Dashboard Prediksi Produksi Padi di Pulau Sumatera (1993–2020)

Dashboard interaktif berbasis **Streamlit** untuk memprediksi produksi padi per provinsi di Pulau Sumatera berdasarkan luas panen, faktor iklim, dan produksi tahun sebelumnya.

- **Mata Kuliah:** Pembelajaran Mesin
- **Mahasiswa:** Ikhsan (3-TI-C)
- **Model:** Multiple Linear Regression & Random Forest Regressor
- **URL Aplikasi:** *(Belum dideploy — akan diisi setelah deploy ke Streamlit Community Cloud)*

## Struktur Project

```text
padi-sumatera-dashboard/
├── app.py                              # Aplikasi utama Streamlit (6 halaman)
├── src/
│   ├── data_prep.py                    # Cleaning, feature engineering, encoding, split, scaling
│   └── models.py                       # Training LR & RF, metrik, importance, CV, baseline
├── data/
│   ├── Data_Tanaman_Padi_Sumatera.csv  # Dataset asli (224 baris, 8 provinsi, 1993-2020)
│   └── data_padi_clean.csv             # Dataset hasil cleaning
├── notebooks/
│   ├── Persiapan_Data_Padi_Sumatera.ipynb
│   └── Modelling_Evaluasi_Padi_Sumatera.ipynb
├── tests/
│   └── test_pipeline.py                # Pengujian otomatis pipeline & metrik
├── .streamlit/config.toml              # Konfigurasi tema Streamlit
├── requirements.txt                    # Dependensi Python (kompatibel Python 3.11)
└── README.md
```

## Ringkasan Metode

1. **Data Cleaning:** Memperbaiki data tidak valid (produktivitas < 1 ton/ha pada Riau 2006 dan Jambi 2007) menggunakan interpolasi linear per provinsi.
2. **Feature Engineering:** Membuat `Tahun_Relatif`, `Produksi_Lag1` per provinsi, `Kategori_Curah_Hujan` (tersil), dan *one-hot encoding* `Provinsi` (total 216 baris, 15 fitur).
3. **Pelatihan & Evaluasi:** Pembagian 80:20 (`random_state=42`, 172 latih / 44 uji) dengan `StandardScaler` yang di-*fit* hanya pada data latih. Model dilatih ulang saat aplikasi dimulai dengan `@st.cache_resource` agar kompatibel lintas versi `scikit-learn`.

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Push folder `padi-sumatera-dashboard/` ke repositori GitHub publik.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan klik **New app**.
3. Pilih repositori, branch `main`, main file path `app.py`, dan pilih **Python 3.11** di *Advanced settings*.
4. Klik **Deploy**.
