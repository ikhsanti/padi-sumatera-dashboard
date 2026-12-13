"""
Dashboard Streamlit: Prediksi Produksi Padi di Pulau Sumatera (1993-2020)
Mata Kuliah: Pembelajaran Mesin | Mahasiswa: Ikhsan (3-TI-C)
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_prep import (
    NUM_COLS,
    build_features,
    clean_data,
    load_raw_data,
    prepare_single_input,
    split_and_scale,
)
from src.models import train_and_evaluate

st.set_page_config(
    page_title="Prediksi Produksi Padi Sumatera",
    page_icon="🌾",
    layout="wide",
)


@st.cache_data
def muat_dan_siapkan_data():
    """Memuat dataset asli, membersihkan data, dan melakukan feature engineering."""
    df_raw = load_raw_data()
    df_clean, perbandingan_anomali = clean_data(df_raw)
    X, y, meta, feature_cols = build_features(df_clean)
    return df_raw, df_clean, perbandingan_anomali, X, y, meta, feature_cols


@st.cache_resource
def latih_semua_model():
    """Melatih ulang model LR dan RF saat aplikasi dimulai (kompatibel lintas versi)."""
    df_raw, df_clean, _, X, y, meta, feature_cols = muat_dan_siapkan_data()
    split_data = split_and_scale(X, y, meta)
    hasil_model = train_and_evaluate(df_raw, X, y, split_data)
    return split_data, hasil_model, feature_cols


df_raw, df_clean, perbandingan_anomali, X, y, meta, feature_cols = muat_dan_siapkan_data()
split_data, hasil_model, _ = latih_semua_model()

eval_df = hasil_model["eval_df"]
rf_test_row = eval_df[(eval_df["Model"] == "Random Forest") & (eval_df["Data"] == "Test")].iloc[0]
lr_test_row = eval_df[(eval_df["Model"] == "Linear Regression") & (eval_df["Data"] == "Test")].iloc[0]

# Sidebar informasi project
with st.sidebar:
    st.title("🌾 Padi Sumatera ML")
    st.markdown(
        """
        **Project Pembelajaran Mesin**  
        **Mahasiswa:** Ikhsan (3-TI-C)  
        **Dataset:** Produksi Padi Sumatera (1993–2020)  
        **Model:** Linear Regression & Random Forest
        """
    )
    st.divider()
    st.metric("Data Asli / Siap Model", f"{len(df_raw)} / {len(X)} baris")
    st.metric("Data Latih / Uji", f"{len(split_data['X_train'])} / {len(split_data['X_test'])} baris")
    st.metric("R² Uji Terbaik (RF)", f"{rf_test_row['R2']:.4f}")

st.title("🌾 Dashboard Prediksi Produksi Padi di Pulau Sumatera")
st.caption("Analisis Luas Panen dan Faktor Iklim (1993–2020) | Linear Regression vs Random Forest")

tab_beranda, tab_eda, tab_prep, tab_model, tab_pred, tab_kesimpulan = st.tabs(
    [
        "Beranda",
        "Eksplorasi Data",
        "Persiapan Data",
        "Hasil Model",
        "Prediksi Interaktif",
        "Kesimpulan & Keterbatasan",
    ]
)

# ==============================================================================
# 1. BERANDA
# ==============================================================================
with tab_beranda:
    st.subheader("Ringkasan Masalah & Tujuan")
    st.markdown(
        """
        Produksi padi di Pulau Sumatera dipengaruhi oleh faktor luas panen serta kondisi iklim tahunan
        (curah hujan, kelembapan, dan suhu rata-rata). Dashboard ini memindahkan alur kerja persiapan data,
        *feature engineering*, pelatihan, dan evaluasi model Machine Learning dari Google Colab ke aplikasi
        interaktif untuk memprediksi **Produksi padi (ton)** di 8 provinsi Pulau Sumatera.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Data Asli", f"{len(df_raw)} baris", f"{len(X)} baris setelah lag")
    col2.metric("Jumlah Provinsi", f"{df_clean['Provinsi'].nunique()} provinsi")
    col3.metric("Rentang Tahun", f"{int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())}")
    col4.metric(
        "R² Uji Model Terbaik (RF)",
        f"{rf_test_row['R2']:.4f}",
        f"MAE {rf_test_row['MAE']:,.0f} ton",
    )

    st.divider()
    st.subheader("Ringkasan Performa Model pada Data Uji (44 baris)")
    ringkas_uji = eval_df[eval_df["Data"] == "Test"][["Model", "MAE", "RMSE", "R2", "MAPE (%)"]].copy()
    st.dataframe(
        ringkas_uji.style.format(
            {"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2": "{:.4f}", "MAPE (%)": "{:.2f}%"}
        ),
        width="stretch",
        hide_index=True,
    )

# ==============================================================================
# 2. EKSPLORASI DATA
# ==============================================================================
with tab_eda:
    st.subheader("Eksplorasi Data Padi Sumatera")

    f_col1, f_col2 = st.columns([2, 1])
    semua_prov = sorted(df_clean["Provinsi"].unique())
    pilih_prov = f_col1.multiselect("Filter Provinsi", options=semua_prov, default=semua_prov)
    tahun_min_val, tahun_max_val = int(df_clean["Tahun"].min()), int(df_clean["Tahun"].max())
    pilih_tahun = f_col2.slider(
        "Rentang Tahun", min_value=tahun_min_val, max_value=tahun_max_val, value=(tahun_min_val, tahun_max_val)
    )

    df_filt = df_clean[
        (df_clean["Provinsi"].isin(pilih_prov))
        & (df_clean["Tahun"] >= pilih_tahun[0])
        & (df_clean["Tahun"] <= pilih_tahun[1])
    ].copy()

    st.write(f"Menampilkan **{len(df_filt)}** baris data hasil cleaning.")
    st.dataframe(
        df_filt.style.format(
            {
                "Produksi": "{:,.0f}",
                "Luas Panen": "{:,.0f}",
                "Curah hujan": "{:,.1f}",
                "Kelembapan": "{:.2f}",
                "Suhu rata-rata": "{:.2f}",
                "Produktivitas": "{:.2f}",
            }
        ),
        width="stretch",
        height=260,
    )

    if df_filt.empty:
        st.warning("Tidak ada data untuk kombinasi filter yang dipilih.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            fig_tren = px.line(
                df_filt,
                x="Tahun",
                y="Produksi",
                color="Provinsi",
                markers=True,
                title="Tren Produksi Padi per Provinsi",
                labels={"Produksi": "Produksi (ton)"},
            )
            st.plotly_chart(fig_tren, width="stretch")

        with c2:
            avg_prov = (
                df_filt.groupby("Provinsi", as_index=False)["Produksi"]
                .mean()
                .sort_values("Produksi", ascending=True)
            )
            fig_avg = px.bar(
                avg_prov,
                x="Produksi",
                y="Provinsi",
                orientation="h",
                title="Rata-rata Produksi Padi per Provinsi",
                labels={"Produksi": "Rata-rata Produksi (ton)"},
                color="Produksi",
                color_continuous_scale="Greens",
            )
            fig_avg.update_layout(showlegend=False)
            st.plotly_chart(fig_avg, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            pilih_hist = st.selectbox("Pilih Variabel Numerik (Histogram)", options=NUM_COLS, index=0)
            fig_hist = px.histogram(
                df_filt,
                x=pilih_hist,
                nbins=25,
                marginal="box",
                title=f"Distribusi {pilih_hist}",
                color_discrete_sequence=["#2E7D32"],
            )
            st.plotly_chart(fig_hist, width="stretch")

        with c4:
            corr_cols = ["Tahun"] + NUM_COLS
            corr_mat = df_filt[corr_cols].corr().round(2)
            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Heatmap Korelasi Variabel Numerik",
            )
            st.plotly_chart(fig_corr, width="stretch")

        fig_scatter = px.scatter(
            df_filt,
            x="Luas Panen",
            y="Produksi",
            color="Provinsi",
            hover_data=["Tahun", "Produktivitas"],
            title="Hubungan Luas Panen vs Produksi per Provinsi",
            labels={"Luas Panen": "Luas Panen (ha)", "Produksi": "Produksi (ton)"},
        )
        st.plotly_chart(fig_scatter, width="stretch")

# ==============================================================================
# 3. PERSIAPAN DATA
# ==============================================================================
with tab_prep:
    st.subheader("Tahapan Cleaning & Feature Engineering")
    st.markdown(
        """
        1. **Validasi Produktivitas (`Produksi / Luas Panen`):** ditemukan 2 baris dengan produktivitas di bawah 1 ton/ha (tidak masuk akal), yaitu **Riau 2006** dan **Jambi 2007**. Nilai produksinya diubah menjadi `NaN` lalu diimputasi dengan **interpolasi linear per provinsi**.
        2. **Feature Engineering:**
           - `Tahun_Relatif`: selisih tahun terhadap tahun awal (`Tahun - 1993`).
           - `Produksi_Lag1`: produksi tahun sebelumnya per provinsi (`shift(1)`).
           - `Kategori_Curah_Hujan`: pengelompokan tersil (`qcut` 3 bagian: `0=Rendah`, `1=Sedang`, `2=Tinggi`) dihitung sebelum baris lag kosong dihapus.
           - *One-hot encoding* pada kolom `Provinsi` (8 kolom biner).
        3. **Penghapusan Baris Lag Kosong & Seleksi Fitur:** 8 baris tahun 1993 yang tidak memiliki `Produksi_Lag1` dihapus sehingga tersisa **216 baris**. Kolom `Produktivitas` (mencegah *data leakage*) dan `Tahun` (diwakili `Tahun_Relatif`) dibuang sehingga total ada **15 fitur**.
        4. **Pembagian & Standardisasi Data:** dibagi 80:20 (`random_state=42`) menjadi **172 data latih** dan **44 data uji**. `StandardScaler` di-*fit* hanya pada data latih untuk 6 fitur numerik kontinu.
        """
    )

    st.subheader("Perbandingan Sebelum & Sesudah Cleaning (Riau 2006 & Jambi 2007)")
    st.dataframe(
        perbandingan_anomali.style.format(
            {
                "Produksi Sebelum": "{:,.1f}",
                "Luas Panen": "{:,.1f}",
                "Produktivitas Sebelum": "{:.2f}",
                "Produksi Sesudah": "{:,.1f}",
                "Produktivitas Sesudah": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Catatan Anomali Data 2016–2017")
    st.info(
        "Pada tahun 2016–2017 terjadi lonjakan produktivitas di hampir seluruh provinsi Sumatera. "
        "Data ini tetap dipertahankan karena merupakan pola historis dataset dan dicatat sebagai keterbatasan."
    )
    prod_periode = (
        df_clean.assign(
            Periode=np.where(df_clean["Tahun"].isin([2016, 2017]), "2016-2017", "Tahun Lain")
        )
        .groupby("Periode", as_index=False)["Produktivitas"]
        .mean()
    )
    c_p1, c_p2 = st.columns([1, 2])
    with c_p1:
        st.dataframe(
            prod_periode.style.format({"Produktivitas": "{:.2f} ton/ha"}),
            width="stretch",
            hide_index=True,
        )
    with c_p2:
        df_1617 = df_clean[df_clean["Tahun"].isin([2016, 2017])][
            ["Provinsi", "Tahun", "Produksi", "Luas Panen", "Produktivitas"]
        ]
        st.dataframe(
            df_1617.style.format(
                {"Produksi": "{:,.0f}", "Luas Panen": "{:,.0f}", "Produktivitas": "{:.2f}"}
            ),
            width="stretch",
            height=220,
            hide_index=True,
        )

# ==============================================================================
# 4. HASIL MODEL
# ==============================================================================
with tab_model:
    st.subheader("1. Tabel Metrik Evaluasi (Train & Test)")
    st.dataframe(
        eval_df.style.format(
            {"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2": "{:.4f}", "MAPE (%)": "{:.2f}%"}
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Penjelasan: Pada data uji, Random Forest mencapai R² {rf_test_row['R2']:.4f} (MAE {rf_test_row['MAE']:,.0f} ton, "
        f"MAPE {rf_test_row['MAPE (%)']:.2f}%), sedikit lebih baik daripada Linear Regression dengan R² {lr_test_row['R2']:.4f} "
        f"(MAE {lr_test_row['MAE']:,.0f} ton, MAPE {lr_test_row['MAPE (%)']:.2f}%)."
    )

    hasil_test = hasil_model["hasil_test"]

    st.subheader("2. Aktual vs Prediksi (Data Uji)")
    col_avp1, col_avp2 = st.columns(2)
    max_val = float(max(hasil_test["Aktual"].max(), hasil_test["Pred_LR"].max(), hasil_test["Pred_RF"].max())) * 1.05

    for col_ui, pred_col, judul, warna in [
        (col_avp1, "Pred_LR", f"Linear Regression (R² = {lr_test_row['R2']:.4f})", "#1f77b4"),
        (col_avp2, "Pred_RF", f"Random Forest (R² = {rf_test_row['R2']:.4f})", "#2E7D32"),
    ]:
        with col_ui:
            fig_avp = px.scatter(
                hasil_test,
                x="Aktual",
                y=pred_col,
                hover_data=["Provinsi", "Tahun"],
                title=judul,
                labels={"Aktual": "Produksi Aktual (ton)", pred_col: "Produksi Prediksi (ton)"},
                color_discrete_sequence=[warna],
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, max_val],
                    y=[0, max_val],
                    mode="lines",
                    name="Garis Ideal (y = x)",
                    line=dict(color="red", dash="dash"),
                )
            )
            st.plotly_chart(fig_avp, width="stretch")
    st.caption(
        "Penjelasan: Titik yang mendekati garis merah putus-putus (y = x) menandakan prediksi mendekati nilai aktual. "
        "Sebagian besar titik berada dekat garis ideal, kecuali beberapa titik penurunan tajam tahun 2018 yang berada jauh di atas garis."
    )

    st.subheader("3. Analisis Residual (Data Uji)")
    col_res1, col_res2 = st.columns(2)
    for col_ui, pred_col, res_col, judul, warna in [
        (col_res1, "Pred_LR", "Residual_LR", "Residual Linear Regression", "#1f77b4"),
        (col_res2, "Pred_RF", "Residual_RF", "Residual Random Forest", "#2E7D32"),
    ]:
        with col_ui:
            fig_res = px.scatter(
                hasil_test,
                x=pred_col,
                y=res_col,
                hover_data=["Provinsi", "Tahun"],
                title=judul,
                labels={pred_col: "Produksi Prediksi (ton)", res_col: "Residual (Aktual - Prediksi)"},
                color_discrete_sequence=[warna],
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_res, width="stretch")
    st.caption(
        "Penjelasan: Residual negatif besar di bawah garis nol menunjukkan model memprediksi terlalu tinggi (overestimate), "
        "terutama pada beberapa provinsi di tahun 2018."
    )

    st.subheader("4. Feature Importance (RF) & Koefisien (LR)")
    col_imp1, col_imp2 = st.columns(2)
    with col_imp1:
        imp_top8 = (hasil_model["rf_importance"].head(8) * 100).iloc[::-1]
        fig_imp = px.bar(
            x=imp_top8.values,
            y=imp_top8.index,
            orientation="h",
            title="Feature Importance Random Forest (8 Teratas)",
            labels={"x": "Importance (%)", "y": "Fitur"},
            color_discrete_sequence=["#2E7D32"],
        )
        st.plotly_chart(fig_imp, width="stretch")
    with col_imp2:
        koef_top8 = hasil_model["lr_coef"].head(8).iloc[::-1]
        fig_koef = px.bar(
            x=koef_top8.values,
            y=koef_top8.index,
            orientation="h",
            title="Koefisien Linear Regression (8 Terbesar Absolut)",
            labels={"x": "Nilai Koefisien (Skala Standar)", "y": "Fitur"},
            color_discrete_sequence=["#1f77b4"],
        )
        st.plotly_chart(fig_koef, width="stretch")
    st.caption(
        f"Penjelasan: Baik Random Forest maupun Linear Regression sangat didominasi oleh Produksi_Lag1 "
        f"(importance RF {hasil_model['rf_importance']['Produksi_Lag1']*100:.2f}%) diikuti oleh Luas Panen "
        f"({hasil_model['rf_importance']['Luas Panen']*100:.2f}%). Variabel iklim memiliki kontribusi sangat kecil (< 1%)."
    )

    st.subheader("5. Lima Galat Terbesar (RF) & Perbandingan Tahun 2018")
    col_err1, col_err2 = st.columns([2, 1])
    with col_err1:
        st.dataframe(
            hasil_model["top5_errors"].style.format(
                {"Aktual": "{:,.0f}", "Pred_RF": "{:,.0f}", "Residual_RF": "{:,.0f}"}
            ),
            width="stretch",
            hide_index=True,
        )
    with col_err2:
        st.metric("Rata-rata |Galat| Tahun 2018", f"{hasil_model['mean_err_2018']:,.0f} ton")
        st.metric("Rata-rata |Galat| Tahun Lain", f"{hasil_model['mean_err_other']:,.0f} ton")
    st.caption(
        "Penjelasan: Tiga galat terbesar terjadi pada tahun 2018 (Sumatera Utara, Sumatera Barat, Sumatera Selatan) "
        "karena penurunan produksi tajam akibat perubahan metode pendataan/KSA tidak dapat diantisipasi oleh fitur produksi tahun sebelumnya."
    )

    st.subheader("6. Validasi Silang 5-Fold (K-Fold CV)")
    st.dataframe(
        hasil_model["cv_df"].style.format(
            {
                "R2 Fold 1": "{:.4f}",
                "R2 Fold 2": "{:.4f}",
                "R2 Fold 3": "{:.4f}",
                "R2 Fold 4": "{:.4f}",
                "R2 Fold 5": "{:.4f}",
                "Rata-rata R2": "{:.4f}",
                "Std R2": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Penjelasan: Rata-rata R² 5-fold CV jauh lebih tinggi daripada satu split uji (RF ~0,9446, LR ~0,9362), "
        "menunjukkan performa model stabil pada mayoritas pembagian data, dan R² satu split lebih rendah karena kebetulan memuat 3 sampel 2018."
    )

    st.subheader("7. Perbandingan dengan Baseline Proposal (4 Fitur, Data Asli)")
    st.dataframe(
        hasil_model["baseline_comp"].style.format(
            {"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2": "{:.4f}", "MAPE (%)": "{:.2f}%"}
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Penjelasan: Penambahan fitur lag dan cleaning menurunkan MAE dan secara drastis memperbaiki MAPE dari ~37–46% "
        "menjadi ~11–12%, meskipun nilai R² terlihat sedikit lebih rendah akibat perubahan sebaran data uji setelah 8 baris awal dihapus."
    )

# ==============================================================================
# 5. PREDIKSI INTERAKTIF
# ==============================================================================
with tab_pred:
    st.subheader("Simulasi Prediksi Produksi Padi")
    st.warning(
        "⚠️ **Peringatan Penting:** Model sangat bergantung pada fitur `Produksi_Lag1` (produksi tahun sebelumnya) "
        "dan kurang akurat apabila terjadi perubahan mendadak atau perubahan metode pencatatan seperti pada tahun 2018."
    )

    prov_list = sorted(df_clean["Provinsi"].unique())
    c_in1, c_in2 = st.columns(2)
    with c_in1:
        in_prov = st.selectbox("Provinsi", options=prov_list, index=0)
        in_tahun = st.number_input("Tahun Prediksi", min_value=1994, max_value=2035, value=2020, step=1)

        # Cari nilai Produksi_Lag1 otomatis dari data historis (Tahun - 1)
        hist_lag = df_clean[
            (df_clean["Provinsi"] == in_prov) & (df_clean["Tahun"] == int(in_tahun) - 1)
        ]["Produksi"]
        if not hist_lag.empty:
            default_lag = float(hist_lag.iloc[0])
            lag_info = f"Terisi otomatis dari data historis {in_prov} tahun {int(in_tahun) - 1}."
        else:
            last_row = df_clean[df_clean["Provinsi"] == in_prov].sort_values("Tahun").iloc[-1]
            default_lag = float(last_row["Produksi"])
            lag_info = f"Data tahun {int(in_tahun) - 1} tidak tersedia; memakai tahun terakhir ({int(last_row['Tahun'])})."

        in_lag1 = st.number_input(
            "Produksi Tahun Sebelumnya (ton)",
            min_value=0.0,
            value=default_lag,
            step=10000.0,
            format="%.1f",
            help=lag_info,
        )
        st.caption(lag_info)

    with c_in2:
        prov_median = df_clean[df_clean["Provinsi"] == in_prov]
        in_luas = st.number_input(
            "Luas Panen (ha)",
            min_value=0.0,
            value=float(round(prov_median["Luas Panen"].median(), 1)),
            step=1000.0,
            format="%.1f",
        )
        in_hujan = st.number_input(
            "Curah Hujan (mm)",
            min_value=0.0,
            value=float(round(prov_median["Curah hujan"].median(), 1)),
            step=50.0,
            format="%.1f",
        )
        in_lembap = st.number_input(
            "Kelembapan (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(round(prov_median["Kelembapan"].median(), 2)),
            step=0.5,
            format="%.2f",
        )
        in_suhu = st.number_input(
            "Suhu Rata-rata (°C)",
            min_value=0.0,
            max_value=50.0,
            value=float(round(prov_median["Suhu rata-rata"].median(), 2)),
            step=0.1,
            format="%.2f",
        )

    if st.button("Prediksi Produksi", type="primary"):
        errors = []
        if in_tahun < 1993:
            errors.append("Tahun harus minimal 1993.")
        if in_luas <= 0:
            errors.append("Luas Panen harus lebih besar dari 0.")
        if in_hujan <= 0:
            errors.append("Curah Hujan harus lebih besar dari 0.")
        if in_lembap <= 0 or in_lembap > 100:
            errors.append("Kelembapan harus berada di antara > 0 dan 100%.")
        if in_suhu <= 0:
            errors.append("Suhu Rata-rata harus lebih besar dari 0.")
        if in_lag1 <= 0:
            errors.append("Produksi tahun sebelumnya harus lebih besar dari 0.")

        if errors:
            for err in errors:
                st.error(err)
        else:
            df_in_s = prepare_single_input(
                provinsi=in_prov,
                tahun=int(in_tahun),
                luas_panen=in_luas,
                curah_hujan=in_hujan,
                kelembapan=in_lembap,
                suhu_rata=in_suhu,
                produksi_lag1=in_lag1,
                tahun_min=int(df_clean["Tahun"].min()),
                feature_cols=feature_cols,
                scaler=split_data["scaler"],
                rain_tertiles=split_data["rain_tertiles"],
            )
            pred_lr = float(hasil_model["lr"].predict(df_in_s)[0])
            pred_rf = float(hasil_model["rf"].predict(df_in_s)[0])
            selisih = abs(pred_rf - pred_lr)

            st.success("Prediksi berhasil dihitung menggunakan pipeline standar.")
            r1, r2, r3 = st.columns(3)
            r1.metric("Linear Regression", f"{pred_lr:,.0f} ton")
            r2.metric("Random Forest", f"{pred_rf:,.0f} ton")
            r3.metric("Selisih (|RF - LR|)", f"{selisih:,.0f} ton")

# ==============================================================================
# 6. KESIMPULAN & KETERBATASAN
# ==============================================================================
with tab_kesimpulan:
    st.subheader("Jawaban Tiga Rumusan Masalah")
    corr_target = df_clean[["Produksi", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]].corr()[
        "Produksi"
    ]
    st.markdown(
        f"""
        1. **Korelasi Faktor terhadap Produksi:**  
           `Luas Panen` berkorelasi sangat kuat positif dengan produksi (**r = {corr_target['Luas Panen']:.2f}**),
           sedangkan faktor iklim tahunan memiliki korelasi yang sangat lemah secara langsung
           (`Curah hujan` r = {corr_target['Curah hujan']:.2f}, `Kelembapan` r = {corr_target['Kelembapan']:.2f},
           `Suhu rata-rata` r = {corr_target['Suhu rata-rata']:.2f}).
        2. **Perbandingan Akurasi Model:**  
           **Random Forest** unggul tipis dibandingkan **Linear Regression** pada data uji
           (R² {rf_test_row['R2']:.4f}, MAE {rf_test_row['MAE']:,.0f} ton, MAPE {rf_test_row['MAPE (%)']:.2f}% vs
           R² {lr_test_row['R2']:.4f}, MAE {lr_test_row['MAE']:,.0f} ton, MAPE {lr_test_row['MAPE (%)']:.2f}%),
           serta pada validasi silang 5-fold (rata-rata R² {hasil_model['cv_df'].loc[1, 'Rata-rata R2']:.4f} vs
           {hasil_model['cv_df'].loc[0, 'Rata-rata R2']:.4f}).
        3. **Faktor Dominan:**  
           Fitur **`Produksi_Lag1`** mendominasi dengan *feature importance* sebesar
           **{hasil_model['rf_importance']['Produksi_Lag1']*100:.2f}%**, diikuti **`Luas Panen`**
           (**{hasil_model['rf_importance']['Luas Panen']*100:.2f}%**).
        """
    )

    st.subheader("Keterbatasan & Saran Pengembangan")
    st.markdown(
        """
        **Keterbatasan:**
        - **Ukuran data uji kecil:** hanya 44 baris (20% dari 216 baris), sehingga 3 titik anomali (tahun 2018) sangat memengaruhi metrik uji.
        - **Data tahun 2016–2017 tidak biasa:** produktivitas rata-rata melonjak di seluruh provinsi Sumatera (~8,51 ton/ha vs ~4,05 ton/ha di tahun lain).
        - **Ketergantungan tinggi pada fitur lag:** `Produksi_Lag1` menyumbang >93% bobot keputusan, sehingga model gagal mengantisipasi perubahan mendadak (seperti koreksi angka produksi tahun 2018).
        - **Daya prediksi iklim rendah:** data iklim agregat tahunan hampir tidak menambah akurasi prediksi.

        **Saran Pengembangan:**
        - Gunakan **pembagian data berbasis waktu (*time-based split*)** untuk menguji kemampuan peramalan ke masa depan secara lebih realistis.
        - Lakukan **optimasi *hyperparameter*** (misalnya dengan `GridSearchCV`) pada Random Forest.
        - Eksplorasi algoritma regresi lain seperti **XGBoost** atau **Support Vector Regression (SVR)** serta fitur iklim musiman/bulanan jika tersedia.
        """
    )
