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
    page_title="Prediksi Produksi Padi Sumatera | ML",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# HELPER FORMAT ANGKA INDONESIA & TEMA PLOTLY
# ==============================================================================
def fmt_int(nilai: float) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik (contoh: 1.234.567)."""
    return f"{nilai:,.0f}".replace(",", ".")


def fmt_dec(nilai: float, desimal: int = 2) -> str:
    """Format bilangan desimal dengan titik ribuan dan koma desimal."""
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


# Palet warna konsisten untuk 8 provinsi (urutan alfabetis)
PROV_ORDER = [
    "Aceh",
    "Bengkulu",
    "Jambi",
    "Lampung",
    "Riau",
    "Sumatera Barat",
    "Sumatera Selatan",
    "Sumatera Utara",
]
PROV_COLORS = {
    "Aceh": "#1B5E20",
    "Bengkulu": "#558B2F",
    "Jambi": "#F9A825",
    "Lampung": "#EF6C00",
    "Riau": "#00897B",
    "Sumatera Barat": "#2E7D32",
    "Sumatera Selatan": "#1565C0",
    "Sumatera Utara": "#6D4C41",
}

COLOR_LR = "#1565C0"
COLOR_RF = "#1B5E20"
COLOR_ACCENT = "#F9A825"


def style_plotly(fig: go.Figure, height: int = 400, legend_horizontal: bool = False) -> go.Figure:
    """Menerapkan tema Plotly yang bersih, konsisten, dan format angka Indonesia."""
    layout_kwargs = dict(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, sans-serif", size=12, color="#263238"),
        title_font=dict(size=15, color="#1B5E20"),
        separators=",.",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=45, r=25, t=55, b=45),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_family="Inter, sans-serif"),
    )
    if legend_horizontal:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=True, gridcolor="#ECEFF1", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#ECEFF1", zeroline=False)
    return fig


# ==============================================================================
# CSS KUSTOM (FONT INTER, HERO BANNER, KARTU KPI, RESPONSIF)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #263238;
    }

    .block-container {
        max-width: 1280px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 70%, #33691E 100%);
        border-radius: 14px;
        padding: 1.4rem 1.75rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        border-left: 6px solid #F9A825;
        box-shadow: 0 4px 14px rgba(27, 94, 32, 0.14);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #E8F5E9;
        margin: 0 0 0.85rem 0;
        font-weight: 400;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(249, 168, 37, 0.65);
        color: #FFFDE7;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
    }

    /* Kartu KPI */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #DCE7DC;
        border-top: 4px solid #1B5E20;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        height: 100%;
    }
    .kpi-card.accent {
        border-top-color: #F9A825;
        background: #FAFDFA;
    }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #546E7A;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1B5E20;
        line-height: 1.2;
        margin-bottom: 0.25rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #607D8B;
    }

    /* Kartu Konten & Kesimpulan */
    .section-card {
        background: #FFFFFF;
        border: 1px solid #E0E7E0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 6px rgba(0, 0, 0, 0.03);
    }
    .section-card.green-soft {
        background: #E8F5E9;
        border-color: #C8E6C9;
    }
    .section-card h4 {
        margin: 0 0 0.45rem 0;
        color: #1B5E20;
        font-size: 1rem;
        font-weight: 700;
    }
    .section-card p, .section-card li {
        font-size: 0.92rem;
        line-height: 1.55;
        color: #263238;
        margin-bottom: 0.35rem;
    }

    /* Kartu Hasil Prediksi */
    .pred-card {
        background: #FFFFFF;
        border: 1px solid #DCE7DC;
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        text-align: left;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
    }
    .pred-card.rf {
        border-left: 5px solid #1B5E20;
        background: #F4FAF4;
    }
    .pred-card.lr {
        border-left: 5px solid #1565C0;
        background: #F5F9FF;
    }
    .pred-card.diff {
        border-left: 5px solid #F9A825;
        background: #FFFDF5;
    }
    .pred-model {
        font-size: 0.85rem;
        font-weight: 600;
        color: #546E7A;
        margin-bottom: 0.3rem;
    }
    .pred-number {
        font-size: 1.7rem;
        font-weight: 700;
        color: #263238;
        line-height: 1.2;
    }
    .pred-unit {
        font-size: 0.82rem;
        color: #607D8B;
        margin-top: 0.25rem;
    }

    /* Penjelasan singkat di bawah grafik */
    .chart-note {
        background: #F4F7F4;
        border-left: 3px solid #1B5E20;
        padding: 0.55rem 0.85rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.86rem;
        color: #37474F;
        margin-top: 0.55rem;
        margin-bottom: 1rem;
    }

    /* Sidebar ringkas */
    .sidebar-box {
        background: #FFFFFF;
        border: 1px solid #C8E6C9;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.8rem;
        font-size: 0.86rem;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 2px solid #E0E7E0;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 1rem;
        font-weight: 600;
        font-size: 0.9rem;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #E8F5E9 !important;
        color: #1B5E20 !important;
    }

    /* Footer */
    .app-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #DCE7DC;
        text-align: center;
        font-size: 0.82rem;
        color: #607D8B;
    }

    /* Responsif mobile */
    @media (max-width: 768px) {
        .hero-title { font-size: 1.25rem; }
        .kpi-value { font-size: 1.3rem; }
        .pred-number { font-size: 1.35rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# MEMUAT DATA & MODEL (CACHE)
# ==============================================================================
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

# ==============================================================================
# SIDEBAR RINGKAS (IDENTITAS PROJECT & PANDUAN TAB)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🌾 Padi Sumatera ML")
    st.markdown(
        """
        <div class="sidebar-box">
            <strong>Mata Kuliah:</strong> Pembelajaran Mesin<br>
            <strong>Mahasiswa:</strong> Ikhsan (3-TI-C)<br>
            <strong>Target:</strong> Produksi Padi (ton)<br>
            <strong>Metode:</strong> Linear Regression &amp; Random Forest
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("**Ringkasan Dataset**")
    st.markdown(
        f"""
        <div class="sidebar-box">
            • <strong>Data Asli:</strong> {len(df_raw)} baris<br>
            • <strong>Siap Model:</strong> {len(X)} baris ({X.shape[1]} fitur)<br>
            • <strong>Latih / Uji:</strong> {len(split_data['X_train'])} / {len(split_data['X_test'])} baris<br>
            • <strong>Cakupan:</strong> {df_clean['Provinsi'].nunique()} provinsi ({int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())})
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Gunakan tab di bagian atas halaman untuk berpindah antarbagian analisis dan simulasi prediksi.")

# ==============================================================================
# HEADER BANNER UTAMA
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🌾 Prediksi Produksi Padi di Pulau Sumatera</div>
        <div class="hero-subtitle">
            Pemodelan Machine Learning Berdasarkan Luas Panen, Faktor Iklim, dan Produksi Historis
        </div>
        <div class="badge-row">
            <span class="hero-badge">Linear Regression vs Random Forest</span>
            <span class="hero-badge">{int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())}</span>
            <span class="hero-badge">{df_clean['Provinsi'].nunique()} Provinsi</span>
            <span class="hero-badge">R² Uji Terbaik: {fmt_dec(rf_test_row['R2'], 4)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_beranda, tab_eda, tab_prep, tab_model, tab_pred, tab_kesimpulan = st.tabs(
    [
        "🏠 Beranda",
        "📊 Eksplorasi Data",
        "🧹 Persiapan Data",
        "📈 Hasil Model",
        "🎯 Prediksi Interaktif",
        "📝 Kesimpulan & Keterbatasan",
    ]
)

# ==============================================================================
# 1. BERANDA
# ==============================================================================
with tab_beranda:
    st.markdown(
        """
        <div class="section-card green-soft">
            <h4>Ringkasan Masalah &amp; Tujuan</h4>
            <p>
                Ketahanan pangan di Pulau Sumatera bergantung pada kemampuan memprediksi produksi padi secara akurat.
                Dashboard ini menyajikan hasil pemodelan <strong>Produksi padi (ton)</strong> di 8 provinsi Sumatera
                menggunakan data <strong>Luas Panen</strong>, unsur iklim tahunan (<strong>Curah hujan</strong>,
                <strong>Kelembapan</strong>, <strong>Suhu rata-rata</strong>), serta produksi tahun sebelumnya
                (<strong>Produksi_Lag1</strong>). Seluruh proses mengikuti alur notebook tanpa perubahan metode.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">📦 Jumlah Data</div>
                <div class="kpi-value">{len(df_raw)} baris</div>
                <div class="kpi-sub">{len(X)} baris siap model ({X.shape[1]} fitur)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">🗺️ Cakupan Wilayah</div>
                <div class="kpi-value">{df_clean['Provinsi'].nunique()} Provinsi</div>
                <div class="kpi-sub">Aceh hingga Lampung</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">📅 Rentang Tahun</div>
                <div class="kpi-value">{int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())}</div>
                <div class="kpi-sub">{df_clean['Tahun'].nunique()} tahun pengamatan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card accent">
                <div class="kpi-label">🏆 R² Uji Terbaik (RF)</div>
                <div class="kpi-value">{fmt_dec(rf_test_row['R2'], 4)}</div>
                <div class="kpi-sub">MAE {fmt_int(rf_test_row['MAE'])} ton · MAPE {fmt_dec(rf_test_row['MAPE (%)'], 2)}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Perbandingan Singkat Performa Model (Data Uji: 44 Baris)")
    ringkas_uji = eval_df[eval_df["Data"] == "Test"][["Model", "MAE", "RMSE", "R2", "MAPE (%)"]].copy()
    ringkas_display = pd.DataFrame(
        {
            "Model": ringkas_uji["Model"],
            "MAE (ton)": ringkas_uji["MAE"].map(fmt_int),
            "RMSE (ton)": ringkas_uji["RMSE"].map(fmt_int),
            "R²": ringkas_uji["R2"].map(lambda v: fmt_dec(v, 4)),
            "MAPE (%)": ringkas_uji["MAPE (%)"].map(lambda v: fmt_dec(v, 2) + "%"),
        }
    )

    def sorot_rf(row):
        if row["Model"] == "Random Forest":
            return ["background-color: #E8F5E9; font-weight: 600;"] * len(row)
        return [""] * len(row)

    st.dataframe(
        ringkas_display.style.apply(sorot_rf, axis=1),
        width="stretch",
        hide_index=True,
    )

# ==============================================================================
# 2. EKSPLORASI DATA
# ==============================================================================
with tab_eda:
    st.subheader("Filter & Tabel Data Hasil Cleaning")

    f_col1, f_col2 = st.columns([2, 1])
    semua_prov = sorted(df_clean["Provinsi"].unique())
    pilih_prov = f_col1.multiselect("Pilih Provinsi", options=semua_prov, default=semua_prov)
    tahun_min_val, tahun_max_val = int(df_clean["Tahun"].min()), int(df_clean["Tahun"].max())
    pilih_tahun = f_col2.slider(
        "Rentang Tahun", min_value=tahun_min_val, max_value=tahun_max_val, value=(tahun_min_val, tahun_max_val)
    )

    df_filt = df_clean[
        (df_clean["Provinsi"].isin(pilih_prov))
        & (df_clean["Tahun"] >= pilih_tahun[0])
        & (df_clean["Tahun"] <= pilih_tahun[1])
    ].copy()

    st.caption(f"Menampilkan **{len(df_filt)}** baris data hasil cleaning.")
    with st.expander("Lihat Tabel Data Terfilter", expanded=False):
        df_filt_disp = df_filt.copy()
        df_filt_disp["Produksi"] = df_filt_disp["Produksi"].map(fmt_int)
        df_filt_disp["Luas Panen"] = df_filt_disp["Luas Panen"].map(fmt_int)
        df_filt_disp["Curah hujan"] = df_filt_disp["Curah hujan"].map(lambda v: fmt_dec(v, 1))
        df_filt_disp["Kelembapan"] = df_filt_disp["Kelembapan"].map(lambda v: fmt_dec(v, 2))
        df_filt_disp["Suhu rata-rata"] = df_filt_disp["Suhu rata-rata"].map(lambda v: fmt_dec(v, 2))
        df_filt_disp["Produktivitas"] = df_filt_disp["Produktivitas"].map(lambda v: fmt_dec(v, 2))
        st.dataframe(df_filt_disp, width="stretch", height=280, hide_index=True)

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
                category_orders={"Provinsi": PROV_ORDER},
                color_discrete_map=PROV_COLORS,
                markers=True,
                title="Tren Produksi Padi per Provinsi",
                labels={"Produksi": "Produksi (ton)", "Tahun": "Tahun"},
            )
            style_plotly(fig_tren, height=410)
            fig_tren.update_layout(legend=dict(font=dict(size=10)))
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
                color="Provinsi",
                color_discrete_map=PROV_COLORS,
                title="Rata-rata Produksi Padi Antarprovinsi",
                labels={"Produksi": "Rata-rata Produksi (ton)", "Provinsi": ""},
            )
            style_plotly(fig_avg, height=410)
            fig_avg.update_layout(showlegend=False)
            st.plotly_chart(fig_avg, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            pilih_hist = st.selectbox("Pilih Variabel Numerik untuk Histogram", options=NUM_COLS, index=0)
            satuan_map = {
                "Produksi": "ton",
                "Luas Panen": "ha",
                "Curah hujan": "mm",
                "Kelembapan": "%",
                "Suhu rata-rata": "°C",
            }
            fig_hist = px.histogram(
                df_filt,
                x=pilih_hist,
                nbins=24,
                marginal="box",
                title=f"Distribusi {pilih_hist}",
                labels={pilih_hist: f"{pilih_hist} ({satuan_map[pilih_hist]})", "count": "Frekuensi"},
                color_discrete_sequence=["#1B5E20"],
            )
            style_plotly(fig_hist, height=400)
            st.plotly_chart(fig_hist, width="stretch")

        with c4:
            st.markdown("<div style='height: 68px;'></div>", unsafe_allow_html=True)
            corr_cols = ["Tahun"] + NUM_COLS
            corr_mat = df_filt[corr_cols].corr().round(2)
            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="RdYlGn",
                zmin=-1,
                zmax=1,
                title="Heatmap Korelasi Variabel Numerik",
            )
            style_plotly(fig_corr, height=400)
            st.plotly_chart(fig_corr, width="stretch")

        fig_scatter = px.scatter(
            df_filt,
            x="Luas Panen",
            y="Produksi",
            color="Provinsi",
            category_orders={"Provinsi": PROV_ORDER},
            color_discrete_map=PROV_COLORS,
            hover_data=["Tahun", "Produktivitas"],
            title="Hubungan Luas Panen vs Produksi per Provinsi",
            labels={"Luas Panen": "Luas Panen (ha)", "Produksi": "Produksi (ton)"},
        )
        style_plotly(fig_scatter, height=420)
        st.plotly_chart(fig_scatter, width="stretch")

# ==============================================================================
# 3. PERSIAPAN DATA
# ==============================================================================
with tab_prep:
    st.subheader("Ringkasan Langkah Cleaning & Feature Engineering")
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            """
            <div class="section-card">
                <h4>1. Data Cleaning (Validasi Produktivitas)</h4>
                <ul>
                    <li>Menghitung rasio <strong>Produktivitas</strong> = Produksi / Luas Panen.</li>
                    <li>Ditemukan 2 baris bernilai tidak valid (&lt; 1 ton/ha): <strong>Riau 2006</strong> dan <strong>Jambi 2007</strong>.</li>
                    <li>Nilai produksi kedua baris diubah menjadi kosong lalu diimputasi dengan <strong>interpolasi linear per provinsi</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="section-card">
                <h4>3. Seleksi Fitur &amp; Penghapusan Lag Kosong</h4>
                <ul>
                    <li>Menghapus 8 baris tahun 1993 yang tidak memiliki <strong>Produksi_Lag1</strong> sehingga tersisa <strong>216 baris</strong>.</li>
                    <li>Membuang <strong>Produktivitas</strong> (mencegah <em>data leakage</em>) dan <strong>Tahun</strong> (diwakili <strong>Tahun_Relatif</strong>) → total <strong>15 fitur</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="section-card">
                <h4>2. Feature Engineering</h4>
                <ul>
                    <li><strong>Tahun_Relatif</strong>: selisih tahun terhadap tahun awal (Tahun − 1993).</li>
                    <li><strong>Produksi_Lag1</strong>: produksi tahun sebelumnya per provinsi.</li>
                    <li><strong>Kategori_Curah_Hujan</strong>: pengelompokan tersil (0=Rendah, 1=Sedang, 2=Tinggi) sebelum baris lag kosong dihapus.</li>
                    <li><em>One-hot encoding</em> pada kolom <strong>Provinsi</strong> (8 kolom biner).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="section-card">
                <h4>4. Pembagian Data &amp; Standardisasi</h4>
                <ul>
                    <li>Split 80:20 (<em>random_state=42</em>) menghasilkan <strong>172 data latih</strong> dan <strong>44 data uji</strong>.</li>
                    <li><strong>StandardScaler</strong> di-<em>fit</em> hanya pada data latih untuk 6 fitur numerik kontinu agar bebas kebocoran data.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Tabel Perbandingan Sebelum & Sesudah Cleaning")
    anom_disp = pd.DataFrame(
        {
            "Provinsi": perbandingan_anomali["Provinsi"],
            "Tahun": perbandingan_anomali["Tahun"],
            "Luas Panen (ha)": perbandingan_anomali["Luas Panen"].map(fmt_int),
            "Produksi Sebelum (ton)": perbandingan_anomali["Produksi Sebelum"].map(fmt_int),
            "Produktivitas Sebelum": perbandingan_anomali["Produktivitas Sebelum"].map(lambda v: fmt_dec(v, 2)),
            "Produksi Sesudah (ton)": perbandingan_anomali["Produksi Sesudah"].map(lambda v: fmt_dec(v, 1)),
            "Produktivitas Sesudah": perbandingan_anomali["Produktivitas Sesudah"].map(lambda v: fmt_dec(v, 2)),
        }
    )
    st.dataframe(anom_disp, width="stretch", hide_index=True)

    st.subheader("Catatan Data Tahun 2016–2017")
    st.info(
        "Pada tahun 2016–2017 terjadi lonjakan produktivitas di seluruh provinsi Sumatera. "
        "Data tetap dipertahankan sesuai catatan historis dan didokumentasikan sebagai keterbatasan dataset."
    )
    prod_periode = (
        df_clean.assign(
            Periode=np.where(df_clean["Tahun"].isin([2016, 2017]), "2016–2017", "Tahun Lain")
        )
        .groupby("Periode", as_index=False)["Produktivitas"]
        .mean()
    )
    prod_periode["Rata-rata Produktivitas (ton/ha)"] = prod_periode["Produktivitas"].map(
        lambda v: fmt_dec(v, 2)
    )
    c_p1, c_p2 = st.columns([1, 2])
    with c_p1:
        st.dataframe(
            prod_periode[["Periode", "Rata-rata Produktivitas (ton/ha)"]],
            width="stretch",
            hide_index=True,
        )
    with c_p2:
        with st.expander("Lihat Rincian 16 Baris Tahun 2016–2017", expanded=False):
            df_1617 = df_clean[df_clean["Tahun"].isin([2016, 2017])][
                ["Provinsi", "Tahun", "Produksi", "Luas Panen", "Produktivitas"]
            ].copy()
            df_1617["Produksi"] = df_1617["Produksi"].map(fmt_int)
            df_1617["Luas Panen"] = df_1617["Luas Panen"].map(fmt_int)
            df_1617["Produktivitas"] = df_1617["Produktivitas"].map(lambda v: fmt_dec(v, 2))
            st.dataframe(df_1617, width="stretch", height=220, hide_index=True)

# ==============================================================================
# 4. HASIL MODEL
# ==============================================================================
with tab_model:
    st.subheader("1. Perbandingan Metrik Evaluasi (Train & Test)")
    eval_disp = pd.DataFrame(
        {
            "Model": eval_df["Model"],
            "Data": eval_df["Data"],
            "MAE (ton)": eval_df["MAE"].map(fmt_int),
            "RMSE (ton)": eval_df["RMSE"].map(fmt_int),
            "R²": eval_df["R2"].map(lambda v: fmt_dec(v, 4)),
            "MAPE (%)": eval_df["MAPE (%)"].map(lambda v: fmt_dec(v, 2) + "%"),
        }
    )

    def sorot_terbaik_eval(row):
        if row["Model"] == "Random Forest" and row["Data"] == "Test":
            return ["background-color: #E8F5E9; font-weight: 600;"] * len(row)
        return [""] * len(row)

    st.dataframe(eval_disp.style.apply(sorot_terbaik_eval, axis=1), width="stretch", hide_index=True)
    st.markdown(
        f"""
        <div class="chart-note">
            <strong>Interpretasi:</strong> Pada data uji, <strong>Random Forest</strong> mencatat akurasi sedikit lebih baik
            dengan R² <strong>{fmt_dec(rf_test_row['R2'], 4)}</strong> (MAE {fmt_int(rf_test_row['MAE'])} ton, MAPE {fmt_dec(rf_test_row['MAPE (%)'], 2)}%)
            dibandingkan <strong>Linear Regression</strong> dengan R² <strong>{fmt_dec(lr_test_row['R2'], 4)}</strong>
            (MAE {fmt_int(lr_test_row['MAE'])} ton, MAPE {fmt_dec(lr_test_row['MAPE (%)'], 2)}%).
        </div>
        """,
        unsafe_allow_html=True,
    )

    hasil_test = hasil_model["hasil_test"]

    st.subheader("2. Aktual vs Prediksi (Data Uji)")
    col_avp1, col_avp2 = st.columns(2)
    max_val = float(max(hasil_test["Aktual"].max(), hasil_test["Pred_LR"].max(), hasil_test["Pred_RF"].max())) * 1.05

    for col_ui, pred_col, judul, warna in [
        (col_avp1, "Pred_LR", f"Linear Regression (R² = {fmt_dec(lr_test_row['R2'], 4)})", COLOR_LR),
        (col_avp2, "Pred_RF", f"Random Forest (R² = {fmt_dec(rf_test_row['R2'], 4)})", COLOR_RF),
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
                    line=dict(color="#D32F2F", dash="dash"),
                )
            )
            style_plotly(fig_avp, height=390, legend_horizontal=True)
            st.plotly_chart(fig_avp, width="stretch")

    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Sebagian besar titik menempel di sekitar garis ideal (y = x), menandakan prediksi konsisten.
            Penyimpangan besar terlihat pada titik di atas garis (prediksi terlalu tinggi) yang berasal dari data tahun 2018.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("3. Plot Residual (Data Uji)")
    col_res1, col_res2 = st.columns(2)
    for col_ui, pred_col, res_col, judul, warna in [
        (col_res1, "Pred_LR", "Residual_LR", "Residual Linear Regression", COLOR_LR),
        (col_res2, "Pred_RF", "Residual_RF", "Residual Random Forest", COLOR_RF),
    ]:
        with col_ui:
            fig_res = px.scatter(
                hasil_test,
                x=pred_col,
                y=res_col,
                hover_data=["Provinsi", "Tahun"],
                title=judul,
                labels={pred_col: "Produksi Prediksi (ton)", res_col: "Residual (Aktual − Prediksi, ton)"},
                color_discrete_sequence=[warna],
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="#D32F2F")
            style_plotly(fig_res, height=390)
            st.plotly_chart(fig_res, width="stretch")

    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Residual tersebar rapat di sekitar garis nol, kecuali beberapa nilai negatif ekstrem
            pada provinsi berproduksi besar di tahun 2018 akibat penurunan produksi mendadak.
        </div>
        """,
        unsafe_allow_html=True,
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
            labels={"x": "Kontribusi Importance (%)", "y": ""},
            color_discrete_sequence=[COLOR_RF],
        )
        style_plotly(fig_imp, height=390)
        st.plotly_chart(fig_imp, width="stretch")
    with col_imp2:
        koef_top8 = hasil_model["lr_coef"].head(8).iloc[::-1]
        fig_koef = px.bar(
            x=koef_top8.values,
            y=koef_top8.index,
            orientation="h",
            title="Koefisien Linear Regression (8 Terbesar Absolut)",
            labels={"x": "Nilai Koefisien (Skala Standar)", "y": ""},
            color_discrete_sequence=[COLOR_LR],
        )
        style_plotly(fig_koef, height=390)
        st.plotly_chart(fig_koef, width="stretch")

    st.markdown(
        f"""
        <div class="chart-note">
            <strong>Interpretasi:</strong> Kedua model sangat didominasi oleh <strong>Produksi_Lag1</strong>
            (importance RF <strong>{fmt_dec(hasil_model['rf_importance']['Produksi_Lag1']*100, 2)}%</strong>),
            diikuti <strong>Luas Panen</strong> (<strong>{fmt_dec(hasil_model['rf_importance']['Luas Panen']*100, 2)}%</strong>).
            Faktor iklim memiliki pengaruh kurang dari 1%.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("5. Lima Galat Terbesar (RF) & Perbandingan Tahun 2018")
    col_err1, col_err2 = st.columns([2, 1])
    with col_err1:
        top5_disp = pd.DataFrame(
            {
                "Provinsi": hasil_model["top5_errors"]["Provinsi"],
                "Tahun": hasil_model["top5_errors"]["Tahun"],
                "Aktual (ton)": hasil_model["top5_errors"]["Aktual"].map(fmt_int),
                "Prediksi RF (ton)": hasil_model["top5_errors"]["Pred_RF"].map(fmt_int),
                "Galat RF (ton)": hasil_model["top5_errors"]["Residual_RF"].map(fmt_int),
            }
        )
        st.dataframe(top5_disp, width="stretch", hide_index=True)
    with col_err2:
        st.markdown(
            f"""
            <div class="kpi-card accent" style="margin-bottom: 0.75rem;">
                <div class="kpi-label">⚠️ Rata-rata |Galat| Tahun 2018</div>
                <div class="kpi-value" style="color: #C62828;">{fmt_int(hasil_model['mean_err_2018'])} ton</div>
                <div class="kpi-sub">3 sampel (Sumut, Sumbar, Sumsel)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">✅ Rata-rata |Galat| Tahun Lain</div>
                <div class="kpi-value">{fmt_int(hasil_model['mean_err_other'])} ton</div>
                <div class="kpi-sub">41 sampel uji lainnya</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Tiga galat terbesar terjadi pada tahun 2018 karena koreksi penurunan produksi tajam
            tidak tercermin pada nilai produksi tahun sebelumnya (2017).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("6. Validasi Silang 5-Fold & Perbandingan Baseline Proposal")
    cv_raw = hasil_model["cv_df"]
    cv_disp = pd.DataFrame(
        {
            "Model": cv_raw["Model"],
            "Fold 1": cv_raw["R2 Fold 1"].map(lambda v: fmt_dec(v, 4)),
            "Fold 2": cv_raw["R2 Fold 2"].map(lambda v: fmt_dec(v, 4)),
            "Fold 3": cv_raw["R2 Fold 3"].map(lambda v: fmt_dec(v, 4)),
            "Fold 4": cv_raw["R2 Fold 4"].map(lambda v: fmt_dec(v, 4)),
            "Fold 5": cv_raw["R2 Fold 5"].map(lambda v: fmt_dec(v, 4)),
            "Rata-rata R²": cv_raw["Rata-rata R2"].map(lambda v: fmt_dec(v, 4)),
            "Std": cv_raw["Std R2"].map(lambda v: fmt_dec(v, 4)),
        }
    )
    st.markdown("**Hasil 5-Fold Cross Validation**")
    st.dataframe(cv_disp.style.apply(sorot_rf, axis=1), width="stretch", hide_index=True)

    base_raw = hasil_model["baseline_comp"]
    base_disp = pd.DataFrame(
        {
            "Skenario": base_raw["Skenario"],
            "Model": base_raw["Model"],
            "MAE (ton)": base_raw["MAE"].map(fmt_int),
            "RMSE (ton)": base_raw["RMSE"].map(fmt_int),
            "R²": base_raw["R2"].map(lambda v: fmt_dec(v, 4)),
            "MAPE (%)": base_raw["MAPE (%)"].map(lambda v: fmt_dec(v, 2) + "%"),
        }
    )

    def sorot_siap_rf(row):
        if row["Skenario"] == "Data siap (15 fitur)" and row["Model"] == "Random Forest":
            return ["background-color: #E8F5E9; font-weight: 600;"] * len(row)
        return [""] * len(row)

    st.markdown("**Perbandingan dengan Baseline Proposal (4 Fitur)**")
    st.dataframe(base_disp.style.apply(sorot_siap_rf, axis=1), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Rata-rata R² 5-fold CV (RF 0,9446 vs LR 0,9362) membuktikan model stabil di sebagian besar data.
            Dibandingkan baseline proposal (4 fitur), pipeline 15 fitur menurunkan MAPE secara drastis dari 37–46% menjadi 11–12%.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# 5. PREDIKSI INTERAKTIF
# ==============================================================================
with tab_pred:
    st.subheader("Simulasi Prediksi Produksi Padi")
    st.warning(
        "Catatan Penting: Model sangat bergantung pada **Produksi Tahun Sebelumnya (Produksi_Lag1)** "
        "dan kurang akurat apabila terjadi perubahan mendadak atau perubahan metode pencatatan seperti pada tahun 2018."
    )

    prov_list = sorted(df_clean["Provinsi"].unique())
    c_in1, c_in2, c_in3 = st.columns(3)

    with c_in1:
        in_prov = st.selectbox(
            "Provinsi",
            options=prov_list,
            index=0,
            help="Pilih salah satu dari 8 provinsi di Pulau Sumatera.",
        )
        in_tahun = st.number_input(
            "Tahun Prediksi",
            min_value=1994,
            max_value=2035,
            value=2020,
            step=1,
            help="Tahun target prediksi (minimal 1994 karena membutuhkan produksi tahun sebelumnya).",
        )

        hist_lag = df_clean[
            (df_clean["Provinsi"] == in_prov) & (df_clean["Tahun"] == int(in_tahun) - 1)
        ]["Produksi"]
        if not hist_lag.empty:
            default_lag = float(hist_lag.iloc[0])
            lag_info = f"Terisi otomatis dari data historis {in_prov} tahun {int(in_tahun) - 1}."
        else:
            last_row = df_clean[df_clean["Provinsi"] == in_prov].sort_values("Tahun").iloc[-1]
            default_lag = float(last_row["Produksi"])
            lag_info = f"Data tahun {int(in_tahun) - 1} belum tersedia; memakai tahun terakhir ({int(last_row['Tahun'])})."

    with c_in2:
        prov_median = df_clean[df_clean["Provinsi"] == in_prov]
        in_lag1 = st.number_input(
            "Produksi Tahun Sebelumnya (ton)",
            min_value=0.0,
            value=default_lag,
            step=10000.0,
            format="%.1f",
            help=lag_info,
        )
        in_luas = st.number_input(
            "Luas Panen (ha)",
            min_value=0.0,
            value=float(round(prov_median["Luas Panen"].median(), 1)),
            step=1000.0,
            format="%.1f",
            help="Total luas lahan panen padi dalam satuan hektar (ha).",
        )
        in_hujan = st.number_input(
            "Curah Hujan Tahunan (mm)",
            min_value=0.0,
            value=float(round(prov_median["Curah hujan"].median(), 1)),
            step=50.0,
            format="%.1f",
            help="Akumulasi curah hujan tahunan dalam milimeter (mm).",
        )

    with c_in3:
        in_lembap = st.number_input(
            "Kelembapan Rata-rata (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(round(prov_median["Kelembapan"].median(), 2)),
            step=0.5,
            format="%.2f",
            help="Persentase kelembapan udara rata-rata (rentang > 0 hingga 100%).",
        )
        in_suhu = st.number_input(
            "Suhu Rata-rata (°C)",
            min_value=0.0,
            max_value=50.0,
            value=float(round(prov_median["Suhu rata-rata"].median(), 2)),
            step=0.1,
            format="%.2f",
            help="Suhu udara rata-rata tahunan dalam derajat Celcius (°C).",
        )
        st.caption(f"ℹ️ {lag_info}")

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

            st.success(f"Prediksi untuk **{in_prov} ({int(in_tahun)})** berhasil dihitung.")
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown(
                    f"""
                    <div class="pred-card lr">
                        <div class="pred-model">Linear Regression</div>
                        <div class="pred-number">{fmt_int(pred_lr)}</div>
                        <div class="pred-unit">ton padi</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown(
                    f"""
                    <div class="pred-card rf">
                        <div class="pred-model">Random Forest (Model Terbaik)</div>
                        <div class="pred-number">{fmt_int(pred_rf)}</div>
                        <div class="pred-unit">ton padi</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with r3:
                st.markdown(
                    f"""
                    <div class="pred-card diff">
                        <div class="pred-model">Selisih Prediksi (|RF − LR|)</div>
                        <div class="pred-number">{fmt_int(selisih)}</div>
                        <div class="pred-unit">ton perbedaan antarmodel</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ==============================================================================
# 6. KESIMPULAN & KETERBATASAN
# ==============================================================================
with tab_kesimpulan:
    st.subheader("Jawaban Tiga Rumusan Masalah")
    corr_target = df_clean[["Produksi", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]].corr()[
        "Produksi"
    ]

    ck1, ck2, ck3 = st.columns(3)
    with ck1:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>1. Korelasi terhadap Produksi</h4>
                <p>
                    <strong>Luas Panen</strong> berkorelasi sangat kuat positif dengan produksi
                    (<strong>r = {fmt_dec(corr_target['Luas Panen'], 2)}</strong>). Sebaliknya, faktor iklim tahunan
                    berkorelasi sangat lemah secara langsung: <strong>Curah hujan</strong> (<strong>r = {fmt_dec(corr_target['Curah hujan'], 2)}</strong>),
                    <strong>Kelembapan</strong> (<strong>r = {fmt_dec(corr_target['Kelembapan'], 2)}</strong>), dan
                    <strong>Suhu rata-rata</strong> (<strong>r = {fmt_dec(corr_target['Suhu rata-rata'], 2)}</strong>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ck2:
        st.markdown(
            f"""
            <div class="section-card green-soft">
                <h4>2. Perbandingan Akurasi Model</h4>
                <p>
                    <strong>Random Forest</strong> unggul tipis atas <strong>Linear Regression</strong> pada data uji:
                    R² <strong>{fmt_dec(rf_test_row['R2'], 4)}</strong>, MAE <strong>{fmt_int(rf_test_row['MAE'])} ton</strong>,
                    MAPE <strong>{fmt_dec(rf_test_row['MAPE (%)'], 2)}%</strong> vs R² <strong>{fmt_dec(lr_test_row['R2'], 4)}</strong>,
                    MAE <strong>{fmt_int(lr_test_row['MAE'])} ton</strong>, MAPE <strong>{fmt_dec(lr_test_row['MAPE (%)'], 2)}%</strong>.
                    Pada CV 5-fold: <strong>{fmt_dec(hasil_model['cv_df'].loc[1, 'Rata-rata R2'], 4)}</strong> vs
                    <strong>{fmt_dec(hasil_model['cv_df'].loc[0, 'Rata-rata R2'], 4)}</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ck3:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>3. Faktor Paling Dominan</h4>
                <p>
                    Fitur <strong>Produksi_Lag1</strong> (produksi tahun sebelumnya) mendominasi keputusan model dengan
                    <em>feature importance</em> sebesar <strong>{fmt_dec(hasil_model['rf_importance']['Produksi_Lag1']*100, 2)}%</strong>,
                    diikuti <strong>Luas Panen</strong> sebesar <strong>{fmt_dec(hasil_model['rf_importance']['Luas Panen']*100, 2)}%</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Keterbatasan & Saran Pengembangan")
    avg_1617 = float(df_clean[df_clean["Tahun"].isin([2016, 2017])]["Produktivitas"].mean())
    avg_lain = float(df_clean[~df_clean["Tahun"].isin([2016, 2017])]["Produktivitas"].mean())
    cl1, cl2 = st.columns(2)
    with cl1:
        st.markdown(
            f"""
            <div class="section-card">
                <h4>Keterbatasan Penelitian</h4>
                <ul>
                    <li><strong>Data uji terbatas:</strong> hanya 44 baris (20% dari 216), sehingga 3 anomali tahun 2018 berdampak besar pada metrik uji.</li>
                    <li><strong>Anomali 2016–2017:</strong> produktivitas melonjak di seluruh provinsi (~{fmt_dec(avg_1617, 2)} ton/ha vs ~{fmt_dec(avg_lain, 2)} ton/ha di tahun lain).</li>
                    <li><strong>Ketergantungan fitur lag:</strong> bobot <strong>Produksi_Lag1</strong> &gt;93% membuat model lambat merespons perubahan mendadak seperti tahun 2018.</li>
                    <li><strong>Iklim agregat tahunan:</strong> kurang sensitif menangkap variasi musiman tanaman padi.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cl2:
        st.markdown(
            """
            <div class="section-card">
                <h4>Saran Pengembangan</h4>
                <ul>
                    <li>Gunakan <strong>pembagian data berbasis waktu</strong> (<em>time-based split</em>) untuk evaluasi peramalan yang lebih realistis.</li>
                    <li>Terapkan <strong>GridSearchCV</strong> untuk optimasi <em>hyperparameter</em> Random Forest.</li>
                    <li>Eksplorasi algoritma lain seperti <strong>XGBoost</strong> atau <strong>Support Vector Regression (SVR)</strong>.</li>
                    <li>Gunakan data iklim beresolusi bulanan/musiman bila tersedia.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown(
    """
    <div class="app-footer">
        <strong>Prediksi Produksi Padi di Pulau Sumatera (1993–2020)</strong> ·
        Mata Kuliah Pembelajaran Mesin · Ikhsan (3-TI-C) ·
        Sumber Data: Badan Pusat Statistik (BPS) &amp; BMKG
    </div>
    """,
    unsafe_allow_html=True,
)
