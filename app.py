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
    initial_sidebar_state="expanded",
)


# ==============================================================================
# HELPER FORMAT ANGKA INDONESIA & TEMA PLOTLY DARK GLASS
# ==============================================================================
def fmt_int(nilai: float) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik (contoh: 1.234.567)."""
    return f"{nilai:,.0f}".replace(",", ".")


def fmt_dec(nilai: float, desimal: int = 2) -> str:
    """Format bilangan desimal dengan titik ribuan dan koma desimal."""
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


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
    "Aceh": "#38BDF8",
    "Bengkulu": "#10B981",
    "Jambi": "#FB923C",
    "Lampung": "#F59E0B",
    "Riau": "#22D3EE",
    "Sumatera Barat": "#34D399",
    "Sumatera Selatan": "#60A5FA",
    "Sumatera Utara": "#A78BFA",
}

COLOR_LR = "#38BDF8"
COLOR_RF = "#10B981"


def style_plotly(fig: go.Figure, height: int = 390, legend_horizontal: bool = False) -> go.Figure:
    """Menerapkan tema Plotly dark glassmorphism dengan format angka Indonesia."""
    layout_kwargs = dict(
        template="plotly_dark",
        height=height,
        font=dict(family="Inter, sans-serif", size=12, color="#CBD5E1"),
        title_font=dict(size=14, color="#F8FAFC"),
        separators=",.",
        paper_bgcolor="rgba(11, 33, 56, 0.72)",
        plot_bgcolor="rgba(6, 20, 38, 0.55)",
        margin=dict(l=48, r=24, t=54, b=44),
        hoverlabel=dict(bgcolor="#0B2138", bordercolor="#38BDF8", font_color="#F8FAFC", font_size=12),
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
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.14)",
        zeroline=False,
        linecolor="rgba(56, 189, 248, 0.25)",
        tickfont=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.14)",
        zeroline=False,
        linecolor="rgba(56, 189, 248, 0.25)",
        tickfont=dict(color="#94A3B8"),
    )
    return fig


# ==============================================================================
# CSS KUSTOM — DARK GLASSMORPHIC COMMAND CENTER (MIDNIGHT NAVY + CYAN GLOW)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #F8FAFC;
    }

    .stApp {
        background: radial-gradient(circle at 15% 10%, #0D2847 0%, #061426 45%, #020B18 100%);
    }

    section[data-testid="stSidebar"] {
        background: #051121;
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .block-container {
        max-width: 1260px;
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }

    /* Header Command Center */
    .cc-header {
        background: rgba(11, 33, 56, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.15rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35), 0 0 22px rgba(56, 189, 248, 0.08);
        backdrop-filter: blur(10px);
    }
    .cc-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 0.2rem 0;
        letter-spacing: -0.01em;
    }
    .cc-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin: 0;
    }
    .cc-pill {
        background: rgba(15, 42, 70, 0.9);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #E0F2FE;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.45rem 0.9rem;
        border-radius: 999px;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.15);
    }

    /* Kartu KPI Bento Glass */
    .kpi-card {
        background: rgba(11, 33, 56, 0.78);
        border: 1px solid rgba(56, 189, 248, 0.26);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
        height: 100%;
    }
    .kpi-card.emerald {
        border-color: rgba(16, 185, 129, 0.45);
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28), 0 0 16px rgba(16, 185, 129, 0.12);
    }
    .kpi-card.amber {
        border-color: rgba(251, 146, 60, 0.45);
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28), 0 0 16px rgba(251, 146, 60, 0.1);
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
        margin-bottom: 0.28rem;
    }
    .kpi-delta-cyan {
        font-size: 0.8rem;
        font-weight: 500;
        color: #38BDF8;
    }
    .kpi-delta-emerald {
        font-size: 0.8rem;
        font-weight: 600;
        color: #34D399;
    }
    .kpi-delta-amber {
        font-size: 0.8rem;
        font-weight: 600;
        color: #FB923C;
    }

    /* Kartu Bento Konten */
    .glass-card {
        background: rgba(11, 33, 56, 0.76);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    }
    .glass-card.accent-emerald {
        border-color: rgba(16, 185, 129, 0.4);
    }
    .glass-card h4 {
        margin: 0 0 0.5rem 0;
        color: #38BDF8;
        font-size: 0.98rem;
        font-weight: 600;
    }
    .glass-card.accent-emerald h4 {
        color: #34D399;
    }
    .glass-card p, .glass-card li {
        font-size: 0.9rem;
        line-height: 1.6;
        color: #CBD5E1;
        margin-bottom: 0.35rem;
    }
    .glass-card strong {
        color: #FFFFFF;
    }

    /* Kartu Hasil Prediksi */
    .pred-card {
        background: rgba(11, 33, 56, 0.82);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 1.2rem 1.3rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    .pred-card.best {
        border-color: rgba(16, 185, 129, 0.55);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3), 0 0 18px rgba(16, 185, 129, 0.14);
    }
    .pred-card.diff {
        border-color: rgba(251, 146, 60, 0.45);
    }
    .pred-model {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .pred-card.best .pred-model {
        color: #34D399;
    }
    .pred-card.diff .pred-model {
        color: #FB923C;
    }
    .pred-number {
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .pred-unit {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }

    /* Catatan interpretasi */
    .chart-note {
        background: rgba(11, 33, 56, 0.65);
        border-left: 3px solid #38BDF8;
        padding: 0.6rem 0.9rem;
        border-radius: 0 10px 10px 0;
        font-size: 0.85rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin-top: 0.5rem;
        margin-bottom: 1.25rem;
    }
    .chart-note strong {
        color: #FFFFFF;
    }

    /* Sub-judul seksi */
    .section-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #F8FAFC;
        margin: 1.2rem 0 0.65rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid rgba(56, 189, 248, 0.18);
    }

    /* Sidebar Glass Blocks */
    .sidebar-card {
        background: rgba(15, 41, 66, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.85rem;
        font-size: 0.85rem;
        line-height: 1.65;
        color: #CBD5E1;
    }
    .sidebar-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #38BDF8;
        margin-bottom: 0.35rem;
    }

    /* Dock Tab Pill Navigasi ala Command Center */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(11, 33, 56, 0.65);
        border: 1px solid rgba(56, 189, 248, 0.2);
        padding: 0.4rem;
        border-radius: 12px;
        margin-bottom: 1.1rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.5rem 0.95rem;
        font-weight: 500;
        font-size: 0.88rem;
        color: #94A3B8;
        border-radius: 8px;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0EA5E9 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 0 14px rgba(14, 165, 233, 0.45);
    }

    /* Footer */
    .app-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(56, 189, 248, 0.18);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        font-size: 0.8rem;
        color: #64748B;
    }

    @media (max-width: 768px) {
        .cc-title { font-size: 1.25rem; }
        .kpi-value { font-size: 1.3rem; }
        .pred-number { font-size: 1.4rem; }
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
# SIDEBAR COMMAND CENTER
# ==============================================================================
with st.sidebar:
    st.markdown("### Padi Sumatera Analytics")
    st.markdown(
        """
        <div class="sidebar-card">
            <div class="sidebar-label">Identitas Project</div>
            <strong>Mata Kuliah:</strong> Pembelajaran Mesin<br>
            <strong>Mahasiswa:</strong> Ikhsan (3-TI-C)<br>
            <strong>Target:</strong> Produksi Padi (ton)
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-label">Status Dataset</div>
            <strong>Data Asli:</strong> {len(df_raw)} baris<br>
            <strong>Siap Model:</strong> {len(X)} baris ({X.shape[1]} fitur)<br>
            <strong>Latih / Uji:</strong> {len(split_data['X_train'])} / {len(split_data['X_test'])} baris<br>
            <strong>Wilayah:</strong> {df_clean['Provinsi'].nunique()} provinsi ({int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())})
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-card">
            <div class="sidebar-label">Model Aktif</div>
            • Linear Regression<br>
            • Random Forest (100 trees)
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# HEADER BAR UTAMA
# ==============================================================================
st.markdown(
    f"""
    <div class="cc-header">
        <div>
            <h1 class="cc-title">Prediksi Produksi Padi Sumatera</h1>
            <p class="cc-subtitle">Monitoring &amp; Pemodelan Produksi Berbasis Luas Panen, Iklim, dan Historis</p>
        </div>
        <div class="cc-pill">
            {int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())} &nbsp;·&nbsp;
            {df_clean['Provinsi'].nunique()} Provinsi &nbsp;·&nbsp;
            R² Terbaik {fmt_dec(rf_test_row['R2'], 4)}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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
    st.markdown(
        """
        <div class="glass-card">
            <h4>Ringkasan Masalah &amp; Tujuan</h4>
            <p>
                Perencanaan ketahanan pangan di Pulau Sumatera memerlukan estimasi produksi padi yang terukur.
                Dashboard ini memodelkan <strong>Produksi padi (ton)</strong> di 8 provinsi Sumatera berdasarkan
                <strong>Luas Panen</strong>, unsur iklim tahunan (<strong>Curah hujan</strong>,
                <strong>Kelembapan</strong>, <strong>Suhu rata-rata</strong>), serta produksi tahun sebelumnya
                (<strong>Produksi_Lag1</strong>) menggunakan <strong>Linear Regression</strong> dan <strong>Random Forest</strong>.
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
                <div class="kpi-label">Jumlah Data</div>
                <div class="kpi-value">{len(df_raw)} baris</div>
                <div class="kpi-delta-cyan">{len(X)} baris siap model ({X.shape[1]} fitur)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Cakupan Wilayah</div>
                <div class="kpi-value">{df_clean['Provinsi'].nunique()} Provinsi</div>
                <div class="kpi-delta-cyan">Aceh hingga Lampung</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Rentang Pengamatan</div>
                <div class="kpi-value">{int(df_clean['Tahun'].min())}–{int(df_clean['Tahun'].max())}</div>
                <div class="kpi-delta-cyan">{df_clean['Tahun'].nunique()} tahun historis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card emerald">
                <div class="kpi-label">R² Uji Terbaik (RF)</div>
                <div class="kpi-value">{fmt_dec(rf_test_row['R2'], 4)}</div>
                <div class="kpi-delta-emerald">MAE {fmt_int(rf_test_row['MAE'])} ton · MAPE {fmt_dec(rf_test_row['MAPE (%)'], 2)}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Perbandingan Performa Model pada Data Uji (44 Baris)</div>', unsafe_allow_html=True)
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
            return ["background-color: rgba(16, 185, 129, 0.16); color: #ECFDF5; font-weight: 600;"] * len(row)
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
    st.markdown('<div class="section-title">Filter &amp; Data Hasil Cleaning</div>', unsafe_allow_html=True)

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

    st.caption(f"Menampilkan {len(df_filt)} baris data hasil cleaning.")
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
            style_plotly(fig_tren, height=400)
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
            style_plotly(fig_avg, height=400)
            fig_avg.update_layout(showlegend=False)
            st.plotly_chart(fig_avg, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            pilih_hist = st.selectbox("Variabel Numerik (Histogram)", options=NUM_COLS, index=0)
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
                color_discrete_sequence=["#38BDF8"],
            )
            style_plotly(fig_hist, height=390)
            st.plotly_chart(fig_hist, width="stretch")

        with c4:
            st.markdown("<div style='height: 68px;'></div>", unsafe_allow_html=True)
            corr_cols = ["Tahun"] + NUM_COLS
            corr_mat = df_filt[corr_cols].corr().round(2)
            fig_corr = px.imshow(
                corr_mat,
                text_auto=True,
                color_continuous_scale="Teal",
                zmin=-1,
                zmax=1,
                title="Matriks Korelasi Variabel Numerik",
            )
            style_plotly(fig_corr, height=390)
            st.plotly_chart(fig_corr, width="stretch")

        fig_scatter = px.scatter(
            df_filt,
            x="Luas Panen",
            y="Produksi",
            color="Provinsi",
            category_orders={"Provinsi": PROV_ORDER},
            color_discrete_map=PROV_COLORS,
            hover_data=["Tahun", "Produktivitas"],
            title="Hubungan Luas Panen dan Produksi per Provinsi",
            labels={"Luas Panen": "Luas Panen (ha)", "Produksi": "Produksi (ton)"},
        )
        style_plotly(fig_scatter, height=410)
        st.plotly_chart(fig_scatter, width="stretch")

# ==============================================================================
# 3. PERSIAPAN DATA
# ==============================================================================
with tab_prep:
    st.markdown('<div class="section-title">Ringkasan Langkah Cleaning &amp; Feature Engineering</div>', unsafe_allow_html=True)
    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            """
            <div class="glass-card">
                <h4>1. Data Cleaning (Validasi Produktivitas)</h4>
                <ul>
                    <li>Menghitung rasio <strong>Produktivitas</strong> = Produksi / Luas Panen.</li>
                    <li>Ditemukan 2 baris bernilai tidak valid (&lt; 1 ton/ha): <strong>Riau 2006</strong> dan <strong>Jambi 2007</strong>.</li>
                    <li>Nilai produksi kedua baris diganti kosong lalu diimputasi dengan <strong>interpolasi linear per provinsi</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="glass-card">
                <h4>3. Seleksi Fitur &amp; Penghapusan Lag Kosong</h4>
                <ul>
                    <li>Menghapus 8 baris tahun 1993 yang belum memiliki <strong>Produksi_Lag1</strong> sehingga tersisa <strong>216 baris</strong>.</li>
                    <li>Membuang <strong>Produktivitas</strong> (mencegah kebocoran data) dan <strong>Tahun</strong> (diwakili <strong>Tahun_Relatif</strong>) menjadi total <strong>15 fitur</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="glass-card">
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
            <div class="glass-card">
                <h4>4. Pembagian Data &amp; Standardisasi</h4>
                <ul>
                    <li>Split 80:20 (<em>random_state=42</em>) menghasilkan <strong>172 data latih</strong> dan <strong>44 data uji</strong>.</li>
                    <li><strong>StandardScaler</strong> di-<em>fit</em> hanya pada data latih untuk 6 fitur numerik kontinu.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Perbandingan Sebelum &amp; Sesudah Cleaning</div>', unsafe_allow_html=True)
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

    st.markdown('<div class="section-title">Catatan Data Tahun 2016–2017</div>', unsafe_allow_html=True)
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
    st.markdown('<div class="section-title">1. Perbandingan Metrik Evaluasi (Train &amp; Test)</div>', unsafe_allow_html=True)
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
            return ["background-color: rgba(16, 185, 129, 0.16); color: #ECFDF5; font-weight: 600;"] * len(row)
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

    st.markdown('<div class="section-title">2. Aktual vs Prediksi (Data Uji)</div>', unsafe_allow_html=True)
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
                    line=dict(color="#FB923C", dash="dash"),
                )
            )
            style_plotly(fig_avp, height=380, legend_horizontal=True)
            st.plotly_chart(fig_avp, width="stretch")

    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Sebagian besar titik berada di sekitar garis ideal (y = x).
            Penyimpangan terbesar terlihat pada beberapa titik di atas garis (prediksi terlalu tinggi) yang berasal dari data tahun 2018.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">3. Plot Residual (Data Uji)</div>', unsafe_allow_html=True)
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
            fig_res.add_hline(y=0, line_dash="dash", line_color="#FB923C")
            style_plotly(fig_res, height=380)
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

    st.markdown('<div class="section-title">4. Feature Importance (RF) &amp; Koefisien (LR)</div>', unsafe_allow_html=True)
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
        style_plotly(fig_imp, height=380)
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
        style_plotly(fig_koef, height=380)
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

    st.markdown('<div class="section-title">5. Lima Galat Terbesar (RF) &amp; Perbandingan Tahun 2018</div>', unsafe_allow_html=True)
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
            <div class="kpi-card amber" style="margin-bottom: 0.75rem;">
                <div class="kpi-label">Rata-rata |Galat| Tahun 2018</div>
                <div class="kpi-value" style="color: #FB923C;">{fmt_int(hasil_model['mean_err_2018'])} ton</div>
                <div class="kpi-delta-amber">3 sampel (Sumut, Sumbar, Sumsel)</div>
            </div>
            <div class="kpi-card emerald">
                <div class="kpi-label">Rata-rata |Galat| Tahun Lain</div>
                <div class="kpi-value">{fmt_int(hasil_model['mean_err_other'])} ton</div>
                <div class="kpi-delta-emerald">41 sampel uji lainnya</div>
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

    st.markdown('<div class="section-title">6. Validasi Silang 5-Fold &amp; Perbandingan Baseline Proposal</div>', unsafe_allow_html=True)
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
            return ["background-color: rgba(16, 185, 129, 0.16); color: #ECFDF5; font-weight: 600;"] * len(row)
        return [""] * len(row)

    st.markdown("**Perbandingan dengan Baseline Proposal (4 Fitur)**")
    st.dataframe(base_disp.style.apply(sorot_siap_rf, axis=1), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="chart-note">
            <strong>Interpretasi:</strong> Rata-rata R² 5-fold CV (RF 0,9446 vs LR 0,9362) menunjukkan kestabilan model di sebagian besar pembagian data.
            Dibandingkan baseline proposal (4 fitur), pipeline 15 fitur menurunkan MAPE dari 37–46% menjadi 11–12%.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# 5. PREDIKSI INTERAKTIF
# ==============================================================================
with tab_pred:
    st.markdown('<div class="section-title">Simulasi Prediksi Produksi Padi</div>', unsafe_allow_html=True)
    st.warning(
        "Catatan: Model sangat bergantung pada **Produksi Tahun Sebelumnya (Produksi_Lag1)** "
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
        st.caption(lag_info)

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
                    <div class="pred-card">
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
                    <div class="pred-card best">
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
    st.markdown('<div class="section-title">Jawaban Tiga Rumusan Masalah</div>', unsafe_allow_html=True)
    corr_target = df_clean[["Produksi", "Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]].corr()[
        "Produksi"
    ]

    ck1, ck2, ck3 = st.columns(3)
    with ck1:
        st.markdown(
            f"""
            <div class="glass-card">
                <h4>1. Korelasi terhadap Produksi</h4>
                <p>
                    <strong>Luas Panen</strong> berkorelasi sangat kuat positif dengan produksi
                    (<strong>r = {fmt_dec(corr_target['Luas Panen'], 2)}</strong>). Faktor iklim tahunan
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
            <div class="glass-card accent-emerald">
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
            <div class="glass-card">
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

    st.markdown('<div class="section-title">Keterbatasan &amp; Saran Pengembangan</div>', unsafe_allow_html=True)
    avg_1617 = float(df_clean[df_clean["Tahun"].isin([2016, 2017])]["Produktivitas"].mean())
    avg_lain = float(df_clean[~df_clean["Tahun"].isin([2016, 2017])]["Produktivitas"].mean())
    cl1, cl2 = st.columns(2)
    with cl1:
        st.markdown(
            f"""
            <div class="glass-card">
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
            <div class="glass-card">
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
        <span><strong>Prediksi Produksi Padi di Pulau Sumatera (1993–2020)</strong> · Mata Kuliah Pembelajaran Mesin · Ikhsan (3-TI-C)</span>
        <span>Sumber Data: Badan Pusat Statistik (BPS) &amp; BMKG</span>
    </div>
    """,
    unsafe_allow_html=True,
)
