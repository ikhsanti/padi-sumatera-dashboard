"""
Modul persiapan data untuk prediksi produksi padi di Pulau Sumatera (1993-2020).
Logika diporting langsung dari notebook Persiapan_Data_Padi_Sumatera.ipynb.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Path default relatif terhadap root project
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "Data_Tanaman_Padi_Sumatera.csv"
CLEAN_DATA_PATH = DATA_DIR / "data_padi_clean.csv"

NUM_COLS: List[str] = [
    "Produksi",
    "Luas Panen",
    "Curah hujan",
    "Kelembapan",
    "Suhu rata-rata",
]

SCALE_COLS: List[str] = [
    "Luas Panen",
    "Curah hujan",
    "Kelembapan",
    "Suhu rata-rata",
    "Tahun_Relatif",
    "Produksi_Lag1",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Memuat dataset asli Data_Tanaman_Padi_Sumatera.csv."""
    return pd.read_csv(path)


def clean_data(df_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membersihkan data dengan validasi produktivitas (Produksi / Luas Panen).
    Baris dengan produktivitas < 1 (Riau 2006 dan Jambi 2007) dianggap tidak valid,
    diganti NaN lalu diinterpolasi secara linear per provinsi.

    Mengembalikan:
        df_clean: DataFrame hasil cleaning (224 baris, 8 kolom termasuk Produktivitas).
        perbandingan_anomali: DataFrame perbandingan sebelum & sesudah perbaikan.
    """
    df = df_raw.sort_values(["Provinsi", "Tahun"]).reset_index(drop=True).copy()
    df["Produktivitas"] = df["Produksi"] / df["Luas Panen"]

    mask = df["Produktivitas"] < 1
    sebelum = df.loc[mask, ["Provinsi", "Tahun", "Produksi", "Luas Panen", "Produktivitas"]].copy()
    sebelum = sebelum.rename(
        columns={
            "Produksi": "Produksi Sebelum",
            "Produktivitas": "Produktivitas Sebelum",
        }
    )

    df_clean = df.copy()
    df_clean.loc[mask, "Produksi"] = np.nan
    df_clean["Produksi"] = df_clean.groupby("Provinsi")["Produksi"].transform(
        lambda s: s.interpolate(method="linear")
    )
    df_clean["Produktivitas"] = df_clean["Produksi"] / df_clean["Luas Panen"]

    sesudah = df_clean.loc[mask, ["Provinsi", "Tahun", "Produksi", "Produktivitas"]].copy()
    sesudah = sesudah.rename(
        columns={
            "Produksi": "Produksi Sesudah",
            "Produktivitas": "Produktivitas Sesudah",
        }
    )

    perbandingan_anomali = pd.merge(sebelum, sesudah, on=["Provinsi", "Tahun"])
    return df_clean, perbandingan_anomali


def build_features(df_clean: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, List[str]]:
    """
    Membentuk fitur sesuai notebook:
    - Tahun_Relatif = Tahun - Tahun.min()
    - Produksi_Lag1 = shift(1) per Provinsi
    - Kategori_Curah_Hujan = qcut 3 (0=Rendah, 1=Sedang, 2=Tinggi) sebelum dropna lag
    - Menghapus baris dengan Produksi_Lag1 kosong (8 baris tahun 1993 -> 216 baris)
    - One-hot encoding Provinsi (8 kolom)
    - Membuang target, Produktivitas, dan Tahun dari fitur -> 15 fitur.
    """
    df_fe = df_clean.sort_values(["Provinsi", "Tahun"]).reset_index(drop=True).copy()

    df_fe["Tahun_Relatif"] = df_fe["Tahun"] - df_fe["Tahun"].min()
    df_fe["Produksi_Lag1"] = df_fe.groupby("Provinsi")["Produksi"].shift(1)
    df_fe["Kategori_Curah_Hujan"] = pd.qcut(
        df_fe["Curah hujan"], q=3, labels=[0, 1, 2]
    ).astype(int)

    df_fe = df_fe.dropna(subset=["Produksi_Lag1"]).reset_index(drop=True)

    df_enc = pd.get_dummies(df_fe, columns=["Provinsi"], dtype=int)
    prov_cols = [c for c in df_enc.columns if c.startswith("Provinsi_")]
    feature_cols = [
        "Luas Panen",
        "Curah hujan",
        "Kelembapan",
        "Suhu rata-rata",
        "Tahun_Relatif",
        "Produksi_Lag1",
        "Kategori_Curah_Hujan",
    ] + prov_cols

    X = df_enc[feature_cols].copy()
    y = df_enc["Produksi"].copy()
    meta = df_fe[["Provinsi", "Tahun"]].copy()
    return X, y, meta, feature_cols


def split_and_scale(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, object]:
    """
    Membagi data 80:20 (random_state=42) dan melakukan StandardScaler pada 6 fitur numerik
    kontinu (fit hanya pada data latih untuk mencegah kebocoran data).
    """
    X_train, X_test, y_train, y_test, meta_train, meta_test = train_test_split(
        X, y, meta, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_s = X_train.copy()
    X_test_s = X_test.copy()
    X_train_s[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test_s[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])

    # Batas tersil curah hujan dari data latih untuk pipeline prediksi interaktif
    rain_q33, rain_q67 = np.quantile(X_train["Curah hujan"], [1 / 3, 2 / 3])

    return {
        "X_train": X_train,
        "X_test": X_test,
        "X_train_s": X_train_s,
        "X_test_s": X_test_s,
        "y_train": y_train,
        "y_test": y_test,
        "meta_train": meta_train,
        "meta_test": meta_test,
        "scaler": scaler,
        "rain_tertiles": (float(rain_q33), float(rain_q67)),
    }


def prepare_single_input(
    provinsi: str,
    tahun: int,
    luas_panen: float,
    curah_hujan: float,
    kelembapan: float,
    suhu_rata: float,
    produksi_lag1: float,
    tahun_min: int,
    feature_cols: List[str],
    scaler: StandardScaler,
    rain_tertiles: Tuple[float, float],
) -> pd.DataFrame:
    """
    Menyiapkan satu baris input pengguna melewati pipeline transformasi yang sama
    dengan data latih (Tahun_Relatif, Kategori_Curah_Hujan dari batas tersil data latih,
    one-hot encoding Provinsi, dan StandardScaler yang sudah di-fit pada data latih).
    """
    q33, q67 = rain_tertiles
    if curah_hujan <= q33:
        kat_hujan = 0
    elif curah_hujan <= q67:
        kat_hujan = 1
    else:
        kat_hujan = 2

    row: Dict[str, float] = {col: 0 for col in feature_cols}
    row["Luas Panen"] = float(luas_panen)
    row["Curah hujan"] = float(curah_hujan)
    row["Kelembapan"] = float(kelembapan)
    row["Suhu rata-rata"] = float(suhu_rata)
    row["Tahun_Relatif"] = float(tahun - tahun_min)
    row["Produksi_Lag1"] = float(produksi_lag1)
    row["Kategori_Curah_Hujan"] = int(kat_hujan)

    prov_col = f"Provinsi_{provinsi}"
    if prov_col in row:
        row[prov_col] = 1

    df_in = pd.DataFrame([row], columns=feature_cols)
    df_in_s = df_in.copy()
    df_in_s[SCALE_COLS] = scaler.transform(df_in[SCALE_COLS])
    return df_in_s
