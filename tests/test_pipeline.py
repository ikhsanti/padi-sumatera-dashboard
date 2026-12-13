"""
Pengujian otomatis (pytest) untuk pipeline persiapan data dan pemodelan.
"""

import sys
from pathlib import Path

# Pastikan root project ada di sys.path saat pytest dijalankan
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep import (
    build_features,
    clean_data,
    load_raw_data,
    prepare_single_input,
    split_and_scale,
)
from src.models import train_and_evaluate


def test_cleaning_riau_2006_and_jambi_2007():
    df_raw = load_raw_data()
    df_clean, anomali = clean_data(df_raw)

    assert len(df_clean) == 224
    assert df_clean.isnull().sum().sum() == 0
    assert len(anomali) == 2

    riau_2006 = df_clean[(df_clean["Provinsi"] == "Riau") & (df_clean["Tahun"] == 2006)][
        "Produksi"
    ].iloc[0]
    jambi_2007 = df_clean[(df_clean["Provinsi"] == "Jambi") & (df_clean["Tahun"] == 2007)][
        "Produksi"
    ].iloc[0]

    assert riau_2006 > 400_000
    assert jambi_2007 > 400_000
    assert df_clean["Produktivitas"].min() >= 1.0


def test_feature_engineering_and_split():
    df_raw = load_raw_data()
    df_clean, _ = clean_data(df_raw)
    X, y, meta, feature_cols = build_features(df_clean)

    assert X.shape == (216, 15)
    assert len(y) == 216
    assert len(feature_cols) == 15
    assert "Produktivitas" not in feature_cols
    assert "Tahun" not in feature_cols

    split_data = split_and_scale(X, y, meta)
    assert split_data["X_train_s"].shape == (172, 15)
    assert split_data["X_test_s"].shape == (44, 15)
    assert len(split_data["y_train"]) == 172
    assert len(split_data["y_test"]) == 44


def test_model_metrics_and_single_prediction():
    df_raw = load_raw_data()
    df_clean, _ = clean_data(df_raw)
    X, y, meta, feature_cols = build_features(df_clean)
    split_data = split_and_scale(X, y, meta)
    res = train_and_evaluate(df_raw, X, y, split_data)

    eval_df = res["eval_df"]
    rf_test_r2 = eval_df[(eval_df["Model"] == "Random Forest") & (eval_df["Data"] == "Test")][
        "R2"
    ].iloc[0]
    lr_test_r2 = eval_df[(eval_df["Model"] == "Linear Regression") & (eval_df["Data"] == "Test")][
        "R2"
    ].iloc[0]

    assert 0.83 <= rf_test_r2 <= 0.86
    assert 0.82 <= lr_test_r2 <= 0.86

    # Uji pipeline input tunggal untuk prediksi interaktif
    df_in = prepare_single_input(
        provinsi="Aceh",
        tahun=2020,
        luas_panen=300_000.0,
        curah_hujan=1800.0,
        kelembapan=82.0,
        suhu_rata=27.0,
        produksi_lag1=1_700_000.0,
        tahun_min=int(df_clean["Tahun"].min()),
        feature_cols=feature_cols,
        scaler=split_data["scaler"],
        rain_tertiles=split_data["rain_tertiles"],
    )
    assert df_in.shape == (1, 15)
    pred_lr = float(res["lr"].predict(df_in)[0])
    pred_rf = float(res["rf"].predict(df_in)[0])
    assert pred_lr > 0
    assert pred_rf > 0
