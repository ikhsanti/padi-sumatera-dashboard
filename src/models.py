"""
Modul training dan evaluasi model untuk prediksi produksi padi di Pulau Sumatera.
Logika diporting langsung dari notebook Modelling_Evaluasi_Padi_Sumatera.ipynb.
"""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import RANDOM_STATE, TEST_SIZE


def hitung_metrik(y_true: pd.Series, y_pred: np.ndarray) -> List[float]:
    """Menghitung MAE, RMSE, R2, dan MAPE (%)."""
    return [
        float(mean_absolute_error(y_true, y_pred)),
        float(np.sqrt(mean_squared_error(y_true, y_pred))),
        float(r2_score(y_true, y_pred)),
        float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    ]


def train_and_evaluate(
    df_raw: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    split_data: Dict[str, object],
) -> Dict[str, object]:
    """
    Melatih LinearRegression dan RandomForestRegressor(n_estimators=100, random_state=42),
    menghitung seluruh metrik evaluasi, prediksi data uji, analisis galat 2018,
    feature importance RF, koefisien LR, baseline proposal (4 fitur), dan CV 5-fold.
    """
    X_train_s = split_data["X_train_s"]
    X_test_s = split_data["X_test_s"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]
    meta_test = split_data["meta_test"]

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }

    for model in models.values():
        model.fit(X_train_s, y_train)

    lr: LinearRegression = models["Linear Regression"]
    rf: RandomForestRegressor = models["Random Forest"]

    # Evaluasi Train & Test
    baris_eval = []
    for nama, model in models.items():
        baris_eval.append([nama, "Train"] + hitung_metrik(y_train, model.predict(X_train_s)))
        baris_eval.append([nama, "Test"] + hitung_metrik(y_test, model.predict(X_test_s)))

    eval_df = pd.DataFrame(baris_eval, columns=["Model", "Data", "MAE", "RMSE", "R2", "MAPE (%)"])

    # Prediksi data uji
    y_pred_lr = lr.predict(X_test_s)
    y_pred_rf = rf.predict(X_test_s)

    hasil_test = meta_test.copy()
    hasil_test["Aktual"] = y_test.values
    hasil_test["Pred_LR"] = y_pred_lr
    hasil_test["Pred_RF"] = y_pred_rf
    hasil_test["Residual_LR"] = hasil_test["Aktual"] - hasil_test["Pred_LR"]
    hasil_test["Residual_RF"] = hasil_test["Aktual"] - hasil_test["Pred_RF"]
    hasil_test = hasil_test.sort_values(["Provinsi", "Tahun"]).reset_index(drop=True)

    # 5 galat terbesar RF dan perbandingan 2018 vs tahun lain
    top5_errors = (
        hasil_test.reindex(hasil_test["Residual_RF"].abs().sort_values(ascending=False).index)
        .head(5)[["Provinsi", "Tahun", "Aktual", "Pred_RF", "Residual_RF"]]
        .reset_index(drop=True)
    )
    abs_err_rf = hasil_test["Residual_RF"].abs()
    mean_err_2018 = float(abs_err_rf[hasil_test["Tahun"] == 2018].mean())
    mean_err_other = float(abs_err_rf[hasil_test["Tahun"] != 2018].mean())

    # Feature importance RF & Koefisien LR
    rf_importance = pd.Series(rf.feature_importances_, index=X_train_s.columns).sort_values(
        ascending=False
    )
    lr_coef = pd.Series(lr.coef_, index=X_train_s.columns)
    lr_coef = lr_coef.reindex(lr_coef.abs().sort_values(ascending=False).index)

    # Perbandingan dengan baseline proposal (4 fitur, data asli)
    fitur_base = ["Luas Panen", "Curah hujan", "Kelembapan", "Suhu rata-rata"]
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        df_raw[fitur_base],
        df_raw["Produksi"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    sc_b = StandardScaler().fit(Xb_tr)
    baris_base = []
    for nama, model in [
        ("Linear Regression", LinearRegression()),
        ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)),
    ]:
        model.fit(sc_b.transform(Xb_tr), yb_tr)
        baris_base.append(
            ["Baseline proposal (4 fitur)", nama]
            + hitung_metrik(yb_te, model.predict(sc_b.transform(Xb_te)))
        )

    akhir = eval_df[eval_df["Data"] == "Test"].drop(columns="Data").copy()
    akhir.insert(0, "Skenario", "Data siap (15 fitur)")
    baseline_comp = pd.concat(
        [pd.DataFrame(baris_base, columns=akhir.columns), akhir], ignore_index=True
    )

    # Validasi silang 5-fold (KFold shuffle=True, random_state=42)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for nama, model in [
        ("Linear Regression", LinearRegression()),
        ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)),
    ]:
        skor = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=kf, scoring="r2")
        cv_rows.append(
            {
                "Model": nama,
                "R2 Fold 1": float(skor[0]),
                "R2 Fold 2": float(skor[1]),
                "R2 Fold 3": float(skor[2]),
                "R2 Fold 4": float(skor[3]),
                "R2 Fold 5": float(skor[4]),
                "Rata-rata R2": float(skor.mean()),
                "Std R2": float(skor.std()),
            }
        )
    cv_df = pd.DataFrame(cv_rows)

    return {
        "models": models,
        "lr": lr,
        "rf": rf,
        "eval_df": eval_df,
        "hasil_test": hasil_test,
        "top5_errors": top5_errors,
        "mean_err_2018": mean_err_2018,
        "mean_err_other": mean_err_other,
        "rf_importance": rf_importance,
        "lr_coef": lr_coef,
        "baseline_comp": baseline_comp,
        "cv_df": cv_df,
    }
