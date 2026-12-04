"""Pelatihan model harga mobil bekas Carmudi.
Jalankan dari direktori utama dashboard:
    python latih_model.py
Menghasilkan model_terbaik.joblib dan hasil_pemodelan.joblib.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Carmudi_Final_Dataset.xlsx"
TARGET = "price"
FITUR = ["brand", "year", "mileage_km", "transmisi", "tipe_bahan_bakar",
         "engine_cc_clean", "kapasitas_kursi", "velg_depan_inci"]
KATEGORIK = ["brand", "transmisi", "tipe_bahan_bakar"]
NUMERIK = [c for c in FITUR if c not in KATEGORIK]


def buat_pipeline(estimator):
    numerik = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    kategorik = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    praolah = ColumnTransformer([
        ("numerik", numerik, NUMERIK),
        ("kategorik", kategorik, KATEGORIK)
    ])
    return Pipeline([("praolah", praolah), ("model", estimator)])


def metrik(y_asli, y_prediksi):
    return {
        "MAE": float(mean_absolute_error(y_asli, y_prediksi)),
        "RMSE": float(np.sqrt(mean_squared_error(y_asli, y_prediksi))),
        "R2": float(r2_score(y_asli, y_prediksi))
    }


def main():
    train = pd.read_excel(DATA, sheet_name="Training")
    test = pd.read_excel(DATA, sheet_name="Testing")
    for nama, df in [("Training", train), ("Testing", test)]:
        hilang = [c for c in FITUR + [TARGET] if c not in df.columns]
        if hilang:
            raise ValueError(f"Kolom tidak ditemukan pada sheet {nama}: {hilang}")
        if df[TARGET].isna().any():
            raise ValueError(f"Target price memiliki missing value pada sheet {nama}.")

    # Duplikasi persis dihapus dari data latih agar tidak memberi bobot berlebih.
    train_asli = len(train)
    train = train.drop_duplicates(subset=FITUR + [TARGET]).copy()

    # Tandai baris testing yang identik dengan baris training. Evaluasi utama tetap
    # memakai seluruh sheet Testing sesuai rancangan; evaluasi bebas-overlap juga
    # dilaporkan agar potensi kebocoran data terlihat transparan.
    kunci = FITUR + [TARGET]
    train_keys = set(map(tuple, train[kunci].astype(object).to_numpy()))
    overlap = test[kunci].astype(object).apply(tuple, axis=1).isin(train_keys)
    test_bersih = test.loc[~overlap].copy()

    model_dict = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=350, min_samples_leaf=2, random_state=42,
            n_jobs=-1, max_features=0.9
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.04, max_depth=2,
            loss="huber", random_state=42, subsample=0.9
        )
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    hasil_cv, pipelines = [], {}
    for nama, estimator in model_dict.items():
        pipe = buat_pipeline(estimator)
        skor = cross_validate(
            pipe, train[FITUR], train[TARGET], cv=cv,
            scoring={"mae": "neg_mean_absolute_error",
                     "rmse": "neg_root_mean_squared_error", "r2": "r2"},
            n_jobs=-1, return_train_score=False
        )
        hasil_cv.append({
            "Model": nama,
            "CV MAE": float(-skor["test_mae"].mean()),
            "CV RMSE": float(-skor["test_rmse"].mean()),
            "CV R²": float(skor["test_r2"].mean()),
            "Simpangan Baku MAE": float(skor["test_mae"].std())
        })
        pipelines[nama] = pipe

    tabel_cv = pd.DataFrame(hasil_cv).sort_values("CV MAE").reset_index(drop=True)
    terbaik_nama = tabel_cv.loc[0, "Model"]
    terbaik = pipelines[terbaik_nama]
    terbaik.fit(train[FITUR], train[TARGET])

    pred_test = terbaik.predict(test[FITUR])
    evaluasi_test = metrik(test[TARGET], pred_test)
    pred_bersih = terbaik.predict(test_bersih[FITUR]) if len(test_bersih) else np.array([])
    evaluasi_bersih = metrik(test_bersih[TARGET], pred_bersih) if len(test_bersih) else {}

    # Permutation importance pada test tanpa baris identik training.
    sumber_importance = test_bersih if len(test_bersih) >= 10 else test
    skor_importance = permutation_importance(
        terbaik, sumber_importance[FITUR], sumber_importance[TARGET],
        n_repeats=8, random_state=42, scoring="neg_mean_absolute_error", n_jobs=-1
    )
    importance = pd.DataFrame({
        "Fitur": FITUR,
        "Penurunan Skor": skor_importance.importances_mean,
        "Simpangan Baku": skor_importance.importances_std
    }).sort_values("Penurunan Skor", ascending=False).reset_index(drop=True)

    hasil = {
        "model_terbaik": terbaik_nama,
        "fitur": FITUR,
        "target": TARGET,
        "cv": tabel_cv,
        "evaluasi_testing": evaluasi_test,
        "evaluasi_testing_tanpa_overlap": evaluasi_bersih,
        "prediksi_testing": pd.DataFrame({
            "Harga Aktual": test[TARGET].to_numpy(),
            "Harga Prediksi": pred_test,
            "Residual": test[TARGET].to_numpy() - pred_test,
            "Overlap Training": overlap.to_numpy()
        }),
        "feature_importance": importance,
        "diagnostik": {
            "jumlah_training_awal": int(train_asli),
            "duplikat_training_dihapus": int(train_asli-len(train)),
            "jumlah_training_model": int(len(train)),
            "jumlah_testing": int(len(test)),
            "testing_overlap_training": int(overlap.sum()),
            "jumlah_testing_tanpa_overlap": int(len(test_bersih))
        }
    }
    joblib.dump(terbaik, ROOT / "model_terbaik.joblib")
    joblib.dump(hasil, ROOT / "hasil_pemodelan.joblib")
    tabel_cv.to_csv(ROOT / "perbandingan_model.csv", index=False)
    print("Model terbaik:", terbaik_nama)
    print("Cross-validation:\n", tabel_cv.to_string(index=False))
    print("Evaluasi seluruh Testing:", evaluasi_test)
    print("Evaluasi Testing tanpa overlap:", evaluasi_bersih)
    print("Diagnostik:", hasil["diagnostik"])
    print("File tersimpan: model_terbaik.joblib, hasil_pemodelan.joblib")

if __name__ == "__main__":
    main()
