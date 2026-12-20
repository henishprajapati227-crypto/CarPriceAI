"""Train and compare models for Indian used-car resale price prediction.
Run: python train_model.py
"""
from pathlib import Path
import json, re, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "CarPrice_Assignment.csv"
MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "car_price_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

NUMERIC = ["year", "km_driven", "mileage", "engine", "max_power", "seats", "car_age"]
CATEGORICAL = ["name", "fuel", "seller_type", "transmission", "owner"]
TARGET = "selling_price"
CURRENT_YEAR = 2026

def number(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"[-+]?[0-9]*\.?[0-9]+", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan

def load_and_clean(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError("Dataset missing. Run: python download_dataset.py")
    df = pd.read_csv(path)
    required = ["name", "year", "selling_price", "km_driven", "fuel", "seller_type", "transmission", "owner"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    for col in ["mileage", "engine", "max_power", "seats"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["year", "selling_price", "km_driven", "seats"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["mileage", "engine", "max_power"]:
        df[col] = df[col].apply(number)
    df["car_age"] = CURRENT_YEAR - df["year"]
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    df = df.dropna(subset=["selling_price", "year", "km_driven"])
    df = df[(df.selling_price > 10000) & (df.selling_price < 50000000)]
    df = df[(df.year >= 1980) & (df.year <= CURRENT_YEAR) & (df.km_driven >= 0)]
    df = df.drop_duplicates().reset_index(drop=True)
    return df

def build_pipeline(model):
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=False))])
    prep = ColumnTransformer([("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)])
    reg = Pipeline([("preprocessor", prep), ("regressor", model)])
    # Log-transform target to reduce the influence of the long high-price tail.
    return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1)

def main():
    df = load_and_clean()
    features = NUMERIC + CATEGORICAL
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=250, learning_rate=0.05, max_depth=3, random_state=42),
    }
    results, fitted = {}, {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator)
        pipe.fit(X_train, y_train)
        pred = np.maximum(pipe.predict(X_test), 0)
        results[name] = {
            "mae": round(float(mean_absolute_error(y_test, pred)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
            "r2": round(float(r2_score(y_test, pred)), 4),
        }
        fitted[name] = pipe
        print(f"{name:20s} MAE=₹{results[name]['mae']:,.0f} RMSE=₹{results[name]['rmse']:,.0f} R2={results[name]['r2']:.4f}")
    best = min(results, key=lambda n: results[n]["rmse"])
    joblib.dump(fitted[best], MODEL_PATH)
    payload = {
        "project": "Indian Used Car Price Prediction",
        "currency": "INR",
        "best_model": best,
        "best_metrics": results[best],
        "all_models": results,
        "dataset_info": {
            "records": int(len(df)), "raw_records": int(len(pd.read_csv(DATA_PATH))),
            "features": len(features), "target": TARGET,
            "price_min": int(df[TARGET].min()), "price_max": int(df[TARGET].max()),
            "price_median": int(df[TARGET].median()),
            "year_min": int(df.year.min()), "year_max": int(df.year.max()),
            "brands": int(df.name.str.split().str[0].nunique()),
        },
        "input_options": {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL},
        "numeric_ranges": {c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())} for c in NUMERIC if df[c].notna().any()},
        "features": features,
        "data_source": "Kaggle Vehicle Dataset from CarDekho - Car details v3.csv",
        "test_size": 0.2,
        "random_state": 42,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nClean records: {len(df):,} | Best model: {best} | Test R2: {results[best]['r2']}")
    print(f"Saved model: {MODEL_PATH}\nSaved metrics: {METRICS_PATH}")

if __name__ == "__main__":
    main()
