from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "student_performance.csv"
MODEL_PATH = ROOT_DIR / "models" / "student_rf_pipeline.pkl"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"


def train_model() -> Pipeline:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Run `python src/generate_dataset.py` first."
        )

    df = pd.read_csv(DATA_PATH)
    if "final_grade" not in df.columns:
        raise ValueError("Dataset must contain a 'final_grade' target column.")

    features = df.drop(columns=["student_id", "final_grade"], errors="ignore")
    target = df["final_grade"]
    if features.empty:
        raise ValueError("Dataset must contain at least one feature column.")

    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    metrics = {
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(rmse),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "scikit_learn_version": sklearn.__version__,
    }
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {metrics['r2']:.4f}")
    print(f"MAE: {metrics['mae']:.2f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved trained pipeline to {MODEL_PATH}")
    print(f"Saved evaluation metrics to {METRICS_PATH}")
    return pipeline


if __name__ == "__main__":
    train_model()
