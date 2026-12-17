import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "student_rf_pipeline.pkl"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"


class ModelCompatibilityError(RuntimeError):
    """Raised when a saved model cannot be used with the active environment."""


def _load_pipeline():
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        trained_version = metrics.get("scikit_learn_version")
        if trained_version and trained_version != sklearn.__version__:
            raise ModelCompatibilityError(
                f"The model was trained with scikit-learn {trained_version}, "
                f"but this environment has {sklearn.__version__}. "
                "Run `python src/train_model.py` in this environment."
            )

    try:
        return joblib.load(MODEL_PATH)
    except (TypeError, ValueError) as error:
        raise ModelCompatibilityError(
            "The saved model is incompatible with this Python environment. "
            "Run `python src/train_model.py` in this environment."
        ) from error


def _risk_level(predicted_grade: float) -> str:
    if predicted_grade < 50:
        return "High Risk"
    if predicted_grade < 70:
        return "Medium Risk"
    return "Low Risk"


def predict_students(input_rows: list[dict[str, Any]]) -> list[tuple[float, str]]:
    if not input_rows:
        raise ValueError("Provide at least one student to predict.")

    pipeline = _load_pipeline()
    feature_columns = list(pipeline.feature_names_in_)
    missing_columns = sorted(
        {
            column
            for input_dict in input_rows
            for column in feature_columns
            if column not in input_dict
        }
    )
    if missing_columns:
        raise ValueError(
            "Missing required feature values: " + ", ".join(missing_columns)
        )

    student_features = pd.DataFrame(
        [
            {column: input_dict[column] for column in feature_columns}
            for input_dict in input_rows
        ],
        columns=feature_columns,
    )
    predictions = pipeline.predict(student_features)
    return [
        (float(grade), _risk_level(float(grade)))
        for grade in predictions
    ]


def predict_student(input_dict: dict[str, Any]) -> tuple[float, str]:
    return predict_students([input_dict])[0]
