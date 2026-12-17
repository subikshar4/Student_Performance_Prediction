import io
import json
import math
import secrets
import threading
import time
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

from src.predict import (
    ModelCompatibilityError,
    predict_student,
    predict_students,
)


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "student_performance.csv"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

app = Flask(
    __name__,
    template_folder=str(ROOT_DIR / "templates"),
    static_folder=str(ROOT_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

FEATURE_RANGES = {
    "attendance_percent": (0, 100),
    "internal_marks": (0, 100),
    "study_hours_per_week": (0, 40),
    "assignment_completion_rate": (0, 100),
    "previous_gpa": (0, 4),
    "part_time_job_hours": (0, 40),
    "sleep_hours_per_night": (0, 12),
}
FEATURE_FIELDS = tuple(FEATURE_RANGES)
FEATURE_LABELS = {
    "attendance_percent": "Attendance Percentage",
    "internal_marks": "Internal Marks",
    "study_hours_per_week": "Study Hours per Week",
    "assignment_completion_rate": "Assignment Completion Rate",
    "previous_gpa": "Previous GPA",
    "part_time_job_hours": "Part-Time Job Hours",
    "sleep_hours_per_night": "Sleep Hours per Night",
}
BULK_ROW_LIMIT = 5000
DOWNLOAD_TTL_SECONDS = 60 * 60
DOWNLOAD_CACHE_LIMIT = 50
_DOWNLOADS: dict[str, tuple[float, bytes]] = {}
_DOWNLOADS_LOCK = threading.Lock()


def _render_index(error: str | None = None, status: int = 200, form_values=None):
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return (
        render_template(
            "index.html",
            error=error,
            form_values=form_values or {},
            feature_ranges=FEATURE_RANGES,
            feature_labels=FEATURE_LABELS,
            metrics=metrics,
        ),
        status,
    )


def _validate_student(values: dict[str, str]) -> tuple[dict[str, float] | None, str | None]:
    student = {}
    for field in FEATURE_FIELDS:
        try:
            value = float(values[field])
        except (KeyError, TypeError, ValueError):
            return None, f"Enter a valid number for {FEATURE_LABELS[field]}."

        minimum, maximum = FEATURE_RANGES[field]
        if not math.isfinite(value) or not minimum <= value <= maximum:
            return (
                None,
                f"{FEATURE_LABELS[field]} must be between {minimum} and {maximum}.",
            )
        student[field] = value
    return student, None


def _friendly_model_error():
    return (
        render_template(
            "error.html",
            title="Prediction model not found",
            message=(
                "The trained model is missing. In the project terminal, run "
                "`python src/train_model.py` and then try again."
            ),
        ),
        503,
    )


def _model_compatibility_error(error: ModelCompatibilityError):
    return (
        render_template(
            "error.html",
            title="Model environment mismatch",
            message=str(error),
        ),
        503,
    )


def _class_averages() -> dict[str, float] | None:
    if not DATA_PATH.exists():
        return None
    data = pd.read_csv(DATA_PATH)
    if any(field not in data.columns for field in FEATURE_FIELDS):
        return None
    return data.loc[:, list(FEATURE_FIELDS)].mean(numeric_only=True).to_dict()


def _cache_csv(csv_bytes: bytes) -> str:
    now = time.time()
    with _DOWNLOADS_LOCK:
        expired = [
            token
            for token, (created_at, _) in _DOWNLOADS.items()
            if now - created_at > DOWNLOAD_TTL_SECONDS
        ]
        for token in expired:
            del _DOWNLOADS[token]

        while len(_DOWNLOADS) >= DOWNLOAD_CACHE_LIMIT:
            oldest = min(_DOWNLOADS, key=lambda token: _DOWNLOADS[token][0])
            del _DOWNLOADS[oldest]

        token = secrets.token_urlsafe(24)
        _DOWNLOADS[token] = (now, csv_bytes)
    return token


@app.get("/")
def index():
    return _render_index()


@app.post("/predict")
def predict():
    form_values = request.form.to_dict()
    student, error = _validate_student(form_values)
    if error is not None or student is None:
        return _render_index(
            error or "Enter a valid number for every student feature.",
            400,
            form_values,
        )

    try:
        predicted_grade, risk_level = predict_student(student)
    except FileNotFoundError:
        return _friendly_model_error()
    except ModelCompatibilityError as error:
        return _model_compatibility_error(error)

    class_averages = _class_averages()
    chart_average_values = None
    if class_averages is not None:
        chart_average_values = [
            (class_averages[field] - FEATURE_RANGES[field][0])
            / (FEATURE_RANGES[field][1] - FEATURE_RANGES[field][0])
            * 100
            for field in FEATURE_FIELDS
        ]
    return render_template(
        "result.html",
        predicted_grade=predicted_grade,
        risk_level=risk_level,
        student=student,
        feature_labels=FEATURE_LABELS,
        class_averages=class_averages,
        chart_student_values=[
            (student[field] - FEATURE_RANGES[field][0])
            / (FEATURE_RANGES[field][1] - FEATURE_RANGES[field][0])
            * 100
            for field in FEATURE_FIELDS
        ],
        chart_average_values=chart_average_values,
    )


@app.post("/upload")
def upload():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return _render_index("Choose a CSV file to upload.", 400)
    if Path(secure_filename(uploaded_file.filename)).suffix.lower() != ".csv":
        return _render_index("Upload a file with the .csv extension.", 400)

    try:
        uploaded_data = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return _render_index("The uploaded file is not a readable CSV.", 400)

    missing_columns = [
        field for field in FEATURE_FIELDS if field not in uploaded_data.columns
    ]
    if missing_columns:
        return _render_index(
            "CSV is missing required columns: " + ", ".join(missing_columns),
            400,
        )
    if uploaded_data.empty:
        return _render_index("The uploaded CSV contains no student rows.", 400)
    if len(uploaded_data) > BULK_ROW_LIMIT:
        return _render_index(
            f"Upload no more than {BULK_ROW_LIMIT} students at a time.", 400
        )

    numeric_features = uploaded_data.loc[:, list(FEATURE_FIELDS)].apply(
        pd.to_numeric, errors="coerce"
    )
    for position, row in numeric_features.iterrows():
        for field in FEATURE_FIELDS:
            value = row[field]
            minimum, maximum = FEATURE_RANGES[field]
            if pd.isna(value) or not math.isfinite(float(value)):
                return _render_index(
                    f"CSV row {position + 2}: {FEATURE_LABELS[field]} must be a finite number.",
                    400,
                )
            if not minimum <= float(value) <= maximum:
                return _render_index(
                    f"CSV row {position + 2}: {FEATURE_LABELS[field]} "
                    f"must be between {minimum} and {maximum}.",
                    400,
                )

    try:
        predictions = predict_students(numeric_features.to_dict(orient="records"))
    except FileNotFoundError:
        return _friendly_model_error()
    except ModelCompatibilityError as error:
        return _model_compatibility_error(error)

    student_ids = (
        uploaded_data["student_id"].fillna("").astype(str).tolist()
        if "student_id" in uploaded_data.columns
        else []
    )
    results = []
    csv_rows = []
    for index, (grade, risk) in enumerate(predictions):
        student_id = student_ids[index] if student_ids else None
        if not student_id:
            student_id = f"Student {index + 1}"
        if student_id.lstrip().startswith(("=", "+", "-", "@")):
            student_id = "'" + student_id
        results.append(
            {
                "student_id": student_id,
                "predicted_grade": grade,
                "risk_level": risk,
            }
        )
        csv_rows.append(
            {
                "student_id": student_id,
                "predicted_grade": round(grade, 1),
                "risk_level": risk,
            }
        )

    csv_bytes = pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8")
    download_token = _cache_csv(csv_bytes)
    return render_template(
        "bulk_result.html",
        results=results,
        download_token=download_token,
    )


@app.get("/download/<token>")
def download_results(token: str):
    with _DOWNLOADS_LOCK:
        cached = _DOWNLOADS.get(token)
    if cached is None or time.time() - cached[0] > DOWNLOAD_TTL_SECONDS:
        abort(404)
    return send_file(
        io.BytesIO(cached[1]),
        mimetype="text/csv",
        as_attachment=True,
        download_name="student_predictions.csv",
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.errorhandler(413)
def request_entity_too_large(error):
    return _render_index(
        "The uploaded file is too large (maximum 5 MB).",
        error.code or 413,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
