from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "student_performance.csv"


def generate_dataset(output_path: Path = DATA_PATH) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 500

    attendance = np.clip(rng.normal(82, 12, rows), 40, 100)
    internal_marks = np.clip(rng.normal(68, 15, rows), 20, 100)
    study_hours = np.clip(rng.normal(10, 5, rows), 0, 40)
    assignment_rate = np.clip(rng.normal(78, 18, rows), 0, 100)
    previous_gpa = np.clip(rng.normal(2.8, 0.7, rows), 0, 4)
    job_hours = np.clip(rng.normal(8, 8, rows), 0, 40)
    sleep_hours = np.clip(rng.normal(7, 1, rows), 3, 12)
    noise = rng.normal(0, 7, rows)

    final_grade = (
        0.35 * internal_marks
        + 0.25 * attendance
        + 0.20 * (study_hours * 4)
        + 0.20 * (previous_gpa * 20)
        - 0.5 * job_hours
        + 0.08 * (assignment_rate - 75)
        + 1.5 * (sleep_hours - 7)
        + noise
    )
    final_grade = np.clip(final_grade, 0, 100)

    data = pd.DataFrame(
        {
            "student_id": [f"S{index:03d}" for index in range(1, rows + 1)],
            "attendance_percent": attendance.round(1),
            "internal_marks": internal_marks.round(1),
            "study_hours_per_week": study_hours.round(1),
            "assignment_completion_rate": assignment_rate.round(1),
            "previous_gpa": previous_gpa.round(2),
            "part_time_job_hours": job_hours.round(1),
            "sleep_hours_per_night": sleep_hours.round(1),
            "final_grade": final_grade.round(1),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


if __name__ == "__main__":
    dataset = generate_dataset()
    print(f"Generated {len(dataset)} student records at {DATA_PATH}")
