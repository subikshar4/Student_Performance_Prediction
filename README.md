# Student Performance Prediction System

## Setup in VS Code

1. Open this folder in VS Code (`File > Open Folder`).
2. Open the integrated terminal (`Ctrl + `` `).
3. Create a virtual environment:
   python -m venv venv
4. Activate it:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`
5. Install dependencies:
   pip install -r requirements.txt

## Generate Data and Train Model

6. Generate synthetic dataset (if no CSV exists):
   python src/generate_dataset.py
7. Train the Random Forest model:
   python src/train_model.py
   You should see RMSE, R², and MAE printed, and `models/student_rf_pipeline.pkl` created.
   Run training and the app with the same activated virtual environment. The scikit-learn version is pinned because saved models may not work across versions.

## Run the Flask App

8. Start the web application:
   python app.py
9. Open your browser to: http://127.0.0.1:5000
10. Fill in the form and click "Predict Final Grade".

## Bulk CSV Prediction

Use the bulk upload form on the home page. The CSV must contain these columns:

`attendance_percent`, `internal_marks`, `study_hours_per_week`, `assignment_completion_rate`, `previous_gpa`, `part_time_job_hours`, and `sleep_hours_per_night`.

An optional `student_id` column is shown in the results. Values must be within the same ranges as the individual prediction form. The results page provides a CSV download.
