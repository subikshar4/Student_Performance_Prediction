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

## Run the Flask App

8. Start the web application:
   python app.py
9. Open your browser to: http://127.0.0.1:5000
10. Fill in the form and click "Predict Final Grade".