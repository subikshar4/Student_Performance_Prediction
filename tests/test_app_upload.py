import io
import unittest
from unittest.mock import patch

from app import FEATURE_FIELDS, app


class UploadPredictionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload_csv(self, include_student_id: bool):
        headers = (["student_id"] if include_student_id else []) + list(FEATURE_FIELDS)
        values = (["SAMPLE-1"] if include_student_id else []) + [
            "88",
            "76",
            "12",
            "90",
            "3.2",
            "5",
            "7.5",
        ]
        csv_content = ",".join(headers) + "\n" + ",".join(values) + "\n"
        return self.client.post(
            "/upload",
            data={"file": (io.BytesIO(csv_content.encode("utf-8")), "sample.csv")},
            content_type="multipart/form-data",
        )

    @patch("app.predict_students", return_value=[(82.5, "Low Risk")])
    def test_upload_with_student_id_returns_prediction(self, predict_students):
        response = self.upload_csv(include_student_id=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"SAMPLE-1", response.data)
        predict_students.assert_called_once()

    @patch("app.predict_students", return_value=[(82.5, "Low Risk")])
    def test_upload_without_student_id_uses_row_number(self, predict_students):
        response = self.upload_csv(include_student_id=False)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Student 1", response.data)
        predict_students.assert_called_once()


if __name__ == "__main__":
    unittest.main()
