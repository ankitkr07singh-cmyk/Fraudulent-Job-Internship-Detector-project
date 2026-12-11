"""Tests for training and prediction pipeline."""

import tempfile
import unittest
from pathlib import Path

from src.predict import predict_posting
from src.train import train_model


class TestFraudJobPipeline(unittest.TestCase):
    def test_train_and_predict_scam_vs_legit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir)
            metrics = train_model(output_dir=model_dir)
            self.assertGreater(metrics["num_samples"], 10)

            model_path = model_dir / "job_scam_model.joblib"
            self.assertTrue(model_path.exists())

            scam_res = predict_posting(
                role_title="Work from home data entry",
                salary_info="INR 80,000/week no experience needed",
                recruiter_contact="Telegram @fast_hire",
                application_notes="Pay refundable registration fee INR 1,500",
                description="Urgent hiring! Instant offer letter, no interview.",
                model_path=model_path,
            )
            self.assertEqual(scam_res.risk_level, "High Risk")
            self.assertGreaterEqual(scam_res.risk_score, 65)
            self.assertIn("upfront_fee_or_deposit", scam_res.triggered_flags)

            legit_res = predict_posting(
                role_title="Software Engineering Intern",
                company_name="Acme Corp",
                salary_info="INR 15,000/month stipend",
                recruiter_contact="careers@acmecorp.com",
                application_notes="Technical interview and coding test on official portal",
                description="Build backend services in Python and SQL with mentorship.",
                model_path=model_path,
            )
            self.assertEqual(legit_res.risk_level, "Low Risk")
            self.assertLess(legit_res.risk_score, 35)


if __name__ == "__main__":
    unittest.main()
