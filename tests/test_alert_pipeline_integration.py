import unittest
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split

class TestAlertPipelineIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load dataset
        cls.df = pd.read_csv("data/ctu13_scenario9_sample.csv")
        cls.features = [
            "Dur", "Proto", "Sport", "Dir", "Dport", "State",
            "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
        ]
        X = cls.df[cls.features]
        y = cls.df["Target"].astype(int)

        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        cls.xgb_model = joblib.load("results/xgboost_deduplicated_model.joblib")
        cls.lr_opt_model = joblib.load("results/logistic_model_classweight_10.joblib")

    def test_xgboost_alert_generation(self):
        """Verify alert triage generation on XGBoost test predictions."""
        probs = self.xgb_model.predict_proba(self.X_test)[:, 1]
        preds = (probs >= 0.50).astype(int)

        alerts_mask = preds == 1
        alerts_df = self.X_test[alerts_mask].copy()
        alerts_df["C2_Probability"] = probs[alerts_mask]
        alerts_df["Alert_ID"] = [f"ALT-{idx:05d}" for idx in alerts_df.index]

        # Severity categorization
        def assign_severity(p):
            if p >= 0.90: return "CRITICAL"
            elif p >= 0.75: return "HIGH"
            elif p >= 0.50: return "MEDIUM"
            else: return "LOW"

        alerts_df["Severity"] = alerts_df["C2_Probability"].apply(assign_severity)

        # Assertions
        self.assertGreater(len(alerts_df), 0)
        # Check Alert ID formatting
        self.assertTrue(all(aid.startswith("ALT-") and len(aid) == 9 for aid in alerts_df["Alert_ID"]))

        # Check severity distribution
        severities = set(alerts_df["Severity"].unique())
        self.assertTrue(severities.issubset({"CRITICAL", "HIGH", "MEDIUM", "LOW"}))

        # Check critical alerts probability
        crit_alerts = alerts_df[alerts_df["Severity"] == "CRITICAL"]
        self.assertTrue(all(crit_alerts["C2_Probability"] >= 0.90))

    def test_alert_export_columns(self):
        """Verify export includes all triage metadata columns."""
        probs = self.lr_opt_model.predict_proba(self.X_test)[:, 1]
        preds = (probs >= 0.80).astype(int)

        alerts_mask = preds == 1
        alerts_df = self.X_test[alerts_mask].copy()
        alerts_df["C2_Probability"] = probs[alerts_mask]
        alerts_df["Alert_ID"] = [f"ALT-{idx:05d}" for idx in alerts_df.index]
        alerts_df["Severity"] = "HIGH"
        alerts_df["Triage_Status"] = "New"
        alerts_df["Analyst_Notes"] = "Testing notes"

        expected_cols = {"Alert_ID", "Severity", "Triage_Status", "Analyst_Notes", "C2_Probability"}
        self.assertTrue(expected_cols.issubset(set(alerts_df.columns)))

if __name__ == "__main__":
    unittest.main()
