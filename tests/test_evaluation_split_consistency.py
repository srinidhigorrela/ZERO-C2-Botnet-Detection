import unittest
import pandas as pd
import joblib
import app

class TestEvaluationSplitConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load dataset and compute evaluations once
        cls.eval_data = app.compute_all_evaluations()
        # Load raw dataset for size reference
        cls.df = pd.read_csv('data/ctu13_scenario9_sample.csv')
        cls.X = cls.df.drop(columns=['Target'])
        cls.y = cls.df['Target'].astype(int)
        # Perform the common split (same as run_phase2_evaluation.py)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            cls.X, cls.y, test_size=0.20, random_state=42, stratify=cls.y
        )
        cls.X_test_ref = X_test
        cls.y_test_ref = y_test
        cls.test_size = len(y_test)

    def test_same_test_labels(self):
        # All three models should reference the SAME y_test Series object
        base = self.eval_data['baseline_lr']['y_test']
        opt = self.eval_data['optimized_lr']['y_test']
        xgb = self.eval_data['xgboost']['y_test']
        self.assertTrue(base.equals(opt))
        self.assertTrue(base.equals(xgb))
        # Verify size matches expected 9,587 rows
        self.assertEqual(len(base), self.test_size)

    def test_same_test_features(self):
        # X_test DataFrames should be identical across models and match reference split
        base_X = self.eval_data['baseline_lr']['X_test']
        opt_X = self.eval_data['optimized_lr']['X_test']
        xgb_X = self.eval_data['xgboost']['X_test']
        pd.testing.assert_frame_equal(base_X, opt_X)
        pd.testing.assert_frame_equal(base_X, xgb_X)
        pd.testing.assert_frame_equal(base_X, self.X_test_ref)

    def test_thresholds(self):
        # Ensure thresholds are as expected
        self.assertEqual(self.eval_data['baseline_lr']['threshold'], 0.50)
        self.assertEqual(self.eval_data['optimized_lr']['threshold'], 0.80)
        self.assertEqual(self.eval_data['xgboost']['threshold'], 0.50)

if __name__ == '__main__':
    unittest.main()
