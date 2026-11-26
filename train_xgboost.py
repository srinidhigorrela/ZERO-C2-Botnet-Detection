
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

# Same train-test split as Logistic Regression
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Reuse the existing Logistic Regression preprocessing
logistic_model = joblib.load("results/logistic_model.joblib")

preprocessor = clone(
    logistic_model.named_steps["preprocessor"]
)

# Calculate class imbalance ratio
negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_weight = negative_count / positive_count

# Create XGBoost pipeline
xgb_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    ))
])

# Train model
print("Training XGBoost model...")
xgb_model.fit(X_train, y_train)

# Predictions
predictions = xgb_model.predict(X_test)
probabilities = xgb_model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n========== XGBOOST RESULTS ==========")

print("Accuracy :", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, predictions, zero_division=0) * 100, 2), "%")
print("Recall   :", round(recall_score(y_test, predictions, zero_division=0) * 100, 2), "%")
print("F1 Score :", round(f1_score(y_test, predictions, zero_division=0) * 100, 2), "%")

print("ROC-AUC  :", round(roc_auc_score(y_test, probabilities), 4))
print("PR-AUC   :", round(average_precision_score(y_test, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save separately
joblib.dump(xgb_model, "results/xgboost_model.joblib")

print("\nModel saved: results/xgboost_model.joblib")
