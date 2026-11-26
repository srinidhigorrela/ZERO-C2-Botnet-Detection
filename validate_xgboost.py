
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
    average_precision_score
)
from xgboost import XGBClassifier

df = pd.read_csv("data/ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

# Remove exact duplicate feature + label rows
original_count = len(df)
df = df.drop_duplicates(subset=features + ["Target"]).copy()

print("Original rows:", original_count)
print("Rows after duplicate removal:", len(df))
print("Removed rows:", original_count - len(df))

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Reuse same preprocessing
old_model = joblib.load("results/logistic_model.joblib")
preprocessor = clone(old_model.named_steps["preprocessor"])

scale_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = Pipeline([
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

print("\nTraining deduplicated XGBoost...")
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print("\n===== DEDUPLICATED XGBOOST RESULTS =====")
print("Accuracy :", round(accuracy_score(y_test, pred) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, pred, zero_division=0) * 100, 2), "%")
print("Recall   :", round(recall_score(y_test, pred, zero_division=0) * 100, 2), "%")
print("F1 Score :", round(f1_score(y_test, pred, zero_division=0) * 100, 2), "%")
print("ROC-AUC  :", round(roc_auc_score(y_test, prob), 4))
print("PR-AUC   :", round(average_precision_score(y_test, prob), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, pred))

joblib.dump(model, "results/xgboost_deduplicated_model.joblib")
print("\nSaved: results/xgboost_deduplicated_model.joblib")

