
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from scipy import sparse

# Load dataset
df = pd.read_csv("data/ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

# Same deduplication used during validation
df = df.drop_duplicates(subset=features + ["Target"])

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Load trained XGBoost pipeline
model = joblib.load(
    "results/xgboost_deduplicated_model.joblib"
)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

print("Preparing test data...")

# Transform test data
X_processed = preprocessor.transform(X_test)

if sparse.issparse(X_processed):
    X_processed = X_processed.toarray()

import re

feature_names = [
    re.sub(r"[\[\]<]", "_", str(name))
    for name in preprocessor.get_feature_names_out()
]

X_processed = pd.DataFrame(
    X_processed,
    columns=feature_names,
    index=X_test.index
)

# Explain correctly classified C&C records
predictions = model.predict(X_test)

selected_indices = X_test.index[
    (y_test == 1) & (predictions == 1)
]

X_explain = X_processed.loc[selected_indices]

print("Correctly classified C&C records:", len(X_explain))

# Sample for faster SHAP execution
X_sample = X_explain.sample(
    n=min(200, len(X_explain)),
    random_state=42
)

print("Generating SHAP explanations...")

explainer = shap.TreeExplainer(classifier)

shap_values = explainer.shap_values(X_sample)

if isinstance(shap_values, list):
    shap_values = shap_values[1]

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

# Global feature importance
importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    "results/xgboost_shap_importance.csv",
    index=False
)

print("\nTop 10 SHAP Features:")
print(importance_df.head(10).to_string(index=False))

# Save SHAP summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    show=False,
    max_display=15
)
plt.tight_layout()
plt.savefig(
    "results/xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSaved:")
print("results/xgboost_shap_importance.csv")
print("results/xgboost_shap_summary.png")
