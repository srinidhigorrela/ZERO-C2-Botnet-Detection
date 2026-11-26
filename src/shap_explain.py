
import pandas as pd
import joblib
import shap

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

# Use the same training split as our model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load trained model
model = joblib.load(r"results\logistic_model.joblib")

# Get the preprocessing and classifier separately
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# Transform a small sample of test data
X_sample = X_test.sample(n=100, random_state=42)
X_processed = preprocessor.transform(X_sample)

# Get feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# Calculate SHAP values
print("Calculating SHAP explanations...")

explainer = shap.LinearExplainer(
    classifier,
    X_processed
)

shap_values = explainer(X_processed)

print("SHAP explanation generated successfully!")
print("Processed sample shape:", X_processed.shape)
print("SHAP values shape:", shap_values.values.shape)

# Display global feature importance with actual feature names

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse

processed_data = (
    X_processed.toarray()
    if sparse.issparse(X_processed)
    else np.asarray(X_processed)
)

shap_explanation = shap.Explanation(
    values=shap_values.values,
    base_values=shap_values.base_values,
    data=processed_data,
    feature_names=feature_names
)

shap.plots.bar(
    shap_explanation,
    max_display=15,
    show=False
)

plt.tight_layout()
plt.savefig(
    r"results\shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("SHAP feature importance saved with actual feature names!")