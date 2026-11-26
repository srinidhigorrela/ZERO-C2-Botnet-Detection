
import joblib
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from lime.lime_tabular import LimeTabularExplainer
from scipy import sparse

# Load dataset
df = pd.read_csv("data/ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

df = df.drop_duplicates(subset=features + ["Target"])

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# Load deduplicated XGBoost model
model = joblib.load(
    "results/xgboost_deduplicated_model.joblib"
)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

print("Preparing data...")

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

if sparse.issparse(X_train_processed):
    X_train_processed = X_train_processed.toarray()

if sparse.issparse(X_test_processed):
    X_test_processed = X_test_processed.toarray()

feature_names = [
    re.sub(r"[\[\]<]", "_", str(name))
    for name in preprocessor.get_feature_names_out()
]

# Correctly classified C&C records
predictions = model.predict(X_test)

selected_indices = X_test.index[
    (y_test == 1) & (predictions == 1)
]

X_explain = X_test_processed[
    np.where(X_test.index.isin(selected_indices))[0]
]

print("Correctly classified C&C records:", len(X_explain))

# Sample 30 records for LIME
rng = np.random.RandomState(42)
sample_indices = rng.choice(
    len(X_explain),
    size=min(30, len(X_explain)),
    replace=False
)

X_sample = X_explain[sample_indices]

print("LIME sample size:", len(X_sample))
print("Generating LIME explanations...")

explainer = LimeTabularExplainer(
    training_data=X_train_processed,
    feature_names=feature_names,
    class_names=["Normal", "C&C"],
    mode="classification",
    discretize_continuous=False,
    random_state=42
)

all_weights = []

for i, row in enumerate(X_sample):

    explanation = explainer.explain_instance(
        row,
        classifier.predict_proba,
        num_features=len(feature_names),
        labels=(1,),
        num_samples=500
    )

    weights = dict(explanation.as_list(label=1))

    all_weights.append(weights)

    if (i + 1) % 10 == 0:
        print(f"Completed {i + 1}/ {len(X_sample)}")

# Aggregate absolute LIME importance
importance = {}

for weights in all_weights:
    for feature, weight in weights.items():
        importance.setdefault(feature, []).append(abs(weight))

importance_df = pd.DataFrame([
    {
        "Feature": feature,
        "Mean_Absolute_LIME": np.mean(values)
    }
    for feature, values in importance.items()
]).sort_values(
    "Mean_Absolute_LIME",
    ascending=False
)

importance_df.to_csv(
    "results/xgboost_lime_importance.csv",
    index=False
)

print("\nTop 10 LIME Features:")
print(importance_df.head(10).to_string(index=False))

print("\nSaved: results/xgboost_lime_importance.csv")
