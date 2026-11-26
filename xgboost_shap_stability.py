
import joblib
import pandas as pd
import numpy as np
import shap

from sklearn.model_selection import train_test_split
from scipy import sparse

df = pd.read_csv("data/ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

df = df.drop_duplicates(subset=features + ["Target"])

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load("results/xgboost_deduplicated_model.joblib")
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_processed = preprocessor.transform(X_test)

if sparse.issparse(X_processed):
    X_processed = X_processed.toarray()

predictions = model.predict(X_test)

correct_indices = np.where(
    (y_test.to_numpy() == 1) & (predictions == 1)
)[0]

X_explain = X_processed[correct_indices]

feature_names = [
    str(name).replace("[", "_").replace("]", "_").replace("<", "_")
    for name in preprocessor.get_feature_names_out()
]

explainer = shap.TreeExplainer(classifier)

rankings = []

for seed in [42, 10, 20, 30, 40]:

    rng = np.random.RandomState(seed)

    selected = rng.choice(
        len(X_explain), size=30, replace=False
    )

    values = explainer.shap_values(X_explain[selected])

    if isinstance(values, list):
        values = values[1]

    if values.ndim == 3:
        values = values[:, :, 1]

    importance = np.abs(values).mean(axis=0)
    top_indices = np.argsort(importance)[::-1][:10]

    top_features = set(feature_names[i] for i in top_indices)
    rankings.append(top_features)

    print(f"Seed {seed}: Top-10 calculated")

# Pairwise Jaccard similarity
scores = []

for i in range(len(rankings)):
    for j in range(i + 1, len(rankings)):
        common = rankings[i] & rankings[j]
        union = rankings[i] | rankings[j]
        scores.append(len(common) / len(union))

mean_score = np.mean(scores)

print("\n===== XGBOOST SHAP STABILITY =====")
print("Groups:", len(rankings))
print("Comparisons:", len(scores))
print("Mean Jaccard:", round(mean_score * 100, 2), "%")

pd.DataFrame({
    "Comparison": range(1, len(scores) + 1),
    "Jaccard": scores
}).to_csv("results/xgboost_shap_stability.csv", index=False)

print("Saved: results/xgboost_shap_stability.csv")
