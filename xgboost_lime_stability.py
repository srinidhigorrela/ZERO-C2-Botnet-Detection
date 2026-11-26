
import joblib
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from lime.lime_tabular import LimeTabularExplainer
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
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

model = joblib.load("results/xgboost_deduplicated_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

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

predictions = model.predict(X_test)

correct_indices = np.where(
    (y_test.to_numpy() == 1) & (predictions == 1)
)[0]

X_explain = X_test_processed[correct_indices]

explainer = LimeTabularExplainer(
    training_data=X_train_processed,
    feature_names=feature_names,
    class_names=["Normal", "C&C"],
    mode="classification",
    discretize_continuous=False
)

rankings = []


for seed in [42, 10, 20, 30, 40]:

    rng = np.random.RandomState(seed)

    selected = rng.choice(
        len(X_explain), size=30, replace=False
    )

    feature_scores = {}

    explainer = LimeTabularExplainer(
        training_data=X_train_processed,
        feature_names=feature_names,
        class_names=["Normal", "C&C"],
        mode="classification",
        discretize_continuous=False,
        random_state=seed
    )

    for idx in selected:

        explanation = explainer.explain_instance(
            X_explain[idx],
            classifier.predict_proba,
            num_features=len(feature_names),
            labels=(1,),
            num_samples=500
        )

    for feature_idx, weight in explanation.as_map()[1]:
        feature = feature_names[feature_idx]
        feature_scores.setdefault(feature, []).append(abs(weight))
    importance = {
        feature: np.mean(scores)
        for feature, scores in feature_scores.items()
    }

    top_features = sorted(
        importance,
        key=importance.get,
        reverse=True
    )[:10]

    rankings.append(set(top_features))

    print(f"Seed {seed}: Top-10 calculated")

scores = []

for i in range(len(rankings)):
    for j in range(i + 1, len(rankings)):
        common = rankings[i] & rankings[j]
        union = rankings[i] | rankings[j]
        scores.append(len(common) / len(union))

mean_score = np.mean(scores)

print("\n===== XGBOOST LIME STABILITY =====")
print("Groups:", len(rankings))
print("Comparisons:", len(scores))
print("Mean Jaccard:", round(mean_score * 100, 2), "%")

pd.DataFrame({
    "Comparison": range(1, len(scores) + 1),
    "Jaccard": scores
}).to_csv(
    "results/xgboost_lime_stability.csv",
    index=False
)

print("Saved: results/xgboost_lime_stability.csv")
