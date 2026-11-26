
import os
import numpy as np
import pandas as pd
import joblib
from itertools import combinations
from scipy import sparse
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

# Project paths
DATA_PATH = r"data\ctu13_scenario9_sample.csv"
MODEL_PATH = r"results\xgboost_deduplicated_model.joblib"
OUTPUT_DIR = "results"

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

SEEDS = [42, 10, 20, 30, 40]
N_RECORDS = 30
TOP_K = 10
N_LIME_SAMPLES = 500

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("1. Loading dataset...")
df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates(
    subset=features + ["Target"]
).reset_index(drop=True)

X = df[features]
y = df["Target"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("2. Loading XGBoost model...")
pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
classifier = pipeline.named_steps["classifier"]

X_train_t = preprocessor.transform(X_train)
X_test_t = preprocessor.transform(X_test)

# Convert sparse matrices to dense arrays for LIME
if sparse.issparse(X_train_t):
    X_train_t = X_train_t.toarray()

if sparse.issparse(X_test_t):
    X_test_t = X_test_t.toarray()

feature_names = [
    str(name) for name in preprocessor.get_feature_names_out()
]

print("3. Finding correctly classified C&C records...")

predictions = classifier.predict(X_test_t)

correct_positions = np.where(
    (y_test.to_numpy() == 1) & (predictions == 1)
)[0]

if len(correct_positions) < N_RECORDS:
    raise ValueError("Not enough correctly classified C&C records.")

rng = np.random.RandomState(42)

selected_positions = rng.choice(
    correct_positions,
    size=N_RECORDS,
    replace=False
)

selected_records = X_test_t[selected_positions]

print("Selected records:", N_RECORDS)
print("4. Starting individual LIME stability test...")

results = []

for record_no, record in enumerate(selected_records, start=1):

    feature_sets = {}

    for seed in SEEDS:

        explainer = LimeTabularExplainer(
            training_data=X_train_t,
            feature_names=feature_names,
            class_names=["Normal", "C&C"],
            mode="classification",
            discretize_continuous=False,
            random_state=seed
        )

        explanation = explainer.explain_instance(
            data_row=record,
            predict_fn=classifier.predict_proba,
            labels=(1,),
            num_features=TOP_K,
            num_samples=N_LIME_SAMPLES
        )

        feature_weights = explanation.as_map().get(1, [])

        ranked_features = sorted(
            feature_weights,
            key=lambda item: abs(item[1]),
            reverse=True
        )[:TOP_K]

        feature_sets[seed] = {
            feature_names[int(index)]
            for index, weight in ranked_features
        }

    for seed_a, seed_b in combinations(SEEDS, 2):

        set_a = feature_sets[seed_a]
        set_b = feature_sets[seed_b]

        common = set_a.intersection(set_b)
        union = set_a.union(set_b)

        jaccard = len(common) / len(union) if union else 1.0

        results.append({
            "Record": record_no,
            "Seed_A": seed_a,
            "Seed_B": seed_b,
            "Common_Features": len(common),
            "Jaccard": jaccard
        })

    print(f"Completed {record_no}/{N_RECORDS}")

# Save detailed results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "xgboost_lime_individual_stability.csv"
    ),
    index=False
)

# Per-record average stability
record_summary = (
    results_df.groupby("Record")["Jaccard"]
    .mean()
    .reset_index(name="Mean_Jaccard")
)

record_summary.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "xgboost_lime_individual_stability_by_record.csv"
    ),
    index=False
)

# Overall summary
mean_jaccard = results_df["Jaccard"].mean()
std_jaccard = results_df["Jaccard"].std()

with open(
    os.path.join(
        OUTPUT_DIR,
        "xgboost_lime_individual_stability_summary.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write("XGBOOST INDIVIDUAL LIME STABILITY\n")
    file.write(f"Records: {N_RECORDS}\n")
    file.write(f"Seeds: {SEEDS}\n")
    file.write(f"Top K: {TOP_K}\n")
    file.write(f"LIME samples: {N_LIME_SAMPLES}\n")
    file.write(f"Comparisons: {len(results_df)}\n")
    file.write(
        f"Mean Jaccard: {mean_jaccard:.4f} "
        f"({mean_jaccard * 100:.2f}%)\n"
    )
    file.write(
        f"Standard Deviation: {std_jaccard:.4f}\n"
    )

print("\n===== FINAL RESULTS =====")
print("Records:", N_RECORDS)
print("Comparisons:", len(results_df))
print(f"Mean Jaccard: {mean_jaccard * 100:.2f}%")
print(f"Standard Deviation: {std_jaccard * 100:.2f}%")

print("\nAll output files saved in results folder.")
