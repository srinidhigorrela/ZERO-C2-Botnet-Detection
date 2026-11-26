
import os
import pandas as pd
import numpy as np
import joblib
import shap

from itertools import combinations
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
from scipy import sparse


# ================================================
# 1. CONFIGURATION
# ================================================

SEEDS = [42, 10, 20, 30, 40]
GROUP_COUNT = 5
GROUP_SIZE = 30
TOP_K = 10
LIME_NUM_SAMPLES = 500

os.makedirs("results", exist_ok=True)

print("MULTI-SEED EXPLANATION CONSISTENCY EXPERIMENT")


# ================================================
# 2. LOAD DATASET AND MODEL
# ================================================

df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = joblib.load(r"results\logistic_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

X_train_dense = (
    X_train_processed.toarray()
    if sparse.issparse(X_train_processed)
    else np.asarray(X_train_processed)
)

X_test_dense = (
    X_test_processed.toarray()
    if sparse.issparse(X_test_processed)
    else np.asarray(X_test_processed)
)

feature_names = preprocessor.get_feature_names_out()

predictions = classifier.predict(X_test_processed)

correct_cc_positions = np.where(
    (y_test.to_numpy() == 1) & (predictions == 1)
)[0]

print(
    "\nCorrectly predicted C&C records:",
    len(correct_cc_positions)
)

required_samples = GROUP_COUNT * GROUP_SIZE

if len(correct_cc_positions) < required_samples:
    raise ValueError("Not enough correctly predicted C&C records.")


# ================================================
# 3. INITIALIZE SHAP
# ================================================

print("\nInitializing SHAP...")

background_df = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

background_processed = preprocessor.transform(background_df)

shap_explainer = shap.LinearExplainer(
    classifier,
    background_processed
)

print("SHAP initialized successfully.")


# ================================================
# 4. RESULT COLLECTION
# ================================================

shap_importance_results = []
lime_importance_results = []

shap_pair_results = []
lime_pair_results = []

shap_seed_summary = []
lime_seed_summary = []


# ================================================
# 5. MULTI-SEED EXPERIMENT
# ================================================

for seed in SEEDS:

    print("\n" + "=" * 50)
    print("CURRENT RANDOM SEED:", seed)
    print("=" * 50)

    rng = np.random.default_rng(seed)

    # Select 150 unique samples for this seed.
    selected_positions = rng.choice(
        correct_cc_positions,
        size=required_samples,
        replace=False
    )

    # Five non-overlapping groups of 30 samples.
    groups = selected_positions.reshape(
        GROUP_COUNT,
        GROUP_SIZE
    )

    shap_top_sets = []
    lime_top_sets = []

    # --------------------------------------------
    # SHAP EXPLANATIONS
    # --------------------------------------------

    print("\nCalculating SHAP explanations...")

    for group_number, positions in enumerate(groups, start=1):

        group_data = X_test_processed[positions]

        shap_values = shap_explainer(group_data)

        values = np.asarray(shap_values.values)

        if values.ndim == 3:
            values = values[:, :, 1]

        importance = np.abs(values).mean(axis=0)

        order = np.argsort(importance)[::-1]
        top_indices = order[:TOP_K]

        top_features = set(feature_names[top_indices])
        shap_top_sets.append(top_features)

        for rank, index in enumerate(order, start=1):

            shap_importance_results.append({
                "Seed": seed,
                "Group": group_number,
                "Feature": feature_names[index],
                "Mean_Absolute_SHAP": importance[index],
                "Rank": rank
            })

    print("SHAP completed for seed", seed)

    # --------------------------------------------
    # LIME EXPLANATIONS
    # --------------------------------------------

    print("\nInitializing LIME for seed", seed)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_dense,
        feature_names=list(feature_names),
        class_names=["Normal", "C&C"],
        mode="classification",
        discretize_continuous=False,
        random_state=42
    )

    def predict_function(data):
        return classifier.predict_proba(data)

    for group_number, positions in enumerate(groups, start=1):

        group_importance = np.zeros(len(feature_names))

        print(
            f"\nLIME Seed {seed}, Group {group_number}"
        )

        for sample_number, position in enumerate(positions, start=1):

            sample = X_test_dense[position]

            explanation = lime_explainer.explain_instance(
                data_row=sample,
                predict_fn=predict_function,
                labels=(1,),
                num_features=len(feature_names),
                num_samples=LIME_NUM_SAMPLES
            )

            weights = dict(explanation.as_map()[1])

            for feature_index, weight in weights.items():
                group_importance[feature_index] += abs(weight)

            if sample_number % 10 == 0:
                print(
                    f"Processed {sample_number}/{GROUP_SIZE} samples"
                )

        group_importance /= GROUP_SIZE

        order = np.argsort(group_importance)[::-1]
        top_indices = order[:TOP_K]

        top_features = set(feature_names[top_indices])
        lime_top_sets.append(top_features)

        for rank, index in enumerate(order, start=1):

            lime_importance_results.append({
                "Seed": seed,
                "Group": group_number,
                "Feature": feature_names[index],
                "Mean_Absolute_LIME": group_importance[index],
                "Rank": rank
            })

    print("LIME completed for seed", seed)

    # --------------------------------------------
    # JACCARD SIMILARITY
    # --------------------------------------------

    shap_scores = []
    lime_scores = []

    for (i, set_a), (j, set_b) in combinations(
        enumerate(shap_top_sets, start=1), 2
    ):

        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))

        score = intersection / union if union else 0

        shap_scores.append(score)

        shap_pair_results.append({
            "Seed": seed,
            "Group_1": i,
            "Group_2": j,
            "Common_Top_Features": intersection,
            "Jaccard_Similarity": score
        })

    for (i, set_a), (j, set_b) in combinations(
        enumerate(lime_top_sets, start=1), 2
    ):

        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))

        score = intersection / union if union else 0

        lime_scores.append(score)

        lime_pair_results.append({
            "Seed": seed,
            "Group_1": i,
            "Group_2": j,
            "Common_Top_Features": intersection,
            "Jaccard_Similarity": score
        })

    shap_mean = float(np.mean(shap_scores))
    lime_mean = float(np.mean(lime_scores))

    shap_seed_summary.append({
        "Seed": seed,
        "Mean_Jaccard_Similarity": shap_mean
    })

    lime_seed_summary.append({
        "Seed": seed,
        "Mean_Jaccard_Similarity": lime_mean
    })

    print(f"\nSHAP mean Jaccard: {shap_mean:.4f}")
    print(f"LIME mean Jaccard: {lime_mean:.4f}")


# ================================================
# 6. SAVE ALL RESULTS
# ================================================

shap_importance_df = pd.DataFrame(shap_importance_results)
lime_importance_df = pd.DataFrame(lime_importance_results)

shap_pairs_df = pd.DataFrame(shap_pair_results)
lime_pairs_df = pd.DataFrame(lime_pair_results)

shap_summary_df = pd.DataFrame(shap_seed_summary)
lime_summary_df = pd.DataFrame(lime_seed_summary)

shap_importance_df.to_csv(
    r"results\multiseed_shap_group_importance.csv",
    index=False
)

lime_importance_df.to_csv(
    r"results\multiseed_lime_group_importance.csv",
    index=False
)

shap_pairs_df.to_csv(
    r"results\multiseed_shap_jaccard.csv",
    index=False
)

lime_pairs_df.to_csv(
    r"results\multiseed_lime_jaccard.csv",
    index=False
)

shap_summary_df.to_csv(
    r"results\multiseed_shap_summary.csv",
    index=False
)

lime_summary_df.to_csv(
    r"results\multiseed_lime_summary.csv",
    index=False
)


# ================================================
# 7. FINAL SUMMARY
# ================================================

overall_shap = shap_pairs_df[
    "Jaccard_Similarity"
].mean()

overall_lime = lime_pairs_df[
    "Jaccard_Similarity"
].mean()

with open(
    r"results\multiseed_experiment_summary.txt",
    "w"
) as file:

    file.write("MULTI-SEED EXPLANATION CONSISTENCY EXPERIMENT\n")
    file.write(f"Random seeds: {SEEDS}\n")
    file.write(f"Groups per seed: {GROUP_COUNT}\n")
    file.write(f"Samples per group: {GROUP_SIZE}\n")
    file.write(f"Top features compared: {TOP_K}\n")
    file.write(f"Correctly predicted C&C records: {len(correct_cc_positions)}\n")
    file.write(f"Overall SHAP mean Jaccard: {overall_shap:.4f}\n")
    file.write(f"Overall LIME mean Jaccard: {overall_lime:.4f}\n")

print("\n" + "=" * 50)
print("MULTI-SEED EXPERIMENT COMPLETED")
print("=" * 50)

print("\nSHAP Results:")
print(shap_summary_df.to_string(index=False))

print("\nLIME Results:")
print(lime_summary_df.to_string(index=False))

print("\nOverall SHAP Jaccard:", round(overall_shap, 4))
print("Overall LIME Jaccard:", round(overall_lime, 4))

print("\nNew files saved in results folder.")
