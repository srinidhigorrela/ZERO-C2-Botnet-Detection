
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from itertools import combinations
from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

# 2. Recreate the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Load trained model
model = joblib.load(r"results\logistic_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# 4. Transform training and testing data
X_test_processed = preprocessor.transform(X_test)

# 5. Identify correctly predicted C&C test samples
predictions = classifier.predict(X_test_processed)

correct_cc_positions = np.where(
    (y_test.to_numpy() == 1) & (predictions == 1)
)[0]

print("Correctly predicted C&C test records:", len(correct_cc_positions))

GROUP_COUNT = 5
GROUP_SIZE = 30
TOP_K = 10

if len(correct_cc_positions) < GROUP_SIZE:
    raise ValueError("Not enough correctly predicted C&C records.")

# 6. Use separate training samples as SHAP background
background_df = X_train.sample(
    n=min(100, len(X_train)), random_state=42
)

background_processed = preprocessor.transform(background_df)

explainer = shap.LinearExplainer(
    classifier, background_processed
)

feature_names = preprocessor.get_feature_names_out()

# 7. Calculate SHAP importance for five C&C groups
all_importance = []
top_feature_sets = []
rng = np.random.default_rng(42)

for group_number in range(1, GROUP_COUNT + 1):

    positions = rng.choice(
        correct_cc_positions,
        size=GROUP_SIZE,
        replace=False
    )

    group_data = X_test_processed[positions]

    print(f"\nCalculating SHAP for Group {group_number}...")

    shap_values = explainer(group_data)
    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        values = values[:, :, 1]

    importance = np.abs(values).mean(axis=0)

    order = np.argsort(importance)[::-1]
    top_indices = order[:TOP_K]

    top_features = set(feature_names[top_indices])
    top_feature_sets.append(top_features)

    for rank, index in enumerate(order, start=1):
        all_importance.append({
            "Group": group_number,
            "Feature": feature_names[index],
            "Mean_Absolute_SHAP": importance[index],
            "Rank": rank
        })

    print("Top 10 features:")
    for index in top_indices:
        print(f"{feature_names[index]}: {importance[index]:.6f}")

# 8. Compare top-10 features using Jaccard similarity
pairwise_results = []

for (i, set_a), (j, set_b) in combinations(
    enumerate(top_feature_sets, start=1), 2
):
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))

    score = intersection / union if union else 0

    pairwise_results.append({
        "Group_1": i,
        "Group_2": j,
        "Common_Top_Features": intersection,
        "Jaccard_Similarity": score
    })

# 9. Save experiment results
importance_df = pd.DataFrame(all_importance)
similarity_df = pd.DataFrame(pairwise_results)

importance_df.to_csv(
    r"results\shap_consistency_group_importance.csv",
    index=False
)

similarity_df.to_csv(
    r"results\shap_consistency_jaccard.csv",
    index=False
)

mean_score = similarity_df["Jaccard_Similarity"].mean()

with open(r"results\shap_consistency_summary.txt", "w") as file:
    file.write("SHAP C&C Explanation Consistency Experiment\n")
    file.write(f"Correctly predicted C&C records: {len(correct_cc_positions)}\n")
    file.write(f"Number of groups: {GROUP_COUNT}\n")
    file.write(f"Samples per group: {GROUP_SIZE}\n")
    file.write(f"Top features compared: {TOP_K}\n")
    file.write(f"Mean pairwise Jaccard similarity: {mean_score:.4f}\n")

# 10. Plot similarity scores
plt.figure(figsize=(9, 5))
plt.bar(
    range(1, len(similarity_df) + 1),
    similarity_df["Jaccard_Similarity"]
)
plt.xlabel("Group Pair")
plt.ylabel("Jaccard Similarity")
plt.title("SHAP Top-10 Feature Consistency Across C&C Groups")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    r"results\shap_consistency_jaccard.png",
    dpi=300
)
plt.close()

print("\nExperiment completed successfully!")
print("\nPairwise Jaccard Similarity:")
print(similarity_df.to_string(index=False))
print(f"\nMean Jaccard Similarity: {mean_score:.4f}")

print("\nSaved results:")
print("- results\\shap_consistency_group_importance.csv")
print("- results\\shap_consistency_jaccard.csv")
print("- results\\shap_consistency_summary.txt")
print("- results\\shap_consistency_jaccard.png")
