
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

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

# 3. Load model
model = joblib.load(r"results\logistic_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

# 4. Transform data
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# 5. Identify all C&C test records
predictions = classifier.predict(X_test_processed)

cc_mask = (
    (y_test.to_numpy() == 1) &
    (predictions == 1)
)

cc_positions = np.where(cc_mask)[0]
cc_ports = X_test["Dport"].astype(str).to_numpy()[cc_positions]

port80_positions = cc_positions[cc_ports == "80"]
other_positions = cc_positions[cc_ports != "80"]

print("Port 80 C&C records:", len(port80_positions))
print("Non-Port-80 C&C records:", len(other_positions))

print("\nPrediction counts:")
for name, positions in [
    ("Port 80", port80_positions),
    ("Non-Port-80", other_positions)
]:
    correct = np.sum(predictions[positions] == 1)
    print(
        f"{name}: {correct}/{len(positions)} correctly predicted"
    )

# 6. Use separate training background
background_df = X_train.sample(
    n=min(100, len(X_train)), random_state=42
)

background_processed = preprocessor.transform(background_df)

explainer = shap.LinearExplainer(
    classifier, background_processed
)

# 7. Calculate SHAP for each traffic condition
conditions = {
    "Port_80": port80_positions,
    "Non_Port_80": other_positions
}

results = []

for condition, positions in conditions.items():

    if len(positions) == 0:
        print(f"No records available for {condition}")
        continue

    print(f"\nCalculating SHAP for {condition}...")

    group_data = X_test_processed[positions]
    shap_values = explainer(group_data)

    values = np.asarray(shap_values.values)

    if values.ndim == 3:
        values = values[:, :, 1]

    importance = np.abs(values).mean(axis=0)

    order = np.argsort(importance)[::-1]

    for rank, index in enumerate(order, start=1):
        results.append({
            "Condition": condition,
            "Feature": feature_names[index],
            "Mean_Absolute_SHAP": importance[index],
            "Rank": rank
        })

    print("Top 10 features:")
    for index in order[:10]:
        print(
            f"{feature_names[index]}: "
            f"{importance[index]:.6f}"
        )

# 8. Save feature importance
results_df = pd.DataFrame(results)

results_df.to_csv(
    r"results\shap_port_conditions.csv",
    index=False
)

# 9. Compare top 10 features
top_sets = {}

for condition in conditions:
    subset = results_df[
        results_df["Condition"] == condition
    ].sort_values("Rank")

    top_sets[condition] = set(
        subset.head(10)["Feature"]
    )

if len(top_sets) == 2:
    a = top_sets["Port_80"]
    b = top_sets["Non_Port_80"]

    intersection = len(a.intersection(b))
    union = len(a.union(b))

    jaccard = intersection / union if union else 0

    print("\nTop-10 Feature Comparison")
    print("Common features:", intersection)
    print("Jaccard similarity:", round(jaccard, 4))

    with open(
        r"results\shap_port_conditions_summary.txt", "w"
    ) as file:
        file.write("SHAP Traffic Condition Comparison\n")
        file.write(f"Port 80 records: {len(port80_positions)}\n")
        file.write(f"Non-Port-80 records: {len(other_positions)}\n")
        file.write(f"Common top-10 features: {intersection}\n")
        file.write(f"Jaccard similarity: {jaccard:.4f}\n")

# 10. Plot top 10 features for both conditions
if not results_df.empty:

    top_df = results_df[results_df["Rank"] <= 10]

    pivot = top_df.pivot(
        index="Feature",
        columns="Condition",
        values="Mean_Absolute_SHAP"
    ).fillna(0)

    pivot.plot(
        kind="bar",
        figsize=(13, 6)
    )

    plt.ylabel("Mean Absolute SHAP Value")
    plt.title("SHAP Comparison: Port 80 vs Non-Port-80 C&C")
    plt.xticks(rotation=75, ha="right")
    plt.tight_layout()

    plt.savefig(
        r"results\shap_port_conditions.png",
        dpi=300
    )

    plt.close()

print("\nExperiment completed!")
print("Saved:")
print("- results\\shap_port_conditions.csv")
print("- results\\shap_port_conditions_summary.txt")
print("- results\\shap_port_conditions.png")
