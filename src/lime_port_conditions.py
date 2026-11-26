
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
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

# 4. Transform data
X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

X_train_dense = X_train_processed.toarray()
X_test_dense = X_test_processed.toarray()

feature_names = preprocessor.get_feature_names_out()

# 5. Identify all C&C test records by destination port
predictions = classifier.predict(X_test_processed)

cc_mask = (
    (y_test.to_numpy() == 1) &
    (predictions == 1)
)

cc_positions = np.where(cc_mask)[0]

port_values = X_test["Dport"].astype(str).to_numpy()

port_80_positions = cc_positions[
    port_values[cc_positions] == "80"
]

non_port_80_positions = cc_positions[
    port_values[cc_positions] != "80"
]

print("Port 80 C&C records:", len(port_80_positions))
print("Non-Port-80 C&C records:", len(non_port_80_positions))

print("\nPrediction counts:")
print(
    "Port 80:",
    f"{np.sum(predictions[port_80_positions] == 1)}/"
    f"{len(port_80_positions)} correctly predicted"
)
print(
    "Non-Port-80:",
    f"{np.sum(predictions[non_port_80_positions] == 1)}/"
    f"{len(non_port_80_positions)} correctly predicted"
)

# 6. Initialize LIME
print("\nInitializing LIME explainer...")

explainer = LimeTabularExplainer(
    training_data=X_train_dense,
    feature_names=list(feature_names),
    class_names=["Normal", "C&C"],
    mode="classification",
    discretize_continuous=False,
    random_state=42
)

def predict_function(data):
    return classifier.predict_proba(data)

TOP_K = 10
SAMPLES_PER_GROUP = 30

rng = np.random.default_rng(42)

def calculate_lime_importance(positions, group_name):

    if len(positions) < SAMPLES_PER_GROUP:
        raise ValueError(
            f"Not enough records in {group_name} group."
        )

    selected_positions = rng.choice(
        positions,
        size=SAMPLES_PER_GROUP,
        replace=False
    )

    importance = np.zeros(len(feature_names))

    print(f"\nCalculating LIME for {group_name}...")

    for position in selected_positions:

        explanation = explainer.explain_instance(
            data_row=X_test_dense[position],
            predict_fn=predict_function,
            labels=(1,),
            num_features=len(feature_names),
            num_samples=500
        )

        weights = dict(explanation.as_map()[1])

        for feature_index, weight in weights.items():
            importance[feature_index] += abs(weight)

    importance /= SAMPLES_PER_GROUP

    order = np.argsort(importance)[::-1]

    print("Top 10 features:")

    for index in order[:TOP_K]:
        print(
            f"{feature_names[index]}: "
            f"{importance[index]:.6f}"
        )

    return importance, set(feature_names[order[:TOP_K]])

# 7. Calculate explanations
port80_importance, port80_top = calculate_lime_importance(
    port_80_positions, "Port_80"
)

non80_importance, non80_top = calculate_lime_importance(
    non_port_80_positions, "Non_Port_80"
)

# 8. Compare top-10 features
common_features = port80_top.intersection(non80_top)
union_features = port80_top.union(non80_top)

jaccard = (
    len(common_features) / len(union_features)
    if union_features else 0
)

print("\nTop-10 Feature Comparison")
print("Common features:", len(common_features))
print(f"Jaccard similarity: {jaccard:.4f}")

# 9. Save feature importance
results = []

for group_name, importance in [
    ("Port_80", port80_importance),
    ("Non_Port_80", non80_importance)
]:

    for index, value in enumerate(importance):
        results.append({
            "Traffic_Condition": group_name,
            "Feature": feature_names[index],
            "Mean_Absolute_LIME": value
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    r"results\lime_port_conditions.csv",
    index=False
)

# 10. Save summary
with open(
    r"results\lime_port_conditions_summary.txt", "w"
) as file:

    file.write("LIME Traffic Condition Comparison\n")
    file.write(f"Port 80 records: {len(port_80_positions)}\n")
    file.write(
        f"Non-Port-80 records: {len(non_port_80_positions)}\n"
    )
    file.write(f"Samples per group: {SAMPLES_PER_GROUP}\n")
    file.write(f"Common top-10 features: {len(common_features)}\n")
    file.write(f"Jaccard similarity: {jaccard:.4f}\n")

# 11. Plot comparison
top_features = list(
    port80_top.union(non80_top)
)

plot_df = results_df[
    results_df["Feature"].isin(top_features)
]

pivot_df = plot_df.pivot(
    index="Feature",
    columns="Traffic_Condition",
    values="Mean_Absolute_LIME"
).fillna(0)

pivot_df.plot(
    kind="bar",
    figsize=(13, 6)
)

plt.ylabel("Mean Absolute LIME Weight")
plt.title("LIME Feature Importance: Port 80 vs Non-Port-80 C&C")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()

plt.savefig(
    r"results\lime_port_conditions.png",
    dpi=300
)

plt.close()

print("\nExperiment completed!")
print("Saved:")
print("- results\\lime_port_conditions.csv")
print("- results\\lime_port_conditions_summary.txt")
print("- results\\lime_port_conditions.png")
