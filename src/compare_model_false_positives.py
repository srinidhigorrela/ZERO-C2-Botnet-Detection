
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# 1. Load dataset
df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

numeric_features = [
    "Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

categorical_features = [
    "Proto", "Sport", "Dir", "Dport", "State"
]

X = df[numeric_features + categorical_features]
y = df["Target"]

# 2. Create the same final test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Load both models
old_model = joblib.load(r"results\logistic_model.joblib")

new_model = joblib.load(
    r"results\logistic_model_classweight_10.joblib"
)

# 4. Generate predictions
old_probabilities = old_model.predict_proba(X_test)[:, 1]
new_probabilities = new_model.predict_proba(X_test)[:, 1]

old_predictions = (old_probabilities >= 0.50).astype(int)
new_predictions = (new_probabilities >= 0.80).astype(int)

# 5. Create comparison dataframe
results = X_test.copy()

results["Actual"] = y_test
results["Old_Predicted"] = old_predictions
results["New_Predicted"] = new_predictions

results["Old_Probability"] = old_probabilities
results["New_Probability"] = new_probabilities

# 6. Overall false positive comparison
old_tn, old_fp, old_fn, old_tp = confusion_matrix(
    y_test, old_predictions, labels=[0, 1]
).ravel()

new_tn, new_fp, new_fn, new_tp = confusion_matrix(
    y_test, new_predictions, labels=[0, 1]
).ravel()

print("\nOVERALL MODEL COMPARISON")
print("--------------------------------")
print("Old Model FP:", old_fp)
print("New Model FP:", new_fp)
print("Old Model FN:", old_fn)
print("New Model FN:", new_fn)

# 7. Analyze specific traffic pattern
pattern = results[
    (results["Dport"].astype(str) == "80") &
    (results["Proto"].astype(str) == "tcp") &
    (results["State"].astype(str) == "FSPA_FSPA")
]

print("\nPORT 80 + TCP + FSPA_FSPA COMPARISON")
print("--------------------------------")

print("Total matching records:", len(pattern))
print("\nActual class distribution:")
print(pattern["Actual"].value_counts())

# 8. Old model confusion matrix for this pattern
old_pattern_matrix = confusion_matrix(
    pattern["Actual"],
    pattern["Old_Predicted"],
    labels=[0, 1]
)

print("\nOLD MODEL (threshold 0.50)")
print(old_pattern_matrix)

# 9. New model confusion matrix for this pattern
new_pattern_matrix = confusion_matrix(
    pattern["Actual"],
    pattern["New_Predicted"],
    labels=[0, 1]
)

print("\nNEW MODEL (threshold 0.80)")
print(new_pattern_matrix)

# 10. Analyze model performance by traffic categories

results["Actual_Normal"] = (results["Actual"] == 0).astype(int)
results["Actual_CC"] = (results["Actual"] == 1).astype(int)

results["Old_FP"] = (
    (results["Actual"] == 0) &
    (results["Old_Predicted"] == 1)
).astype(int)

results["New_FP"] = (
    (results["Actual"] == 0) &
    (results["New_Predicted"] == 1)
).astype(int)

results["Old_TP"] = (
    (results["Actual"] == 1) &
    (results["Old_Predicted"] == 1)
).astype(int)

results["New_TP"] = (
    (results["Actual"] == 1) &
    (results["New_Predicted"] == 1)
).astype(int)

results["Old_FN"] = (
    (results["Actual"] == 1) &
    (results["Old_Predicted"] == 0)
).astype(int)

results["New_FN"] = (
    (results["Actual"] == 1) &
    (results["New_Predicted"] == 0)
).astype(int)


def analyze_category(column):

    summary = results.groupby(column, dropna=False).agg(
        Records=("Actual", "size"),
        Actual_Normal=("Actual_Normal", "sum"),
        Actual_CC=("Actual_CC", "sum"),
        Old_FP=("Old_FP", "sum"),
        New_FP=("New_FP", "sum"),
        Old_TP=("Old_TP", "sum"),
        New_TP=("New_TP", "sum"),
        Old_FN=("Old_FN", "sum"),
        New_FN=("New_FN", "sum")
    )

    summary["New_CC_Recall"] = (
        summary["New_TP"] /
        summary["Actual_CC"].replace(0, float("nan"))
    )

    print(f"\n\nPERFORMANCE BY {column.upper()}")
    print("=" * 75)

    print(
        summary.sort_values(
            "New_FP", ascending=False
        ).head(10).round(3).to_string()
    )


analyze_category("Dport")
analyze_category("Proto")
analyze_category("State")

# 10. Save comparison results
output_path = r"results\model_fp_comparison.csv"
results.to_csv(output_path, index=False)

print("\nComparison saved to:", output_path)
print("Original models and project files were not modified.")
