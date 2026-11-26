
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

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

# 2. Create training and validation datasets
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

# 3. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=20
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 4. Train the selected model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="liblinear",
        random_state=42
    ))
])

print("Training model on training data...")
model.fit(X_train, y_train)

# 5. Predict validation data
threshold = 0.80

probabilities = model.predict_proba(X_val)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# 6. Identify false positives
results = X_val.copy()

results["Actual"] = y_val
results["Predicted"] = predictions
results["C&C Probability"] = probabilities

false_positives = results[
    (results["Actual"] == 0) &
    (results["Predicted"] == 1)
].copy()

print("\nFALSE POSITIVE ANALYSIS")
print("Total validation records:", len(results))
print("False Positives:", len(false_positives))

# 7. Analyse destination ports
print("\nTop 10 Destination Ports in False Positives:")
print(false_positives["Dport"].value_counts().head(10))

# 8. Analyse protocols
print("\nProtocols in False Positives:")
print(false_positives["Proto"].value_counts())

# 9. Analyse traffic states
print("\nTop 10 Traffic States in False Positives:")
print(false_positives["State"].value_counts().head(10))

# 10. Analyse prediction probabilities
print("\nFalse Positive Probability Summary:")
print(false_positives["C&C Probability"].describe())
# 11. Investigate common false-positive pattern

pattern = results[
    (results["Dport"].astype(str) == "80") &
    (results["Proto"].astype(str) == "tcp") &
    (results["State"].astype(str) == "FSPA_FSPA")
]

print("\nPORT 80 + TCP + FSPA_FSPA ANALYSIS")
print("Total matching records:", len(pattern))

print("\nActual class distribution:")
print(pattern["Actual"].value_counts())

print("\nPrediction distribution:")
print(pattern["Predicted"].value_counts())

print("\nActual vs Predicted:")
print(pd.crosstab(
    pattern["Actual"],
    pattern["Predicted"],
    rownames=["Actual"],
    colnames=["Predicted"]
 ))
# 11. Save separate analysis output
false_positives.to_csv(
    r"results\validation_false_positives.csv",
    index=False
)

print("\nAnalysis saved to:")
print("results\\validation_false_positives.csv")

print("\nExisting project files and models were not modified.")

