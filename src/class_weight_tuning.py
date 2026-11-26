
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

numeric_features = [
    "Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

categorical_features = [
    "Proto", "Sport", "Dir", "Dport", "State"
]

X = df[numeric_features + categorical_features]
y = df["Target"]

# Training, validation and untouched test split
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

class_weights = [
    "balanced",
    {0: 1, 1: 5},
    {0: 1, 1: 8},
    {0: 1, 1: 10}
]

thresholds = [0.5, 0.6, 0.7, 0.8]

print("CLASS WEIGHT TUNING RESULTS")
print("Weight | Threshold | Precision | Recall | F1 | FP | FN")

for weight in class_weights:

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight=weight,
            solver="liblinear",
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        print(
            f"{str(weight):10} | {threshold:.2f} | "
            f"{precision:.3f} | {recall:.3f} | "
            f"{f1:.3f} | {fp} | {fn}"
        )

print("\nClass weight tuning completed.")
print("Final test dataset was not used.")

