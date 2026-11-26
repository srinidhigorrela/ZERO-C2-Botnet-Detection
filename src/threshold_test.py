import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load(r"results\logistic_model.joblib")
probabilities = model.predict_proba(X_test)[:, 1]

print("Threshold | Precision | Recall | F1-score")

for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
    predictions = (probabilities >= threshold).astype(int)
    p = precision_score(y_test, predictions, zero_division=0)
    r = recall_score(y_test, predictions, zero_division=0)
    f = f1_score(y_test, predictions, zero_division=0)
    print(f"{threshold:.1f}       | {p:.3f}     | {r:.3f}  | {f:.3f}")
