import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)
from xgboost import XGBClassifier

def build_group_pipeline(num_cols, cat_cols, scale_weight, random_state=42):
    """
    Builds an isolated preprocessing and XGBoost pipeline for a specific subset of features.
    Guarantees no data leakage by fitting preprocessing only on training data.
    """
    transformers = []

    if num_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20))
        ])
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist"
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

def main():
    print("=" * 80)
    print("ZERO C2 — PHASE 2D: FEATURE GROUP ABLATION STUDY")
    print("=" * 80)

    data_path = "data/ctu13_scenario9_sample.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {data_path} (Shape: {df.shape})")

    all_features = [
        "Dur", "Proto", "Sport", "Dir", "Dport", "State",
        "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
    ]

    X = df[all_features]
    y = df["Target"].astype(int)

    # 80:20 stratified split strictly with seed 42 to prevent leakage and ensure parity
    RANDOM_SEED = 42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    print(f"Data Split: Train = {len(X_train):,}, Test = {len(X_test):,}")
    print(f"Test Class Balance: Normal = {(y_test == 0).sum():,}, C2 = {(y_test == 1).sum():,} ({y_test.mean()*100:.2f}%)")

    scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"Class imbalance ratio (scale_pos_weight): {scale_weight:.4f}\n")

    # Define 5 Feature Groups
    feature_groups = [
        {
            "name": "1. Port Features",
            "description": "Sport, Dport (Categorical port identifiers)",
            "num_cols": [],
            "cat_cols": ["Sport", "Dport"]
        },
        {
            "name": "2. Protocol & State",
            "description": "Proto, Dir, State (Transport protocol & connection flags)",
            "num_cols": [],
            "cat_cols": ["Proto", "Dir", "State"]
        },
        {
            "name": "3. Flow Statistics",
            "description": "Dur, TotPkts, TotBytes, SrcBytes (Volumetric & timing metrics)",
            "num_cols": ["Dur", "TotPkts", "TotBytes", "SrcBytes"],
            "cat_cols": []
        },
        {
            "name": "4. TOS Features",
            "description": "sTos, dTos (Type of Service flags)",
            "num_cols": ["sTos", "dTos"],
            "cat_cols": []
        },
        {
            "name": "5. Full Feature Set",
            "description": "All 11 features combined (Ports, Protocol, State, Stats, TOS)",
            "num_cols": ["Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"],
            "cat_cols": ["Proto", "Sport", "Dir", "Dport", "State"]
        }
    ]

    results = []

    for grp in feature_groups:
        grp_name = grp["name"]
        grp_cols = grp["num_cols"] + grp["cat_cols"]
        print(f"Training XGBoost on {grp_name} ({', '.join(grp_cols)})...")

        # Fit only on training partition
        model = build_group_pipeline(
            num_cols=grp["num_cols"],
            cat_cols=grp["cat_cols"],
            scale_weight=scale_weight,
            random_state=RANDOM_SEED
        )

        X_tr = X_train[grp_cols]
        X_te = X_test[grp_cols]

        model.fit(X_tr, y_train)

        # Predict on isolated test partition
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)

        results.append({
            "Feature Group": grp_name,
            "Features": ", ".join(grp_cols),
            "Feature Count": len(grp_cols),
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc,
            "PR-AUC": pr_auc,
            "True Positives": int(tp),
            "True Negatives": int(tn),
            "False Positives": int(fp),
            "False Negatives": int(fn)
        })

        print(f"  -> Acc: {acc*100:.2f}%, Prec: {prec*100:.2f}%, Rec: {rec*100:.2f}%, F1: {f1*100:.2f}%, ROC-AUC: {roc:.4f}, FP: {fp}, FN: {fn}")

    # Save to CSV
    os.makedirs("results/phase2d_ablation", exist_ok=True)
    out_csv = "results/phase2d_ablation/ablation_results.csv"
    res_df = pd.DataFrame(results)
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved ablation results to {out_csv}")

    # Print formatted markdown table
    print("\n" + "=" * 80)
    print("PHASE 2D ABLATION RESULTS TABLE (MEASURED)")
    print("=" * 80)

    display_df = res_df.copy()
    display_df["Accuracy"] = display_df["Accuracy"].apply(lambda v: f"{v*100:.2f}%")
    display_df["Precision"] = display_df["Precision"].apply(lambda v: f"{v*100:.2f}%")
    display_df["Recall"] = display_df["Recall"].apply(lambda v: f"{v*100:.2f}%")
    display_df["F1-Score"] = display_df["F1-Score"].apply(lambda v: f"{v*100:.2f}%")
    display_df["ROC-AUC"] = display_df["ROC-AUC"].apply(lambda v: f"{v:.4f}")
    display_df["PR-AUC"] = display_df["PR-AUC"].apply(lambda v: f"{v:.4f}")

    print(display_df[["Feature Group", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "False Positives", "False Negatives"]].to_string(index=False))

if __name__ == "__main__":
    main()
