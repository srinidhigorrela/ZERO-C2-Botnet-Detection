
import pandas as pd

# Load SHAP and LIME results
shap_df = pd.read_csv("results/xgboost_shap_importance.csv")
lime_df = pd.read_csv("results/xgboost_lime_importance.csv")

# Get ranked feature names
shap_features = shap_df["Feature"].tolist()
lime_features = lime_df["Feature"].tolist()

print("\n===== XGBOOST SHAP vs LIME COMPARISON =====")

results = []

for k in [5, 10, 15, 20]:

    shap_top = set(shap_features[:k])
    lime_top = set(lime_features[:k])

    common = shap_top.intersection(lime_top)
    union = shap_top.union(lime_top)

    jaccard = len(common) / len(union) if union else 0

    results.append({
        "Top_K": k,
        "Common_Features": len(common),
        "Jaccard_Similarity": round(jaccard, 4),
        "Similarity_Percentage": round(jaccard * 100, 2),
        "Common_Feature_Names": ", ".join(sorted(common))
    })

    print(f"\nTop {k} Features")
    print("Common Features:", len(common))
    print("Jaccard Similarity:", f"{jaccard:.2%}")
    print("Shared Features:", ", ".join(sorted(common))
          if common else "None")

# Save comparison
comparison_df = pd.DataFrame(results)

comparison_df.to_csv(
    "results/xgboost_shap_lime_comparison.csv",
    index=False
)

print("\n===== FINAL SUMMARY =====")
print(comparison_df[
    ["Top_K", "Common_Features", "Similarity_Percentage"]
].to_string(index=False))

print("\nSaved: results/xgboost_shap_lime_comparison.csv")
