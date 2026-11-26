import pandas as pd
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

features = [
    "Dur", "Proto", "Sport", "Dir", "Dport", "State",
    "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

X = df[features]
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = joblib.load(r"results\logistic_model.joblib")

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

explainer = LimeTabularExplainer(
    training_data=X_train_processed.toarray(),
    feature_names=list(feature_names),
    class_names=["Normal", "C&C"],
    mode="classification",
    discretize_continuous=False
)

predictions = classifier.predict(X_test_processed)

# Find a correctly predicted C&C record
correct_indices = [
    i for i in range(len(y_test))
    if y_test.iloc[i] == 1 and predictions[i] == 1
]

if not correct_indices:
    print("No correctly predicted C&C record found.")
else:
    sample_index = correct_indices[0]
    sample = X_test_processed[sample_index].toarray()[0]

    explanation = explainer.explain_instance(
        data_row=sample,
        predict_fn=classifier.predict_proba,
        num_features=10
    )

    print("Actual class: C&C")
    print("Predicted class: C&C")
    print("\nLIME explanation:")
    print(explanation.as_list())

    fig = explanation.as_pyplot_figure()
    plt.tight_layout()
    plt.savefig(r"results\lime_c2_explanation.png")
    plt.close()

    print("\nC&C LIME explanation saved successfully!")