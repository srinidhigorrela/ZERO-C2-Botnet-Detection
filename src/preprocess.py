import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv(r"data\ctu13_scenario9_sample.csv")

numeric_features = [
    "Dur", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes"
]

categorical_features = [
    "Proto", "Sport", "Dir", "Dport", "State"
]

X = df[numeric_features + categorical_features]
y = df["Target"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)
print("Training C&C:", int(y_train.sum()))
print("Testing C&C:", int(y_test.sum()))
print("Missing values after preprocessing:", 
      pd.isna(X_train_processed.data if hasattr(X_train_processed, "data") else X_train_processed).sum())
