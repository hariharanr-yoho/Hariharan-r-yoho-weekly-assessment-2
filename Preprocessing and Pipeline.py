import pandas as pd
import numpy as np

# Load dataset
file_path = r"C:\Users\HP\Desktop\weekly assessment 2\loan_approval_dataset.csv"

df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Clean text values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

print("DATASET INFORMATION")
print(df.head())

print("\nDataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nEducation categories:")
print(df["education"].unique())

print("\nSelf employed categories:")
print(df["self_employed"].unique())


# STEP 2: SIMPLE IMPUTER AND KNN IMPUTER

from sklearn.impute import SimpleImputer, KNNImputer

# Select numerical columns
numeric_cols = df.select_dtypes(include="number").columns.tolist()

# Select categorical columns
categorical_cols = df.select_dtypes(
    include=["str", "object"]
).columns.tolist()

# Remove ID and target from preprocessing features
numeric_cols = [
    col for col in numeric_cols
    if col not in ["loan_id"]
]

categorical_cols = [
    col for col in categorical_cols
    if col != "loan_status"
]

# SimpleImputer for numerical columns
median_imputer = SimpleImputer(strategy="median")

numeric_simple = median_imputer.fit_transform(
    df[numeric_cols]
)

# SimpleImputer for categorical columns
mode_imputer = SimpleImputer(strategy="most_frequent")

categorical_simple = mode_imputer.fit_transform(
    df[categorical_cols]
)

print("\nSIMPLE IMPUTER COMPLETED")

# KNN Imputer for numerical columns
knn_imputer = KNNImputer(n_neighbors=5)

numeric_knn = knn_imputer.fit_transform(
    df[numeric_cols]
)

print("KNN IMPUTER COMPLETED")

print("Numeric columns:", numeric_cols)
print("Categorical columns:", categorical_cols)

# STEP 3: ENCODING CATEGORICAL DATA

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

# OneHotEncoder

onehot_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

onehot_result = onehot_encoder.fit_transform(
    df[["self_employed"]]
)

print("\nONE HOT ENCODING")

print("Encoded values:")
print(onehot_result[:5])

print("Encoded columns:")
print(onehot_encoder.get_feature_names_out())


# OrdinalEncoder

ordinal_encoder = OrdinalEncoder(
    categories=[["Not Graduate", "Graduate"]]
)

ordinal_result = ordinal_encoder.fit_transform(
    df[["education"]]
)

print("\nORDINAL ENCODING")

print("Encoded values:")
print(ordinal_result[:5])

# STEP 4: FEATURE ENGINEERING

# Feature 1: Income to loan ratio
df["income_loan_ratio"] = (
    df["income_annum"] / (df["loan_amount"] + 1)
)

# Feature 2: Total assets
df["total_assets"] = (
    df["residential_assets_value"]
    + df["commercial_assets_value"]
    + df["luxury_assets_value"]
    + df["bank_asset_value"]
)

# Feature 3: Log transformation
df["log_loan_amount"] = np.log1p(
    df["loan_amount"]
)

print("\nFEATURE ENGINEERING COMPLETED")

print(df[[
    "income_loan_ratio",
    "total_assets",
    "log_loan_amount"
]].head())

# STEP 5: COLUMN TRANSFORMER AND PIPELINE

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score

# Separate features and target

X = df.drop(
    columns=["loan_status", "loan_id"]
)

y = df["loan_status"].astype(str).str.strip().map({
    "Approved": 1,
    "Rejected": 0
})

# Identify columns

numeric_features = X.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["str", "object"]
).columns.tolist()

# Numerical preprocessing

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Complete machine learning pipeline

model_pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Split data

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Five-fold cross validation

cv_scores = cross_val_score(
    model_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nPIPELINE CROSS VALIDATION")

print("Fold scores:", cv_scores)

print(
    "Pipeline CV accuracy:",
    round(cv_scores.mean(), 4)
)

# Train final pipeline on training data

model_pipeline.fit(X_train, y_train)

print("\nPIPELINE TRAINING COMPLETED")

# STEP 6: SAVE MODEL

import joblib

joblib.dump(
    model_pipeline,
    "loan_approval_pipeline.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")
# STEP 7: LOAD MODEL AND MAKE PREDICTIONS

# Load saved pipeline

loaded_model = joblib.load(
    "loan_approval_pipeline.pkl"
)

# Create 3 demonstration raw applicant rows
# These use original dataset records as examples.
# Replace them with genuinely new applicant details when available.

new_applicants = df.drop(
    columns=["loan_status", "loan_id"]
).iloc[:3].copy()

# Make predictions

predictions = loaded_model.predict(new_applicants)

print("\nPREDICTIONS FOR 3 APPLICANTS")

print("Predictions:", predictions)

for i, prediction in enumerate(predictions, start=1):

    status = "Approved" if prediction == 1 else "Rejected"

    print(f"Applicant {i}: {status}")

print("\nTASK 2 PIPELINE COMPLETED")