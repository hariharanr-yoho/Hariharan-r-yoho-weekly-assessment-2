# TASK 3: DATASET PREPARATION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# Load dataset
file_path = r"C:\Users\HP\Desktop\weekly assessment 2\loan_approval_dataset.csv"

df = pd.read_csv(file_path)

# Clean column names
df.columns = df.columns.str.strip()

# Remove unnecessary ID
df = df.drop(columns=["loan_id"])

# Clean target
df["loan_status"] = df["loan_status"].astype(str).str.strip()

# Create features and target
X = df.drop(columns=["loan_status"])
y = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

# Check missing target
print("Missing target:", y.isna().sum())

# Remove missing target rows if any
valid = y.notna()
X = X.loc[valid].copy()
y = y.loc[valid].astype(int)

# Split data: 60% training, 20% validation, 20% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDATASET SPLIT")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTarget distribution:")
print(y.value_counts())

print(X_train.shape)
print(X_val.shape)
print(X_test.shape)

print(y_train.shape)
print(y_val.shape)
print(y_test.shape)

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

print("Numerical columns:")
print(X_train.select_dtypes(include=['number']).columns.tolist())

print("\nCategorical columns:")
print(X_train.select_dtypes(include=['object', 'category']).columns.tolist())

# Identify columns
numeric_features = X_train.select_dtypes(
    include=['number']
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# Identify columns
numeric_features = X_train.select_dtypes(
    include=['number']
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

# Numerical preprocessing
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

print("Preprocessing pipeline created successfully!")

lr_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

lr_pipeline.fit(X_train, y_train)

lr_pred = lr_pipeline.predict(X_val)

lr_accuracy = accuracy_score(y_val, lr_pred)

print("Logistic Regression Validation Accuracy:",
      lr_accuracy)

dt_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

dt_pipeline.fit(X_train, y_train)

dt_pred = dt_pipeline.predict(X_val)

dt_accuracy = accuracy_score(y_val, dt_pred)

print("Decision Tree Validation Accuracy:",
      dt_accuracy)

rf_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        oob_score=True,
        bootstrap=True,
        random_state=42,
        n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)

rf_pred = rf_pipeline.predict(X_val)

rf_model = rf_pipeline.named_steps['classifier']

rf_accuracy = accuracy_score(y_val, rf_pred)

print("Random Forest Validation Accuracy:",
      rf_accuracy)

print("Random Forest OOB Score:",
      rf_model.oob_score_)

# Fit preprocessing on training data only
X_train_xgb = preprocessor.fit_transform(X_train)
X_val_xgb = preprocessor.transform(X_val)

xgb_model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    eval_metric='logloss',
    early_stopping_rounds=20,
    random_state=42
)

xgb_model.fit(
    X_train_xgb,
    y_train,
    eval_set=[(X_val_xgb, y_val)],
    verbose=False
)

xgb_pred = xgb_model.predict(X_val_xgb)

xgb_accuracy = accuracy_score(y_val, xgb_pred)

print("XGBoost Validation Accuracy:",
      xgb_accuracy)

print("Best Iteration:",
      xgb_model.best_iteration)

probabilities = lr_pipeline.predict_proba(
    X_val.iloc[:5]
)

predictions = lr_pipeline.predict(
    X_val.iloc[:5]
)

probability_results = pd.DataFrame({
    'Actual': y_val.iloc[:5].values,
    'Predicted': predictions,
    'Probability_0': probabilities[:, 0],
    'Probability_1': probabilities[:, 1]
})

print(probability_results)

results = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'Decision Tree',
        'Random Forest',
        'XGBoost'
    ],
    'Validation Score': [
        lr_accuracy,
        dt_accuracy,
        rf_accuracy,
        xgb_accuracy
    ]
})

print("\nCLASSIFICATION RESULTS")
print(results.to_string(index=False))

# Random Forest feature importance
rf_features = rf_pipeline.named_steps['preprocessor'].get_feature_names_out()

rf_importance = pd.DataFrame({
    'Feature': rf_features,
    'Importance': rf_model.feature_importances_
})

print("\nTOP 5 RANDOM FOREST FEATURES")
print(
    rf_importance.sort_values(
        by='Importance',
        ascending=False
    ).head(5).to_string(index=False)
)


# XGBoost feature importance
xgb_features = preprocessor.get_feature_names_out()

xgb_importance = pd.DataFrame({
    'Feature': xgb_features,
    'Importance': xgb_model.feature_importances_
})

print("\nTOP 5 XGBOOST FEATURES")
print(
    xgb_importance.sort_values(
        by='Importance',
        ascending=False
    ).head(5).to_string(index=False)
)

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split

# Prepare regression dataset
reg_df = df.copy()

X_reg = reg_df.drop(
    columns=['loan_amount', 'loan_status'],
    errors='ignore'
)

y_reg = reg_df['loan_amount']

# Identify numerical and categorical columns
num_reg = X_reg.select_dtypes(
    include=['number']
).columns.tolist()

cat_reg = X_reg.select_dtypes(
    include=['object', 'str', 'category']
).columns.tolist()

# Regression preprocessing
reg_preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), num_reg),

    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), cat_reg)
])

# Split data
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

Xr_train = reg_preprocessor.fit_transform(Xr_train)
Xr_test = reg_preprocessor.transform(Xr_test)

# Train models
linear = LinearRegression()
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1, max_iter=10000)

linear.fit(Xr_train, yr_train)
ridge.fit(Xr_train, yr_train)
lasso.fit(Xr_train, yr_train)

print("Linear Regression R2:", linear.score(Xr_test, yr_test))
print("Ridge R2:", ridge.score(Xr_test, yr_test))
print("Lasso R2:", lasso.score(Xr_test, yr_test))

coefficients = pd.DataFrame({
    'Feature': reg_preprocessor.get_feature_names_out(),
    'Linear Regression': linear.coef_,
    'Ridge': ridge.coef_,
    'Lasso': lasso.coef_
})

print("\nREGRESSION COEFFICIENT COMPARISON")
print(coefficients.to_string(index=False))

# Count zero coefficients in Lasso
zero_count = np.sum(lasso.coef_ == 0)

print("\nLASSO ZERO COEFFICIENTS:", zero_count)

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Select clustering columns
cluster_data = df[
    ['income_annum', 'loan_amount', 'cibil_score']
].copy()

# Handle missing values
cluster_data = cluster_data.fillna(
    cluster_data.median()
)

# Scale features
cluster_scaler = StandardScaler()
X_cluster = cluster_scaler.fit_transform(cluster_data)

# Calculate inertia and silhouette scores
inertia = []
silhouette_scores = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_cluster)

    inertia.append(kmeans.inertia_)

    silhouette_scores.append(
        silhouette_score(X_cluster, labels)
    )

# Display results
cluster_results = pd.DataFrame({
    'K': range(2, 9),
    'Inertia': inertia,
    'Silhouette Score': silhouette_scores
})

print("\nK-MEANS RESULTS")
print(cluster_results.to_string(index=False))

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 9),
    inertia,
    marker='o',
    color='blue'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')

plt.grid(True)
plt.savefig('elbow_curve.png', dpi=300)
plt.show()

plt.figure(figsize=(8, 5))

plt.plot(
    range(2, 9),
    silhouette_scores,
    marker='o',
    color='green'
)

plt.xlabel('Number of Clusters (K)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score Analysis')

plt.grid(True)
plt.savefig('silhouette_scores.png', dpi=300)
plt.show()

best_k = list(range(2, 9))[
    np.argmax(silhouette_scores)
]

print("Best K:", best_k)

final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df['Cluster'] = final_kmeans.fit_predict(X_cluster)

print("\nCLUSTER SEGMENT ANALYSIS")

print(
    df.groupby('Cluster')[
        ['income_annum', 'loan_amount', 'cibil_score']
    ].mean().round(2)
)