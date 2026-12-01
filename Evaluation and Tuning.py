
# ============================================================
# TASK 4: EVALUATION AND TUNING
# ============================================================

# 1. IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import randint, uniform

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.preprocessing import LabelEncoder

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier

from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 2. LOAD DATASET
# ============================================================

# CHANGE THIS TO YOUR DATASET FILE NAME

df = pd.read_csv("customer_data.csv")

print("\nDATASET INFORMATION")
print(df.head())
print(df.info())

print("\nDataset loaded successfully!")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())

# CHANGE target TO YOUR CLASSIFICATION TARGET COLUMN

target = "Purchased"

# Remove rows with missing classification target
df = df.dropna(subset=[target]).copy()

# Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Convert categorical features into numerical values
X = pd.get_dummies(X, drop_first=True)

# Encode target if it is categorical
if y.dtype == "object":
    encoder = LabelEncoder()
    y = pd.Series(
        encoder.fit_transform(y),
        index=y.index
    )

# This example supports binary classification
if y.nunique() != 2:
    raise ValueError(
        "This code requires a binary classification target."
    )

# ============================================================
# 3. SPLIT CLASSIFICATION DATA
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    stratify=None
)
# Split dataset while preserving class distribution

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    stratify=y
)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("Training class distribution:")
print(y_train.value_counts())

print("Testing class distribution:")
print(y_test.value_counts())
# ============================================================
# 4. CREATE AND TRAIN CLASSIFICATION MODELS
# ============================================================

lr_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ))
])

xgb_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    ))
])

print("\nTRAINING MODELS...")

lr_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

# ============================================================
# 5. CLASSIFICATION EVALUATION
# ============================================================

print("\nCLASSIFICATION MODEL EVALUATION")

results = {}

for name, model in models.items():

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": auc
    }

    print("\nMODEL:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# ============================================================
# 6. ROC CURVE COMPARISON
# ============================================================

plt.figure(figsize=(9, 6))

for name, model in models.items():

    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test, y_prob
    )

    auc = roc_auc_score(y_test, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="black"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# ============================================================
# 7. DECISION THRESHOLD: AT LEAST 75% RECALL
# ============================================================

print("\nTHRESHOLD SELECTION")

# Use XGBoost probabilities for threshold selection
y_prob = xgb_model.predict_proba(X_test)[:, 1]

selected_threshold = None
selected_precision = None
selected_recall = None

# Search all unique prediction scores and endpoints
candidate_thresholds = np.unique(
    np.concatenate(([0.0, 1.0], y_prob))
)

for threshold in candidate_thresholds:

    y_threshold_pred = (
        y_prob >= threshold
    ).astype(int)

    recall = recall_score(
        y_test,
        y_threshold_pred,
        zero_division=0
    )

    precision = precision_score(
        y_test,
        y_threshold_pred,
        zero_division=0
    )

    if recall >= 0.75:

        if (
            selected_threshold is None
            or precision > selected_precision
        ):
            selected_threshold = threshold
            selected_precision = precision
            selected_recall = recall

if selected_threshold is not None:

    print("Selected Threshold:",
          round(selected_threshold, 4))

    print("Recall:",
          round(selected_recall, 4))

    print("Precision:",
          round(selected_precision, 4))

else:
    print("No threshold achieved 75% recall.")

# ============================================================
# 8. RANDOM FOREST - GRID SEARCH CV
# ============================================================

print("\nRANDOM FOREST GRID SEARCH")

rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        class_weight="balanced",
        random_state=42
    ))
])

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

print("Best Random Forest Parameters:")
print(grid_search.best_params_)

print("Best Random Forest CV F1:")
print(round(grid_search.best_score_, 4))

# ============================================================
# 9. XGBOOST - RANDOMIZED SEARCH CV
# ============================================================

print("\nXGBOOST RANDOMIZED SEARCH")

xgb_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", XGBClassifier(
        eval_metric="logloss",
        random_state=42
    ))
])

param_dist = {
    "classifier__n_estimators": randint(100, 301),
    "classifier__max_depth": randint(3, 10),
    "classifier__learning_rate": uniform(0.01, 0.29)
}

random_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_dist,
    n_iter=15,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

best_xgb = random_search.best_estimator_

print("Best XGBoost Parameters:")
print(random_search.best_params_)

print("Best XGBoost CV F1:")
print(round(random_search.best_score_, 4))

# ============================================================
# 10. COMPARE TUNED MODELS USING CV SCORES
# ============================================================

print("\nTUNED MODEL COMPARISON")

tuned_models = {
    "Random Forest": best_rf,
    "XGBoost": best_xgb
}

cv_scores = {
    "Random Forest": grid_search.best_score_,
    "XGBoost": random_search.best_score_
}

for name, score in cv_scores.items():
    print(name, "CV F1:", round(score, 4))

best_name = max(cv_scores, key=cv_scores.get)

if best_name == "Random Forest":
    final_model = best_rf
else:
    final_model = best_xgb

print("\nBEST MODEL:", best_name)

# ============================================================
# 11. FINAL TEST EVALUATION
# ============================================================

print("\nFINAL TEST SET EVALUATION")

final_pred = final_model.predict(X_test)
final_prob = final_model.predict_proba(X_test)[:, 1]

print("Accuracy:",
      round(accuracy_score(y_test, final_pred), 4))

print("Precision:",
      round(precision_score(
          y_test, final_pred, zero_division=0
      ), 4))

print("Recall:",
      round(recall_score(
          y_test, final_pred, zero_division=0
      ), 4))

print("F1 Score:",
      round(f1_score(
          y_test, final_pred, zero_division=0
      ), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, final_prob), 4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, final_pred))

# ============================================================
# 12. REGRESSION EVALUATION AGAINST MEAN BASELINE
# ============================================================


# REGRESSION EVALUATION

print("\nREGRESSION EVALUATION")

regression_target = "Sales"

reg_df = df.dropna(subset=[regression_target]).copy()

X_reg = reg_df.drop(
    columns=["Purchased", "Sales"]
)

y_reg = reg_df["Sales"]

X_reg = pd.get_dummies(
    X_reg,
    drop_first=True
)

X_reg_train, X_reg_test, y_reg_train, y_reg_test = (
    train_test_split(
        X_reg,
        y_reg,
        test_size=0.25,
        random_state=42
    )
)

reg_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

reg_model.fit(X_reg_train, y_reg_train)

reg_pred = reg_model.predict(X_reg_test)

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_reg_train, y_reg_train)

baseline_pred = baseline.predict(X_reg_test)

print("\nREGRESSION MODEL")

print("MAE:",
      mean_absolute_error(y_reg_test, reg_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(y_reg_test, reg_pred)))

print("R2:",
      r2_score(y_reg_test, reg_pred))

print("\nMEAN BASELINE")

print("MAE:",
      mean_absolute_error(y_reg_test, baseline_pred))

print("RMSE:",
      np.sqrt(mean_squared_error(y_reg_test, baseline_pred)))

print("R2:",
      r2_score(y_reg_test, baseline_pred))


# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n================================")
print("TASK 4 COMPLETED")
print("================================")

print("Best Model:", best_name)

print(
    "Cross-validation F1:",
    round(cv_scores[best_name], 4)
)

print("ROC-AUC:",
      round(roc_auc_score(y_test, final_prob), 4))

print("Final Test F1:",
      round(f1_score(
          y_test, final_pred, zero_division=0
      ), 4))

print("\nAll evaluation steps completed.")

