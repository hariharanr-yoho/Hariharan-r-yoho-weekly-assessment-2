import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score

from sklearn.tree import DecisionTreeClassifier

from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import make_pipeline

from sklearn.metrics import accuracy_score


import os
import pandas as pd

# Search for the CSV inside your Desktop folders

desktop = r"C:\Users\HP\Desktop"

file_path = None

for root, dirs, files in os.walk(desktop):
    for file in files:
        if file.lower() == "loan_approval_dataset.csv":
            file_path = os.path.join(root, file)
            break
    if file_path:
        break

if file_path is None:
    raise FileNotFoundError(
        "loan_approval_dataset.csv not found on Desktop"
    )

print("Dataset found:", file_path)

df = pd.read_csv(file_path)

df.columns = df.columns.str.strip()

print(df.head())
print("Dataset shape:", df.shape)

file_path = r"C:\Users\HP\Desktop\weekly assessment 2\loan_approval_dataset.csv"

df = pd.read_csv(file_path)

df.columns = df.columns.str.strip()
# Remove loan ID

df = df.drop("loan_id", axis=1)

# Convert target into binary values

# Remove spaces from loan_status values

df["loan_status"] = df["loan_status"].astype(str).str.strip()

# Convert Approved and Rejected into numbers

df["loan_status"] = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

# Check for missing target values

print("Missing target values:", df["loan_status"].isna().sum())

# Remove rows with missing target values

df = df.dropna(subset=["loan_status"])

df["loan_status"] = df["loan_status"].astype(int)

# Convert categorical columns

X = pd.get_dummies(
    df.drop("loan_status", axis=1),
    drop_first=True,
    dtype=int
)

# Target

y = df["loan_status"]

print("Features:", X.shape)
print("Target:", y.shape)
from sklearn.model_selection import train_test_split

# First split: 80% temporary, 20% test

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: 60% train, 20% validation

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
# TASK 1: DECISION TREE OVERFITTING

depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

print("\nDECISION TREE RESULTS")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train the model

    model.fit(X_train, y_train)

    # Training accuracy

    train_pred = model.predict(X_train)

    train_acc = accuracy_score(
        y_train,
        train_pred
    )

    # Validation accuracy

    val_pred = model.predict(X_val)

    val_acc = accuracy_score(
        y_val,
        val_pred
    )

    train_scores.append(train_acc)
    val_scores.append(val_acc)

    print(
        f"Depth {depth}: "
        f"Train {train_acc:.2f} "
        f"Val {val_acc:.2f}"
    )


# PLOT THE ACCURACY GRAPH

plt.figure(figsize=(9, 5))

plt.plot(
    ["1", "3", "5", "10", "None"],
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    ["1", "3", "5", "10", "None"],
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Tree Depth")

plt.ylabel("Accuracy")

plt.title("Decision Tree Overfitting Analysis")

plt.legend()

plt.grid(True)

plt.show()

plt.figure(figsize=(9, 5))

plt.plot(
    ["1", "3", "5", "10", "None"],
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    ["1", "3", "5", "10", "None"],
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")

plt.title("Decision Tree Overfitting Analysis")

plt.legend()
plt.grid(True)

plt.savefig("decision_tree_overfitting.png")

plt.show()

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# Create Logistic Regression pipeline

pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

# Perform 5-fold cross validation

scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nLOGISTIC REGRESSION RESULTS")

print("Fold Scores:", scores)

print("Mean Accuracy:", scores.mean())

print("Standard Deviation:", scores.std())

print(
    f"CV: {scores.mean():.2f} +/- {scores.std():.2f}"
)

# TASK 1: DATA LEAKAGE DEMONSTRATION

from sklearn.preprocessing import StandardScaler

# INCORRECT SCALING

scaler_bad = StandardScaler()

X_bad = scaler_bad.fit_transform(X)

print("\nIncorrect scaling completed")


# CORRECT SCALING

scaler_good = StandardScaler()

# Fit only on training data

X_train_scaled = scaler_good.fit_transform(X_train)

# Transform validation and test data

X_val_scaled = scaler_good.transform(X_val)

X_test_scaled = scaler_good.transform(X_test)

print("Correct scaling completed")

# TASK 1: ML PROBLEM CLASSIFICATION

print("\nML PROBLEM CLASSIFICATION")

print("1. Spam Detection: Supervised Learning")

print("2. Customer Segmentation: Unsupervised Learning")

print("3. House Price Prediction: Supervised Learning")

print("4. Anomaly Detection: Unsupervised Learning")


# TASK 1: SEVEN STEPS OF ML WORKFLOW

print("\nSEVEN STEPS OF ML WORKFLOW")

print("1. Problem Definition")

print("2. Data Collection")

print("3. Data Cleaning and Preprocessing")

print("4. Exploratory Data Analysis")

print("5. Feature Engineering and Data Splitting")

print("6. Model Training and Evaluation")

print("7. Deployment and Monitoring")

print("\nFINAL TEST SET STATUS")

print("Test data shape:", X_test.shape)

print("Test data was kept aside during training and validation.")
plt.savefig("decision_tree_overfitting.png")