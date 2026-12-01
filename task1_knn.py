import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance"]
categorical = ["job", "housing"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

knn_pipeline = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3)),
])

knn_pipeline.fit(X_train, y_train)

predicted = knn_pipeline.predict(X_test)
probability = knn_pipeline.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)

precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
roc_auc = roc_auc_score(y_test, probability)

lines = [
    f"Dataset rows: {len(df)}",
    f"Train/test rows: {len(X_train)} / {len(X_test)}",
    "Confusion matrix (2 x 2):",
    str(cm),
    f"Precision: {precision:.3f}",
    f"Recall: {recall:.3f}",
    f"F1-score: {f1:.3f}",
    f"ROC-AUC: {roc_auc:.3f}",
    "",
    (
        "False Positive (FP): The model predicts a customer will subscribe to"
        " a term deposit (1), but they actually do not subscribe (0), wasting"
        " outreach effort."
    ),
    (
        "False Negative (FN): The model predicts a customer will not subscribe"
        " (0), but they actually would have subscribed (1), causing a missed"
        " deposit opportunity."
    ),
]

output_text = "\n".join(lines)
print(output_text)

with open("task1_results.txt", "w", encoding="utf-8") as f:
  f.write(output_text + "\n")