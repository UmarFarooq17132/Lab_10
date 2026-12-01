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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")

numeric = ["balance", "campaign"]
categorical = ["education", "marital"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
])

results = []
lines = []

for depth in [4, 8]:
  tree_pipeline = Pipeline([
      ("prepare", preprocessing),
      ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
  ])
  tree_pipeline.fit(X_train, y_train)

  predicted = tree_pipeline.predict(X_test)
  probability = tree_pipeline.predict_proba(X_test)[:, 1]
  cm = confusion_matrix(y_test, predicted)

  precision = precision_score(y_test, predicted, zero_division=0)
  recall = recall_score(y_test, predicted, zero_division=0)
  f1 = f1_score(y_test, predicted, zero_division=0)
  roc_auc = roc_auc_score(y_test, probability)

  results.append({
      "depth": depth,
      "f1": f1,
      "roc_auc": roc_auc,
  })

  lines.extend([
      f"Depth {depth}:",
      "Confusion matrix:",
      str(cm),
      f"Precision: {precision:.3f}",
      f"Recall: {recall:.3f}",
      f"F1-score: {f1:.3f}",
      f"ROC-AUC: {roc_auc:.3f}",
      "",
  ])

lines.append("Comparison:")
lines.append("depth | F1-score | ROC-AUC")
for row in results:
  lines.append(f"{row['depth']}     | {row['f1']:.3f}    | {row['roc_auc']:.3f}")

best_row = max(results, key=lambda r: r["f1"])
lines.extend([
    "",
    (
        f"Depth {best_row['depth']} achieves the better test F1-score"
        f" ({best_row['f1']:.3f})."
    ),
])

output_text = "\n".join(lines)
print(output_text)

with open("task2_results.txt", "w", encoding="utf-8") as f:
  f.write(output_text + "\n")