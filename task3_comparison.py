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
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("bank.csv", sep=";")

numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]

X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)


def make_preprocessing():
  return ColumnTransformer([
      ("numbers", StandardScaler(), numeric),
      ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
  ])


candidates = [
    (
        "KNN",
        f"n_neighbors={k}",
        Pipeline([
            ("prepare", make_preprocessing()),
            ("model", KNeighborsClassifier(n_neighbors=k)),
        ]),
    )
    for k in [3, 5, 9]
] + [
    (
        "Decision Tree",
        f"max_depth={d}",
        Pipeline([
            ("prepare", make_preprocessing()),
            ("model", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ]),
    )
    for d in [3, 5, 8]
]

lines = ["Six candidate models and their validation F1-scores:"]
best_candidate = None
best_val_f1 = -1.0

for model_name, setting, pipe in candidates:
  pipe.fit(X_train, y_train)
  val_pred = pipe.predict(X_val)
  val_f1 = f1_score(y_val, val_pred, zero_division=0)
  lines.append(f"  {model_name} ({setting}): Validation F1 = {val_f1:.3f}")

  if val_f1 > best_val_f1:
    best_val_f1 = val_f1
    best_candidate = (model_name, setting, pipe)

chosen_name, chosen_setting, chosen_pipeline = best_candidate
lines.extend([
    "",
    (
        f"Chosen classifier and setting: {chosen_name} with {chosen_setting}"
        f" (Validation F1 = {best_val_f1:.3f})"
    ),
])

test_pred = chosen_pipeline.predict(X_test)
test_prob = chosen_pipeline.predict_proba(X_test)[:, 1]
test_cm = confusion_matrix(y_test, test_pred)

test_precision = precision_score(y_test, test_pred, zero_division=0)
test_recall = recall_score(y_test, test_pred, zero_division=0)
test_f1 = f1_score(y_test, test_pred, zero_division=0)
test_roc_auc = roc_auc_score(y_test, test_prob)

lines.extend([
    "",
    "Final test evaluation (chosen pipeline only):",
    "Confusion matrix:",
    str(test_cm),
    f"Precision: {test_precision:.3f}",
    f"Recall: {test_recall:.3f}",
    f"F1-score: {test_f1:.3f}",
    f"ROC-AUC: {test_roc_auc:.3f}",
    "",
    (
        "Conclusion on false negatives and recall: Because term deposit"
        " subscribers ('yes') are a minority class, false negatives occur when"
        " potential subscribers are overlooked and recall measures how many"
        " true subscribers the model successfully captures. Low recall means"
        " many interested customers are missed during campaign targeting, so"
        " balancing recall and precision via F1-score helps avoid losing"
        " viable leads without flooding outreach with non-subscribers."
    ),
])

output_text = "\n".join(lines)
print(output_text)

with open("task3_results.txt", "w", encoding="utf-8") as f:
  f.write(output_text + "\n")