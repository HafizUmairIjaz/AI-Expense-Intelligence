
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
from sklearn.preprocessing import label_binarize


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_expenses.csv"
MODEL_PATH = BASE_DIR / "models" / "expense_classifier.pkl"
REPORT_PATH = BASE_DIR / "reports"

REPORT_PATH.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD DATASET AND TRAINED MODEL
# =====================================================

print("\nLoading Dataset and Trained Model...")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df["description"].fillna("").astype(str)
y = df["category"]

print("Dataset Shape:", df.shape)
print("Total Categories:", y.nunique())
print("Model Loaded:", type(model).__name__)


# =====================================================
# 3. REPRODUCE ORIGINAL TRAIN/TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# =====================================================
# 4. PREDICTIONS
# =====================================================

print("\nGenerating Predictions...")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

classes = model.classes_


# =====================================================
# 5. EVALUATION METRICS
# =====================================================

accuracy = accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test, y_pred, average="macro", zero_division=0
)

recall_macro = recall_score(
    y_test, y_pred, average="macro", zero_division=0
)

f1_macro = f1_score(
    y_test, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall_weighted = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1_weighted = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob,
    labels=classes,
    multi_class="ovr",
    average="macro"
)

print("\n========== CLASSIFICATION EVALUATION ==========")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Macro Precision:   {precision_macro:.4f}")
print(f"Macro Recall:      {recall_macro:.4f}")
print(f"Macro F1-Score:    {f1_macro:.4f}")
print(f"Weighted Precision:{precision_weighted:.4f}")
print(f"Weighted Recall:   {recall_weighted:.4f}")
print(f"Weighted F1-Score: {f1_weighted:.4f}")
print(f"Macro ROC-AUC:     {roc_auc:.4f}")


# =====================================================
# 6. CLASSIFICATION REPORT
# =====================================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_PATH / "classification_report.csv"
)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# =====================================================
# 7. CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

cm_df.to_csv(
    REPORT_PATH / "confusion_matrix.csv"
)

plt.figure(figsize=(12, 9))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Expense Classification - Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(len(classes)),
    classes,
    rotation=45,
    ha="right"
)

plt.yticks(
    np.arange(len(classes)),
    classes
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(
            j, i, str(cm[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.savefig(
    REPORT_PATH / "confusion_matrix.png",
    dpi=300
)
plt.close()


# =====================================================
# 8. ROC CURVE - MULTICLASS MICRO AVERAGE
# =====================================================

y_test_binary = label_binarize(
    y_test,
    classes=classes
)

fpr, tpr, _ = roc_curve(
    y_test_binary.ravel(),
    y_prob.ravel()
)

micro_roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Micro-average ROC (AUC = {micro_roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multiclass ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "roc_curve.png",
    dpi=300
)
plt.close()


# =====================================================
# 9. PRECISION-RECALL CURVE
# =====================================================

precision_values, recall_values, _ = precision_recall_curve(
    y_test_binary.ravel(),
    y_prob.ravel()
)

average_precision = average_precision_score(
    y_test_binary,
    y_prob,
    average="micro"
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"Micro-average AP = {average_precision:.3f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Multiclass Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "precision_recall_curve.png",
    dpi=300
)
plt.close()


# =====================================================
# 10. SAVE PREDICTIONS
# =====================================================

predictions_df = pd.DataFrame({
    "Description": X_test.values,
    "Actual Category": y_test.values,
    "Predicted Category": y_pred,
    "Correct": y_test.values == y_pred
})

predictions_df.to_csv(
    REPORT_PATH / "test_predictions.csv",
    index=False
)


# =====================================================
# 11. SAVE METRICS SUMMARY
# =====================================================

summary = f"""
EXPENSE CLASSIFICATION MODEL EVALUATION
=======================================

Dataset Records: {len(df)}
Training Records: {len(X_train)}
Testing Records: {len(X_test)}
Number of Categories: {len(classes)}

Model: TF-IDF + Logistic Regression

Accuracy: {accuracy:.4f}
Macro Precision: {precision_macro:.4f}
Macro Recall: {recall_macro:.4f}
Macro F1-Score: {f1_macro:.4f}

Weighted Precision: {precision_weighted:.4f}
Weighted Recall: {recall_weighted:.4f}
Weighted F1-Score: {f1_weighted:.4f}

Macro ROC-AUC: {roc_auc:.4f}
Micro ROC-AUC: {micro_roc_auc:.4f}
Micro Average Precision: {average_precision:.4f}

Correct Predictions: {(y_test.values == y_pred).sum()}
Incorrect Predictions: {(y_test.values != y_pred).sum()}
"""

with open(
    REPORT_PATH / "evaluation_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)


# =====================================================
# 12. FINAL OUTPUT
# =====================================================

print("\nEvaluation Completed Successfully!")

print("\nReports Saved In:")
print(REPORT_PATH)

print("\nGenerated Files:")
for file in sorted(REPORT_PATH.iterdir()):
    print("-", file.name)

print("\n======================================")
