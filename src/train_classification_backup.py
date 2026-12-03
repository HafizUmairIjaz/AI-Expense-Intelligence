
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned expense dataset
data_path = BASE_DIR / "dataset" / "cleaned_expenses.csv"
df = pd.read_csv(data_path)

# Select input and target
X = df["description"]
y = df["category"]

print("Dataset Shape:", df.shape)
print("Number of Categories:", y.nunique())

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Create ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),
    (
        "classifier",
        LogisticRegression(max_iter=1000)
    )
])

# Train model
print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

# Predict test data
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n--- MODEL EVALUATION ---")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save trained model
model_path = BASE_DIR / "models" / "expense_classifier.pkl"

joblib.dump(model, model_path)

print("\nTrained Model Saved Successfully!")
print("Model Location:", model_path)

# Test a new transaction
sample = ["Dinner at KFC"]

prediction = model.predict(sample)

print("\n--- NEW TRANSACTION TEST ---")
print("Description:", sample[0])
print("Predicted Category:", prediction[0])
