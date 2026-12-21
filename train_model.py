
import pandas as pd
import numpy as np
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Load dataset
print("Loading dataset...")

data = pd.read_csv("dataset/fake_job_postings.csv")

print("Dataset shape:", data.shape)

# 2. Define features
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

categorical_columns = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function"
]

numeric_columns = [
    "telecommuting",
    "has_company_logo",
    "has_questions"
]

# Check columns
for column in text_columns + categorical_columns + numeric_columns + ["fraudulent"]:
    if column not in data.columns:
        raise ValueError(f"Missing dataset column: {column}")

# 3. Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# 4. Prepare features
data[text_columns] = data[text_columns].fillna("")

data["job_text"] = data[text_columns].agg(" ".join, axis=1)
data["job_text"] = data["job_text"].apply(clean_text)

for column in categorical_columns:
    data[column] = data[column].fillna("Unknown").astype(str)

for column in numeric_columns:
    data[column] = pd.to_numeric(
        data[column], errors="coerce"
    )

# 5. Create feature dataframe
feature_columns = (
    ["job_text"] + categorical_columns + numeric_columns
)

X = data[feature_columns]
y = data["fraudulent"]

print("\nJob distribution:")
print(y.value_counts())

# 6. Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining:", len(X_train))
print("Validation:", len(X_validation))
print("Testing:", len(X_test))

# 7. Build hybrid preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "text",
            TfidfVectorizer(
                max_features=5000,
                stop_words="english",
                ngram_range=(1, 2)
            ),
            "job_text"
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_columns
        ),
        (
            "numeric",
            SimpleImputer(strategy="constant", fill_value=0),
            numeric_columns
        )
    ]
)

# 8. Create complete model
model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        )
    )
])

# 9. Train
print("\nTraining Hybrid AI Model...")

model.fit(X_train, y_train)

print("Hybrid model training completed!")

# 10. Tune threshold using validation data
fake_index = list(model.classes_).index(1)

validation_probabilities = model.predict_proba(
    X_validation
)[:, fake_index]

results = []

for threshold in np.arange(0.30, 0.81, 0.05):

    predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_validation, predictions,
        pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_validation, predictions,
        pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_validation, predictions,
        pos_label=1, zero_division=0
    )

    results.append((threshold, precision, recall, f1))

print("\n========== VALIDATION RESULTS ==========")
print("Threshold | Precision | Recall | F1")

for threshold, precision, recall, f1 in results:
    print(
        f"{threshold:.2f}      | "
        f"{precision:.3f}     | "
        f"{recall:.3f}  | {f1:.3f}"
    )

# Prefer precision while maintaining at least 85% recall
eligible = [
    result for result in results
    if result[2] >= 0.85
]

if eligible:
    best = max(eligible, key=lambda item: (item[1], item[3]))
else:
    best = max(results, key=lambda item: item[3])

best_threshold = float(best[0])

print("\nSelected threshold:", best_threshold)

# 11. Final test evaluation
test_probabilities = model.predict_proba(X_test)[:, fake_index]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\n========== HYBRID MODEL EVALUATION ==========")

print("Accuracy:",
      round(accuracy_score(y_test, test_predictions) * 100, 2))

print("Precision:",
      round(precision_score(y_test, test_predictions) * 100, 2))

print("Recall:",
      round(recall_score(y_test, test_predictions) * 100, 2))

print("F1 Score:",
      round(f1_score(y_test, test_predictions) * 100, 2))

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Genuine Job", "Fake Job"],
    zero_division=0
))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

# 12. Save hybrid model separately
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/hybrid_fake_job_model.pkl")
joblib.dump(best_threshold, "models/hybrid_fake_job_threshold.pkl")

print("\nHybrid model saved successfully!")
print("Model: models/hybrid_fake_job_model.pkl")
print("Threshold: models/hybrid_fake_job_threshold.pkl")
