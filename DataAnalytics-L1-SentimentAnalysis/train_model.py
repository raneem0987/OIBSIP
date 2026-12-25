
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import clean_text


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Tweets.csv"
MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# Remove duplicate tweets
df = df.drop_duplicates(subset="text").copy()

# Clean text using the original preprocessing function
df["clean_text"] = df["text"].apply(clean_text)

# Remove empty tweets
df = df[df["clean_text"] != ""].copy()

print(f"Final dataset size: {len(df):,}")

# Features and target
X = df["clean_text"]
y = df["airline_sentiment"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training samples: {len(X_train):,}")
print(f"Testing samples: {len(X_test):,}")

# TF-IDF vectorization
tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF features: {X_train_tfidf.shape[1]:,}")

# Models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Logistic Regression (balanced)": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}

results = []
predictions = {}

print("\nTraining models...")

for name, model in models.items():

    model.fit(X_train_tfidf, y_train)

    pred = model.predict(X_test_tfidf)
    predictions[name] = pred

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(
            y_test, pred, average="macro"
        ),
        "Recall (macro)": recall_score(
            y_test, pred, average="macro"
        ),
        "F1 (macro)": f1_score(
            y_test, pred, average="macro"
        )
    })

# Compare models
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 (macro)",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print(f"\nBest model: {best_model_name}")

# Detailed evaluation
best_predictions = predictions[best_model_name]

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, best_predictions))

print("\nCONFUSION MATRIX")
print(confusion_matrix(
    y_test,
    best_predictions,
    labels=["negative", "neutral", "positive"]
))

# Save model and vectorizer
joblib.dump(
    best_model,
    MODELS_DIR / "sentiment_model.pkl"
)

joblib.dump(
    tfidf,
    MODELS_DIR / "tfidf_vectorizer.pkl"
)

# Save evaluation results
results_df.to_csv(
    MODELS_DIR / "model_comparison.csv",
    index=False
)

metadata = {
    "best_model": best_model_name,
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "tfidf_features": X_train_tfidf.shape[1],
    "total_cleaned_records": len(df)
}

with open(
    MODELS_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\nModel training completed successfully!")
print("Saved files inside the models folder.")
