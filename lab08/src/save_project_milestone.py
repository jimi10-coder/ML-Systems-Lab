
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# Add the project root to Python's import path.
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "lab04" / "src"))

from prepare_data import load_adult_dataset
from preprocessing import build_preprocessor


def main():
    output_dir = ROOT_DIR / "lab08" / "project_milestone"
    output_dir.mkdir(parents=True, exist_ok=True)

    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Adult Income dataset...")
    df = load_adult_dataset()

    X = df.drop(columns=["class"])
    y = df["class"]

    # Use the same split as the original Lab 04 experiment.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Apply the same baseline cleaning.
    X_train = X_train.copy().replace("?", np.nan)
    X_test = X_test.copy().replace("?", np.nan)

    # Remove duplicate training rows, as in Lab 04.
    train_data = X_train.copy()
    train_data["class"] = y_train
    train_data = train_data.drop_duplicates()

    y_train = train_data["class"]
    X_train = train_data.drop(columns=["class"])

    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["category", "object"]
    ).columns.tolist()

    # Fit preprocessing only on the training data.
    preprocessor = build_preprocessor(
        numeric_columns,
        categorical_columns
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Train the original baseline model.
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_test_processed)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label=">50K")

    # Save the classifier and fitted preprocessor separately.
    joblib.dump(model, models_dir / "baseline_model.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")

    metrics = {
        "project": "Adult Income Prediction",
        "dataset": "UCI Adult (OpenML version 2)",
        "model": "Logistic Regression",
        "features": "Original features (baseline)",
        "random_state": 42,
        "test_size": 0.30,
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "positive_class": ">50K",
        "max_iterations": 1000
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== MILESTONE RESULTS ==========")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("\nSaved files:")
    print(models_dir / "baseline_model.joblib")
    print(models_dir / "preprocessor.joblib")
    print(output_dir / "metrics.json")


if __name__ == "__main__":
    main()
