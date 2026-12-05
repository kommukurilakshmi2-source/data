"""
Data Science Tool Mastery Project
Exploratory Data Analysis and Machine Learning Using Python

Run: python data_science_project.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

def main():
    # 1. Load data and create a tabular representation
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df["target_name"] = df["target"].map(dict(enumerate(wine.target_names)))

    print("DATASET OVERVIEW")
    print("----------------")
    print(f"Rows: {df.shape[0]}, columns: {df.shape[1]}")
    print("\nFirst five rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nDescriptive statistics:")
    print(df.describe().round(2))

    # 2. Basic data quality checks
    duplicate_count = int(df.duplicated().sum())
    missing_count = int(df.isna().sum().sum())
    print(f"\nDuplicate rows: {duplicate_count}")
    print(f"Total missing cells: {missing_count}")

    # 3. Exploratory data analysis and visualization
    sns.set_theme(style="whitegrid")
    selected = ["alcohol", "malic_acid", "ash", "magnesium"]
    df[selected].hist(figsize=(10, 7), bins=15)
    plt.suptitle("Feature distributions")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)
    plt.close()

    plt.figure(figsize=(12, 9))
    sns.heatmap(df[wine.feature_names].corr(), cmap="coolwarm", center=0)
    plt.title("Wine dataset feature correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 4. Prepare features and target
    X = df[wine.feature_names]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # 5. Build a reproducible preprocessing + model pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))
    ])
    model.fit(X_train, y_train)

    # 6. Evaluate on held-out test data
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, target_names=wine.target_names
    )
    matrix = confusion_matrix(y_test, predictions)

    print("\nMODEL EVALUATION")
    print("----------------")
    print(f"Test accuracy: {accuracy:.3f}")
    print(report)

    with open(OUTPUT_DIR / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test accuracy: {accuracy:.3f}\n\n")
        f.write(report)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=wine.target_names, yticklabels=wine.target_names
    )
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\nFinished. Results saved in: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
