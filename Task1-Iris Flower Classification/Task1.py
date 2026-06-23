"""
Iris Flower Classification - Task1

This script performs an end-to-end classification task using the Iris dataset.
It loads data (local `iris.csv` if present), does exploratory plots, trains a
Random Forest classifier, evaluates performance, and shows feature importances.

Usage:
  python Task1.py           # uses bundled sklearn iris if no iris.csv present
  python Task1.py -s model.joblib
  python Task1.py --no-plots
"""

import argparse
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_dataset(path: str = "iris.csv") -> pd.DataFrame:
    """Load dataset from local CSV if available, otherwise load from sklearn."""
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df

    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])
    df['Species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return df


def run_pipeline(save_model: str | None = None, show_plots: bool = True) -> None:
    sns.set(style='whitegrid')
    df = load_dataset()

    print("\nDataset shape:", df.shape)
    print(df.head())

    if 'Species' not in df.columns:
        raise ValueError("Dataset must contain a 'Species' column.")

    # Visualizations (optional)
    if show_plots:
        plt.figure(figsize=(8, 5))
        sns.countplot(x='Species', data=df)
        plt.title("Distribution of Iris Species")
        plt.show()

        try:
            df.drop(['Id'], axis=1).hist(figsize=(12, 8), bins=20)
            plt.suptitle("Feature Distributions")
            plt.show()
        except Exception:
            pass

    # Prepare features and labels
    X = df[[c for c in df.columns if c not in ('Id', 'Species')]]
    y = df['Species']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("\nModel accuracy on test set: {:.2f}%".format(accuracy * 100))

    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # Cross-validation scores
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
    print("\n5-fold CV accuracy: {:.2f}% ± {:.2f}%".format(cv_scores.mean() * 100, cv_scores.std() * 100))

    # Feature importance
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': importance})
    feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
    print("\nFeature importances:\n", feature_importance)

    plt.figure(figsize=(7, 4))
    sns.barplot(x='Importance', y='Feature', data=feature_importance)
    plt.title('Feature Importance')
    plt.show()

    # Save model if requested
    if save_model:
        model_path = Path(save_model)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        print(f"Model saved to: {model_path}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Iris classification pipeline')
    p.add_argument('--save-model', '-s', help='Path to save trained model (joblib)')
    p.add_argument('--no-plots', action='store_true', help='Disable plotting')
    return p.parse_args(argv)


if __name__ == '__main__':
    args = parse_args(sys.argv[1:])
    run_pipeline(save_model=args.save_model, show_plots=not args.no_plots)
