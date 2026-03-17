"""
models.py — Model Training and Evaluation

Trains Logistic Regression and/or Decision Tree classifiers across
multiple train/test splits and reports Accuracy, Recall, and F1-Score.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import recall_score, f1_score


def run_splits(data: pd.DataFrame, target, n_splits: int = 10, test_size: float = 0.2):
    """
    Generate n_splits independent 80/20 train/test splits using
    random seeds 1 through n_splits.

    Returns a list of (X_train, X_test, y_train, y_test) tuples.
    """
    splits = []
    for seed in range(1, n_splits + 1):
        X_train, X_test, y_train, y_test = train_test_split(
            data, target, test_size=test_size, random_state=seed
        )
        splits.append((X_train, X_test, y_train, y_test))
    return splits


def evaluate(name: str, splits: list, model_fn):
    """
    Train and evaluate a classifier on each split.

    Args:
        name:     display name for the model
        splits:   list of (X_train, X_test, y_train, y_test) tuples
        model_fn: callable that returns an unfitted sklearn estimator

    Returns:
        dict with lists of accuracy, recall, and f1 scores across splits
    """
    print(f"\n{'='*50}")
    print(f"  Model: {name}")
    print(f"{'='*50}")

    results = {'accuracy': [], 'recall': [], 'f1': []}

    for i, (X_train, X_test, y_train, y_test) in enumerate(splits, start=1):
        clf = model_fn()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = clf.score(X_test, y_test)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results['accuracy'].append(acc)
        results['recall'].append(rec)
        results['f1'].append(f1)

        print(f"  Split {i:2d} | Accuracy: {acc:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}")

    print(f"  {'-'*44}")
    print(f"  Average | Accuracy: {np.mean(results['accuracy']):.4f}  "
          f"Recall: {np.mean(results['recall']):.4f}  "
          f"F1: {np.mean(results['f1']):.4f}")

    return results


def run_logistic_regression(splits: list, max_iter: int = 1000):
    """Train and evaluate Logistic Regression across all splits."""
    return evaluate(
        name="Logistic Regression",
        splits=splits,
        model_fn=lambda: LogisticRegression(max_iter=max_iter)
    )


def run_decision_tree(splits: list, max_depth: int = 6):
    """Train and evaluate Decision Tree across all splits."""
    return evaluate(
        name=f"Decision Tree (max_depth={max_depth})",
        splits=splits,
        model_fn=lambda: DecisionTreeClassifier(max_depth=max_depth)
    )
