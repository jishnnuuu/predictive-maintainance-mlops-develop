from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

FEATURE_PATH = Path("data/features/baseline_features.csv")
MODEL_PATH = Path("models/xgboost_baseline.json")
FEATURES_PATH = Path("models/xgboost_features.json")
METRICS_PATH = Path("metrics/baseline_metrics.json")

RESULTS_DIR = Path("results")
PREDICTIONS_PATH = RESULTS_DIR / "baseline_predictions.csv"
IMPORTANCE_PATH = RESULTS_DIR / "feature_importance.csv"

TARGET = "failure_next_24h"


# --------------------------------------------------
# Load data and experiment configuration
# --------------------------------------------------

def load_data():
    df = pd.read_csv(FEATURE_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])

    return df.sort_values(
        ["datetime", "machineID"]
    ).reset_index(drop=True)


def load_artifacts():
    with open(FEATURES_PATH, encoding="utf-8") as f:
        feature_names = json.load(f)

    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    with open("params.yaml", encoding="utf-8") as f:
        import yaml
        params = yaml.safe_load(f)

    threshold = float(metrics["test"]["threshold"])

    return feature_names, threshold, params


def get_test_data(df, params):
    split = params["split"]

    val_end = pd.Timestamp(split["validation_end"])
    test_end = pd.Timestamp(split["test_end"])

    test = df[
        (df["datetime"] >= val_end) &
        (df["datetime"] < test_end)
    ].copy()

    return test


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    print("Loading dataset and saved artifacts...")

    df = load_data()
    feature_names, threshold, params = load_artifacts()

    test = get_test_data(df, params)

    print(f"Total feature rows: {len(df):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Test start: {test['datetime'].min()}")
    print(f"Test end:   {test['datetime'].max()}")
    print(f"Threshold:  {threshold:.4f}")

    # Check that the expected features exist.
    missing = set(feature_names) - set(test.columns)

    if missing:
        raise ValueError(f"Missing model features: {sorted(missing)}")

    X_test = test[feature_names]
    y_test = test[TARGET].astype(int).to_numpy()

    # Load the existing model. No retraining.
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    # Generate probabilities and binary predictions.
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Error label: 1 = incorrect, 0 = correct.
    errors = (predictions != y_test).astype(int)

    # --------------------------------------------------
    # Baseline evaluation
    # --------------------------------------------------

    print("\nBaseline test results:")
    print(f"PR-AUC:     {average_precision_score(y_test, probabilities):.6f}")
    print(f"Precision:  {precision_score(y_test, predictions, zero_division=0):.6f}")
    print(f"Recall:     {recall_score(y_test, predictions, zero_division=0):.6f}")
    print(f"F1:         {f1_score(y_test, predictions, zero_division=0):.6f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print(f"\nTotal predictions: {len(errors):,}")
    print(f"Correct predictions: {(errors == 0).sum():,}")
    print(f"Incorrect predictions: {errors.sum():,}")
    print(f"Error rate: {errors.mean():.6%}")

    # --------------------------------------------------
    # Save prediction-level results
    # --------------------------------------------------

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = pd.DataFrame({
        "machine_id": test["machineID"].to_numpy(),
        "timestamp": test["datetime"].to_numpy(),
        "label": y_test,
        "prob": probabilities,
        "pred": predictions,
        "error": errors,
    })

    output.to_csv(PREDICTIONS_PATH, index=False)

    print(f"\nSaved predictions: {PREDICTIONS_PATH}")

    # --------------------------------------------------
    # Feature importance for initial leakage investigation
    # --------------------------------------------------

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance.to_csv(IMPORTANCE_PATH, index=False)

    print("\nTop 10 features:")
    print(importance.head(10).to_string(index=False))

    print(f"\nSaved feature importance: {IMPORTANCE_PATH}")


if __name__ == "__main__":
    main()