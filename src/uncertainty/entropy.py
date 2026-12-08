
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

INPUT_PATH = Path("results/baseline_predictions.csv")
OUTPUT_PATH = Path("results/entropy_predictions.csv")
METRICS_PATH = Path("results/entropy_metrics.json")


def calculate_entropy(probabilities):
    """
    Calculate normalized binary entropy.

    Returns values in [0, 1]:
        0 = completely confident
        1 = maximally uncertain
    """
    epsilon = 1e-12
    p = np.clip(probabilities, epsilon, 1 - epsilon)

    entropy = -(
        p * np.log(p)
        + (1 - p) * np.log(1 - p)
    ) / np.log(2)

    return entropy


def main():
    print("Loading baseline predictions...")
    df = pd.read_csv(INPUT_PATH)

    required_columns = {"prob", "error"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    probabilities = df["prob"].to_numpy(dtype=float)
    errors = df["error"].to_numpy(dtype=int)

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain NaN or infinite values.")

    if not np.isin(errors, [0, 1]).all():
        raise ValueError("Error column must contain only 0 and 1.")

    print(f"Total predictions: {len(df):,}")
    print(f"Incorrect predictions: {errors.sum():,}")

    # Calculate uncertainty from the model's probabilities.
    df["u_entropy"] = calculate_entropy(probabilities)

    # Treat incorrect predictions as the positive class.
    auroc = roc_auc_score(errors, df["u_entropy"])
    auprc = average_precision_score(errors, df["u_entropy"])

    correct_entropy = df.loc[df["error"] == 0, "u_entropy"]
    incorrect_entropy = df.loc[df["error"] == 1, "u_entropy"]

    results = {
        "method": "plain_entropy",
        "total_predictions": int(len(df)),
        "incorrect_predictions": int(errors.sum()),
        "error_rate": float(errors.mean()),
        "error_detection_auroc": float(auroc),
        "error_detection_auprc": float(auprc),
        "mean_entropy_correct": float(correct_entropy.mean()),
        "mean_entropy_incorrect": float(incorrect_entropy.mean()),
        "median_entropy_correct": float(correct_entropy.median()),
        "median_entropy_incorrect": float(incorrect_entropy.median()),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\nPlain entropy results:")
    print(f"Error-detection AUROC: {auroc:.6f}")
    print(f"Error-detection AUPRC: {auprc:.6f}")

    print("\nMean entropy:")
    print(f"Correct predictions:   {correct_entropy.mean():.6f}")
    print(f"Incorrect predictions: {incorrect_entropy.mean():.6f}")

    print("\nMedian entropy:")
    print(f"Correct predictions:   {correct_entropy.median():.6f}")
    print(f"Incorrect predictions: {incorrect_entropy.median():.6f}")

    print(f"\nSaved predictions: {OUTPUT_PATH}")
    print(f"Saved metrics:     {METRICS_PATH}")


if __name__ == "__main__":
    main()
