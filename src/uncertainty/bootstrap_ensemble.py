
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("results")

INPUT_FILE = RESULTS_DIR / "ensemble_validation_scores.csv"

N_BOOTSTRAPS = 1000
RANDOM_STATE = 42

MACHINE_COLUMN = "machineID"
ERROR_COLUMN = "baseline_error"
UNCERTAINTY_COLUMN = "u_ensemble"


# --------------------------------------------------
# Load validation predictions
# --------------------------------------------------

def load_data():
    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        MACHINE_COLUMN,
        ERROR_COLUMN,
        UNCERTAINTY_COLUMN,
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=required_columns).copy()
    df[ERROR_COLUMN] = df[ERROR_COLUMN].astype(int)

    if not set(df[ERROR_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("baseline_error must contain only 0 and 1.")

    return df


# --------------------------------------------------
# Calculate error-detection metrics
# --------------------------------------------------

def calculate_metrics(df):
    y_true = df[ERROR_COLUMN].to_numpy()
    scores = df[UNCERTAINTY_COLUMN].to_numpy()

    # AUROC and AUPRC require both classes.
    if len(np.unique(y_true)) < 2:
        return None

    return {
        "auroc": roc_auc_score(y_true, scores),
        "auprc": average_precision_score(y_true, scores),
        "n_rows": len(df),
        "n_errors": int(y_true.sum()),
    }


# --------------------------------------------------
# Machine-level bootstrap
# --------------------------------------------------

def machine_bootstrap(df, n_bootstraps=1000, seed=42):

    rng = np.random.default_rng(seed)

    machines = df[MACHINE_COLUMN].unique()

    # Keep all rows belonging to each machine together.
    machine_groups = {
        machine: group
        for machine, group in df.groupby(MACHINE_COLUMN)
    }

    results = []

    print("\nStarting machine-level bootstrap")
    print("--------------------------------")
    print(f"Validation rows: {len(df)}")
    print(f"Validation machines: {len(machines)}")
    print(f"Original errors: {df[ERROR_COLUMN].sum()}")
    print(f"Bootstrap iterations: {n_bootstraps}")

    for iteration in range(n_bootstraps):

        # Sample machines with replacement.
        sampled_machines = rng.choice(
            machines,
            size=len(machines),
            replace=True,
        )

        # Repeatedly selected machines contribute their rows
        # repeatedly to the bootstrap sample.
        bootstrap_df = pd.concat(
            [machine_groups[m] for m in sampled_machines],
            ignore_index=True,
        )

        metrics = calculate_metrics(bootstrap_df)

        if metrics is None:
            continue

        metrics["iteration"] = iteration
        results.append(metrics)

        if (iteration + 1) % 100 == 0:
            print(f"Completed {iteration + 1}/{n_bootstraps}")

    return pd.DataFrame(results)


# --------------------------------------------------
# Summarize confidence intervals
# --------------------------------------------------

def summarize_bootstrap(bootstrap_results, original_metrics):

    summary = []

    for metric in ["auroc", "auprc"]:

        values = bootstrap_results[metric].to_numpy()

        lower = np.percentile(values, 2.5)
        upper = np.percentile(values, 97.5)

        summary.append({
            "metric": metric,
            "original_value": original_metrics[metric],
            "bootstrap_mean": values.mean(),
            "ci_lower_95": lower,
            "ci_upper_95": upper,
            "valid_bootstraps": len(values),
        })

    return pd.DataFrame(summary)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Ensemble disagreement: machine-level bootstrap")
    print("================================================")

    df = load_data()

    print("\nOriginal validation results")
    print("---------------------------")

    original_metrics = calculate_metrics(df)

    for key, value in original_metrics.items():
        print(f"{key}: {value}")

    bootstrap_results = machine_bootstrap(
        df,
        n_bootstraps=N_BOOTSTRAPS,
        seed=RANDOM_STATE,
    )

    summary = summarize_bootstrap(
        bootstrap_results,
        original_metrics,
    )

    # Save results.
    draws_path = RESULTS_DIR / "ensemble_bootstrap_draws.csv"
    summary_path = RESULTS_DIR / "ensemble_bootstrap_summary.csv"

    bootstrap_results.to_csv(draws_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nBootstrap confidence intervals")
    print("--------------------------------")

    for _, row in summary.iterrows():
        print(f"\n{row['metric'].upper()}")
        print(f"Original value: {row['original_value']:.6f}")
        print(f"Bootstrap mean: {row['bootstrap_mean']:.6f}")
        print(
            f"95% CI: "
            f"[{row['ci_lower_95']:.6f}, "
            f"{row['ci_upper_95']:.6f}]"
        )
        print(f"Valid bootstrap samples: {row['valid_bootstraps']}")

    print("\nSaved:")
    print(draws_path)
    print(summary_path)


if __name__ == "__main__":
    main()
