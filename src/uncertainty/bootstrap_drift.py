"""
Machine-level bootstrap confidence intervals for sensor-drift experiments.

Input:
    results/drift_test_scores.csv

Expected columns:
    scenario, machineID, baseline_error,
    u_entropy, u_pert, u_std, u_ensemble

Outputs:
    results/drift_bootstrap_summary.csv
    results/drift_bootstrap_draws.csv

Run from the project root:
    python -m src.uncertainty.bootstrap_drift
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("results")
INPUT_PATH = RESULTS_DIR / "drift_test_scores.csv"

N_BOOTSTRAP = 1000
RANDOM_SEED = 42

MACHINE_COLUMN = "machineID"
SCENARIO_COLUMN = "scenario"
ERROR_COLUMN = "baseline_error"

UNCERTAINTY_COLUMNS = [
    "u_entropy",
    "u_pert",
    "u_std",
    "u_ensemble",
]


# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def calculate_metrics(y_true, scores):
    """Return AUROC and AUPRC, or NaN if a class is absent."""
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if np.unique(y_true).size < 2:
        return np.nan, np.nan

    if not np.isfinite(scores).all():
        raise ValueError("Uncertainty scores contain NaN or infinite values.")

    return (
        float(roc_auc_score(y_true, scores)),
        float(average_precision_score(y_true, scores)),
    )


# --------------------------------------------------
# Cluster bootstrap
# --------------------------------------------------

def bootstrap_one_scenario(
    scenario_df,
    scenario_name,
    rng,
):
    """
    Resample machines with replacement.

    Every row belonging to a selected machine is retained. If a machine
    is sampled more than once, its complete cluster is included repeatedly.
    """
    machines = scenario_df[MACHINE_COLUMN].drop_duplicates().to_numpy()

    # Store each machine's complete set of rows.
    machine_groups = {
        machine: group
        for machine, group in scenario_df.groupby(MACHINE_COLUMN, sort=False)
    }

    y = scenario_df[ERROR_COLUMN].to_numpy(dtype=int)

    print(f"\nScenario: {scenario_name}")
    print("-" * 60)
    print("Rows:", len(scenario_df))
    print("Machines:", len(machines))
    print("Errors:", int(y.sum()))
    print("Error prevalence:", f"{y.mean():.8%}")

    # Original full-sample point estimates.
    summary = {
        "scenario": scenario_name,
        "rows": len(scenario_df),
        "machines": len(machines),
        "errors": int(y.sum()),
        "error_prevalence": float(y.mean()),
    }

    for uncertainty in UNCERTAINTY_COLUMNS:
        auroc, auprc = calculate_metrics(
            y,
            scenario_df[uncertainty].to_numpy(dtype=float),
        )
        summary[f"{uncertainty}_auroc_point"] = auroc
        summary[f"{uncertainty}_auprc_point"] = auprc

    # Bootstrap draws.
    draws = []
    valid_counts = {
        f"{metric}_{uncertainty}": 0
        for uncertainty in UNCERTAINTY_COLUMNS
        for metric in ("auroc", "auprc")
    }

    for iteration in range(N_BOOTSTRAP):
        sampled_machines = rng.choice(
            machines,
            size=len(machines),
            replace=True,
        )

        # Concatenate whole machine clusters, preserving duplicate draws.
        sampled_df = pd.concat(
            [machine_groups[machine] for machine in sampled_machines],
            ignore_index=True,
        )

        y_boot = sampled_df[ERROR_COLUMN].to_numpy(dtype=int)

        draw = {
            "scenario": scenario_name,
            "iteration": iteration,
            "rows": len(sampled_df),
            "errors": int(y_boot.sum()),
        }

        for uncertainty in UNCERTAINTY_COLUMNS:
            scores_boot = sampled_df[uncertainty].to_numpy(dtype=float)
            auroc, auprc = calculate_metrics(y_boot, scores_boot)

            draw[f"{uncertainty}_auroc"] = auroc
            draw[f"{uncertainty}_auprc"] = auprc

            if np.isfinite(auroc):
                valid_counts[f"auroc_{uncertainty}"] += 1
            if np.isfinite(auprc):
                valid_counts[f"auprc_{uncertainty}"] += 1

        draws.append(draw)

    draws_df = pd.DataFrame(draws)

    # Percentile confidence intervals from valid bootstrap replicates.
    for uncertainty in UNCERTAINTY_COLUMNS:
        for metric in ("auroc", "auprc"):
            column = f"{uncertainty}_{metric}"
            valid_values = draws_df[column].dropna().to_numpy()

            summary[f"{column}_bootstrap_mean"] = (
                float(np.mean(valid_values)) if len(valid_values) else np.nan
            )
            summary[f"{column}_ci_lower"] = (
                float(np.percentile(valid_values, 2.5))
                if len(valid_values) else np.nan
            )
            summary[f"{column}_ci_upper"] = (
                float(np.percentile(valid_values, 97.5))
                if len(valid_values) else np.nan
            )
            summary[f"{column}_valid_replicates"] = int(len(valid_values))
            summary[f"{column}_invalid_replicates"] = int(
                N_BOOTSTRAP - len(valid_values)
            )

    print("\nPoint estimates and 95% machine-bootstrap CIs:")
    for uncertainty in UNCERTAINTY_COLUMNS:
        for metric in ("auroc", "auprc"):
            column = f"{uncertainty}_{metric}"
            point = summary[f"{column}_point"]
            lower = summary[f"{column}_ci_lower"]
            upper = summary[f"{column}_ci_upper"]
            valid = summary[f"{column}_valid_replicates"]

            print(
                f"{column}: point={point:.6f}, "
                f"95% CI=[{lower:.6f}, {upper:.6f}], "
                f"valid={valid}/{N_BOOTSTRAP}"
            )

    return summary, draws_df


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_PATH}. "
            "Run the sensor drift experiment first."
        )

    df = pd.read_csv(INPUT_PATH, parse_dates=["datetime"])

    required_columns = {
        SCENARIO_COLUMN,
        MACHINE_COLUMN,
        ERROR_COLUMN,
        "datetime",
        *UNCERTAINTY_COLUMNS,
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {INPUT_PATH}: {sorted(missing)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Input contains missing values in required columns.")

    df[ERROR_COLUMN] = df[ERROR_COLUMN].astype(int)

    if not set(df[ERROR_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("baseline_error must contain only 0 and 1.")

    expected_scenarios = {
        "normal",
        "mean_shift",
        "variance_shift",
        "combined_shift",
    }
    found_scenarios = set(df[SCENARIO_COLUMN].unique())

    if found_scenarios != expected_scenarios:
        raise ValueError(
            f"Expected scenarios {sorted(expected_scenarios)}, "
            f"found {sorted(found_scenarios)}."
        )

    # Verify every scenario has the same test observations.
    reference_keys = None
    for scenario in sorted(expected_scenarios):
        scenario_df = df[df[SCENARIO_COLUMN] == scenario].copy()

        keys = set(
            zip(
                scenario_df[MACHINE_COLUMN],
                scenario_df["datetime"],
            )
        )

        if reference_keys is None:
            reference_keys = keys
        elif keys != reference_keys:
            raise ValueError(
                f"Scenario {scenario} does not contain the same "
                "machine/timestamp observations as the other scenarios."
            )

        if len(scenario_df) != 146400:
            raise ValueError(
                f"{scenario}: expected 146400 rows, got {len(scenario_df)}."
            )

        if scenario_df[MACHINE_COLUMN].nunique() != 100:
            raise ValueError(
                f"{scenario}: expected 100 machines, got "
                f"{scenario_df[MACHINE_COLUMN].nunique()}."
            )

    print("Sensor-drift machine-level bootstrap")
    print("====================================")
    print("Input:", INPUT_PATH)
    print("Bootstrap iterations:", N_BOOTSTRAP)
    print("Random seed:", RANDOM_SEED)
    print("Rows per scenario: 146400")
    print("Machines per scenario: 100")
    print("Scenarios:", ", ".join(sorted(expected_scenarios)))

    rng = np.random.default_rng(RANDOM_SEED)

    summaries = []
    all_draws = []

    # Separate machine resampling for each scenario.
    for scenario in [
        "normal",
        "mean_shift",
        "variance_shift",
        "combined_shift",
    ]:
        scenario_df = df[df[SCENARIO_COLUMN] == scenario].copy()

        summary, draws = bootstrap_one_scenario(
            scenario_df=scenario_df,
            scenario_name=scenario,
            rng=rng,
        )

        summaries.append(summary)
        all_draws.append(draws)

    summary_df = pd.DataFrame(summaries)
    draws_df = pd.concat(all_draws, ignore_index=True)

    summary_path = RESULTS_DIR / "drift_bootstrap_summary.csv"
    draws_path = RESULTS_DIR / "drift_bootstrap_draws.csv"

    summary_df.to_csv(summary_path, index=False)
    draws_df.to_csv(draws_path, index=False)

    print("\n" + "=" * 60)
    print("BOOTSTRAP SUMMARY — u_std and ensemble")
    print("=" * 60)

    display_columns = ["scenario"]
    for uncertainty in ("u_std", "u_ensemble"):
        for metric in ("auroc", "auprc"):
            display_columns.extend([
                f"{uncertainty}_{metric}_point",
                f"{uncertainty}_{metric}_ci_lower",
                f"{uncertainty}_{metric}_ci_upper",
                f"{uncertainty}_{metric}_valid_replicates",
            ])

    print(summary_df[display_columns].to_string(index=False))

    print("\nSaved:")
    print(summary_path)
    print(draws_path)


if __name__ == "__main__":
    main()