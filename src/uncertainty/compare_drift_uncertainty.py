"""
Paired machine-level bootstrap comparison: u_std vs u_ensemble.

Uses the same machine-resampled bootstrap replicate for both uncertainty
methods, preserving the paired comparison.

Inputs:
    results/drift_test_scores.csv
    results/drift_bootstrap_draws.csv

Outputs:
    results/drift_paired_comparison.csv
    results/drift_paired_comparison_draws.csv

Run from the project root:
    python -m src.uncertainty.compare_drift_uncertainty
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


RESULTS_DIR = Path("results")
SCORES_PATH = RESULTS_DIR / "drift_test_scores.csv"
DRAWS_PATH = RESULTS_DIR / "drift_bootstrap_draws.csv"

SCENARIOS = [
    "normal",
    "mean_shift",
    "variance_shift",
    "combined_shift",
]

METHOD_A = "u_std"
METHOD_B = "u_ensemble"
METRICS = ["auroc", "auprc"]


def calculate_metrics(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if np.unique(y_true).size < 2:
        return np.nan, np.nan

    return (
        float(roc_auc_score(y_true, scores)),
        float(average_precision_score(y_true, scores)),
    )


def main():
    if not SCORES_PATH.exists():
        raise FileNotFoundError(f"Missing input: {SCORES_PATH}")
    if not DRAWS_PATH.exists():
        raise FileNotFoundError(
            f"Missing input: {DRAWS_PATH}. "
            "Run bootstrap_drift.py first."
        )

    scores = pd.read_csv(SCORES_PATH, parse_dates=["datetime"])
    draws = pd.read_csv(DRAWS_PATH)

    required_scores = {
        "scenario",
        "machineID",
        "datetime",
        "baseline_error",
        "u_std",
        "u_ensemble",
    }
    required_draws = {
        "scenario",
        "iteration",
        "u_std_auroc",
        "u_std_auprc",
        "u_ensemble_auroc",
        "u_ensemble_auprc",
    }

    missing_scores = required_scores - set(scores.columns)
    missing_draws = required_draws - set(draws.columns)

    if missing_scores:
        raise ValueError(f"Missing score columns: {sorted(missing_scores)}")
    if missing_draws:
        raise ValueError(f"Missing bootstrap columns: {sorted(missing_draws)}")

    results = []
    paired_draw_frames = []

    for scenario in SCENARIOS:
        scenario_scores = scores[
            scores["scenario"] == scenario
        ].copy()

        scenario_draws = draws[
            draws["scenario"] == scenario
        ].copy()

        if len(scenario_scores) != 146400:
            raise ValueError(
                f"{scenario}: expected 146400 score rows, "
                f"found {len(scenario_scores)}."
            )

        if scenario_scores["machineID"].nunique() != 100:
            raise ValueError(
                f"{scenario}: expected 100 machines."
            )

        y = scenario_scores["baseline_error"].to_numpy(dtype=int)

        # Full-test-set point estimates.
        a_auroc, a_auprc = calculate_metrics(
            y, scenario_scores[METHOD_A].to_numpy(dtype=float)
        )
        b_auroc, b_auprc = calculate_metrics(
            y, scenario_scores[METHOD_B].to_numpy(dtype=float)
        )

        point_differences = {
            "auroc": a_auroc - b_auroc,
            "auprc": a_auprc - b_auprc,
        }

        # Each row in draws already uses the same sampled machines for both
        # methods. Subtracting within each row gives a paired bootstrap.
        scenario_draws = scenario_draws.sort_values("iteration").copy()

        scenario_draws["auroc_difference"] = (
            scenario_draws["u_std_auroc"]
            - scenario_draws["u_ensemble_auroc"]
        )
        scenario_draws["auprc_difference"] = (
            scenario_draws["u_std_auprc"]
            - scenario_draws["u_ensemble_auprc"]
        )

        # Verify expected number of paired replicates.
        if len(scenario_draws) != 1000:
            raise ValueError(
                f"{scenario}: expected 1000 bootstrap draws, "
                f"found {len(scenario_draws)}."
            )

        result = {
            "scenario": scenario,
            "rows": len(scenario_scores),
            "errors": int(y.sum()),
            "error_prevalence": float(y.mean()),
            "u_std_auroc_point": a_auroc,
            "u_ensemble_auroc_point": b_auroc,
            "auroc_difference_point": point_differences["auroc"],
            "u_std_auprc_point": a_auprc,
            "u_ensemble_auprc_point": b_auprc,
            "auprc_difference_point": point_differences["auprc"],
        }

        for metric in METRICS:
            diff_column = f"{metric}_difference"
            valid = scenario_draws[diff_column].dropna().to_numpy()

            result[f"{diff_column}_bootstrap_mean"] = (
                float(np.mean(valid)) if len(valid) else np.nan
            )
            result[f"{diff_column}_ci_lower"] = (
                float(np.percentile(valid, 2.5)) if len(valid) else np.nan
            )
            result[f"{diff_column}_ci_upper"] = (
                float(np.percentile(valid, 97.5)) if len(valid) else np.nan
            )
            result[f"{diff_column}_valid_replicates"] = int(len(valid))
            result[f"{diff_column}_invalid_replicates"] = int(
                len(scenario_draws) - len(valid)
            )

            # Descriptive bootstrap proportion, not a formal hypothesis-test p-value.
            result[f"{diff_column}_fraction_positive"] = (
                float(np.mean(valid > 0)) if len(valid) else np.nan
            )

        results.append(result)
        paired_draw_frames.append(scenario_draws)

    summary = pd.DataFrame(results)
    paired_draws = pd.concat(paired_draw_frames, ignore_index=True)

    summary_path = RESULTS_DIR / "drift_paired_comparison.csv"
    draws_path = RESULTS_DIR / "drift_paired_comparison_draws.csv"

    summary.to_csv(summary_path, index=False)
    paired_draws.to_csv(draws_path, index=False)

    print("Paired machine-level bootstrap comparison")
    print("==========================================")
    print("Positive difference means u_std is higher.")
    print("Negative difference means u_ensemble is higher.")
    print("Intervals are percentile 95% paired bootstrap CIs.")
    print("These are not independent-method confidence intervals.\n")

    for _, row in summary.iterrows():
        print(f"\n{row['scenario'].upper()} (errors={int(row['errors'])})")
        print("-" * 58)

        for metric in METRICS:
            diff = row[f"{metric}_difference_point"]
            lower = row[f"{metric}_difference_ci_lower"]
            upper = row[f"{metric}_difference_ci_upper"]
            valid = int(row[f"{metric}_difference_valid_replicates"])
            fraction = row[f"{metric}_difference_fraction_positive"]

            print(
                f"{metric.upper()} difference (u_std - ensemble): "
                f"{diff:+.6f}"
            )
            print(
                f"  95% paired CI: [{lower:+.6f}, {upper:+.6f}]"
            )
            print(
                f"  Valid replicates: {valid}/1000; "
                f"bootstrap fraction > 0: {fraction:.3f}"
            )

            if lower > 0:
                print("  Interpretation: interval is entirely positive.")
            elif upper < 0:
                print("  Interpretation: interval is entirely negative.")
            else:
                print("  Interpretation: interval includes zero.")

    print("\nSaved:")
    print(summary_path)
    print(draws_path)


if __name__ == "__main__":
    main()