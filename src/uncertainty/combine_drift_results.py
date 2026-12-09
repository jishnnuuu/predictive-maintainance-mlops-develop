"""
Join synthetic sensor-distribution divergence with predictive-maintenance
performance and uncertainty-detection metrics.

Run from the project root:
    python -m src.uncertainty.combine_drift_results

Inputs:
    results/distribution_shift/sensor_distribution_divergence.csv
    results/drift_summary.csv

Outputs:
    results/distribution_shift/combined_drift_distribution_uncertainty.csv
    results/distribution_shift/combined_drift_auroc.png
    results/distribution_shift/combined_drift_auprc.png
    results/distribution_shift/combined_drift_performance.png
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


SCENARIOS = ["normal", "mean_shift", "variance_shift", "combined_shift"]


def find_project_root() -> Path:
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[2],
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parents[1],
    ]
    required = [
        Path("results/distribution_shift/sensor_distribution_divergence.csv"),
        Path("results/drift_summary.csv"),
    ]
    for root in candidates:
        if all((root / item).is_file() for item in required):
            return root
    raise FileNotFoundError(
        "Could not find both input CSVs. Run from the project root and verify "
        "that results/distribution_shift/sensor_distribution_divergence.csv "
        "and results/drift_summary.csv exist."
    )


def save_metric_plot(df: pd.DataFrame, columns, labels, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = range(len(df))
    width = 0.8 / len(columns)
    for i, (column, label) in enumerate(zip(columns, labels)):
        offsets = [v - 0.4 + width / 2 + i * width for v in x]
        ax.bar(offsets, df[column], width=width, label=label)
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["scenario"].str.replace("_", " ").str.title())
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    root = find_project_root()
    divergence_path = (
        root / "results/distribution_shift/sensor_distribution_divergence.csv"
    )
    performance_path = root / "results/drift_summary.csv"
    output_dir = root / "results/distribution_shift"
    output_dir.mkdir(parents=True, exist_ok=True)

    divergence = pd.read_csv(divergence_path)
    performance = pd.read_csv(performance_path)

    required_divergence = {
        "experiment",
        "scenario",
        "sensor",
        "KL_original_to_modified_nats",
        "JSD_bits",
    }
    required_performance = {
        "scenario", "errors", "error_rate", "f1",
        "u_entropy_auroc", "u_entropy_auprc",
        "u_pert_auroc", "u_pert_auprc",
        "u_std_auroc", "u_std_auprc",
        "u_ensemble_auroc", "u_ensemble_auprc",
    }

    missing_div = required_divergence - set(divergence.columns)
    missing_perf = required_performance - set(performance.columns)
    if missing_div:
        raise KeyError(f"Divergence CSV is missing columns: {sorted(missing_div)}")
    if missing_perf:
        raise KeyError(f"Drift summary CSV is missing columns: {sorted(missing_perf)}")

    # KL/JSD are scenario-level measures; use the vibration row because the
    # synthetic drift experiment intentionally modifies vibration only.
    vibration = divergence[
        (divergence["experiment"] == "synthetic_drift")
        & (divergence["sensor"] == "vibration")
    ][[
        "scenario",
        "KL_original_to_modified_nats",
        "JSD_bits",
    ]].copy()

    if vibration["scenario"].duplicated().any():
        raise ValueError("More than one vibration divergence row found per scenario.")

    performance = performance[performance["scenario"].isin(SCENARIOS)].copy()
    if performance["scenario"].duplicated().any():
        raise ValueError("More than one performance summary row found per scenario.")

    combined = performance.merge(
        vibration,
        on="scenario",
        how="left",
        validate="one_to_one",
    )

    combined["scenario"] = pd.Categorical(
        combined["scenario"], categories=SCENARIOS, ordered=True
    )
    combined = combined.sort_values("scenario").reset_index(drop=True)

    if combined["KL_original_to_modified_nats"].isna().any():
        missing = combined.loc[
            combined["KL_original_to_modified_nats"].isna(), "scenario"
        ].astype(str).tolist()
        raise ValueError(f"Missing vibration divergence for scenarios: {missing}")

    output_path = output_dir / "combined_drift_distribution_uncertainty.csv"
    combined.to_csv(output_path, index=False)

    save_metric_plot(
        combined,
        ["u_entropy_auroc", "u_pert_auroc", "u_std_auroc", "u_ensemble_auroc"],
        ["Predictive entropy", "Perturbation vote entropy",
         "Probability standard deviation", "Ensemble disagreement"],
        "AUROC",
        "Error-detection AUROC under synthetic vibration drift",
        output_dir / "combined_drift_auroc.png",
    )
    save_metric_plot(
        combined,
        ["u_entropy_auprc", "u_pert_auprc", "u_std_auprc", "u_ensemble_auprc"],
        ["Predictive entropy", "Perturbation vote entropy",
         "Probability standard deviation", "Ensemble disagreement"],
        "AUPRC",
        "Error-detection AUPRC under synthetic vibration drift",
        output_dir / "combined_drift_auprc.png",
    )
    save_metric_plot(
        combined,
        ["errors"],
        ["Incorrect baseline predictions"],
        "Number of errors",
        "Baseline errors under synthetic vibration drift",
        output_dir / "combined_drift_performance.png",
    )

    display_columns = [
        "scenario",
        "KL_original_to_modified_nats",
        "JSD_bits",
        "errors",
        "error_rate",
        "f1",
        "u_entropy_auroc",
        "u_pert_auroc",
        "u_std_auroc",
        "u_ensemble_auroc",
    ]
    print("\\nCombined drift results:")
    print(combined[display_columns].to_string(index=False))
    print(f"\\nSaved combined CSV: {output_path}")
    print(f"Saved plots in: {output_dir}")


if __name__ == "__main__":
    main()
