
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

RESULTS_DIR = Path("results")
NOISE_STRENGTH = 0.2
SEEDS = [7, 21, 42]
N_BOOTSTRAPS = 1000
BOOTSTRAP_SEED = 2026
CONFIDENCE_LEVEL = 0.95

MACHINE_COLUMN = "machine_id"
ERROR_COLUMN = "baseline_error"
UNCERTAINTY_COLUMNS = ["u_pert", "u_std"]


def load_seed_scores(seed):
    path = RESULTS_DIR / (
        f"perturbation_validation_scores_s"
        f"{NOISE_STRENGTH}_seed{seed}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    required = [
        MACHINE_COLUMN, "timestamp",
        ERROR_COLUMN, *UNCERTAINTY_COLUMNS
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError(f"Missing values in {path}")

    df[MACHINE_COLUMN] = df[MACHINE_COLUMN].astype(str)
    df[ERROR_COLUMN] = df[ERROR_COLUMN].astype(int)

    if not set(df[ERROR_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("baseline_error must contain only 0 and 1")

    for column in UNCERTAINTY_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Non-finite values in {column}")

    return df


def validate_seed_consistency(seed_frames):
    reference = seed_frames[SEEDS[0]].sort_values(
        [MACHINE_COLUMN, "timestamp"]
    ).reset_index(drop=True)

    for seed in SEEDS[1:]:
        current = seed_frames[seed].sort_values(
            [MACHINE_COLUMN, "timestamp"]
        ).reset_index(drop=True)

        if len(current) != len(reference):
            raise ValueError(f"Row count mismatch for seed {seed}")

        for column in [MACHINE_COLUMN, "timestamp", ERROR_COLUMN]:
            if not current[column].equals(reference[column]):
                raise ValueError(
                    f"Validation alignment mismatch: {column}, seed {seed}"
                )


def metric_pair(y, scores):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    return (
        roc_auc_score(y, scores),
        average_precision_score(y, scores),
    )


def bootstrap_one_seed(df, rng):
    machine_groups = [
        group.index.to_numpy()
        for _, group in df.groupby(MACHINE_COLUMN, sort=True)
    ]

    n_machines = len(machine_groups)
    if n_machines < 2:
        raise ValueError("Need at least two machines")

    sampled_positions = rng.integers(
        0, n_machines, size=n_machines
    )

    sampled_indices = np.concatenate([
        machine_groups[position]
        for position in sampled_positions
    ])

    sample = df.loc[sampled_indices]
    y = sample[ERROR_COLUMN].to_numpy(dtype=int)

    results = {}
    for column in UNCERTAINTY_COLUMNS:
        auroc, auprc = metric_pair(
            y, sample[column].to_numpy(dtype=float)
        )
        results[f"{column}_auroc"] = auroc
        results[f"{column}_auprc"] = auprc

    return results


def hierarchical_bootstrap(seed_frames):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []

    metric_names = [
        f"{column}_{metric}"
        for column in UNCERTAINTY_COLUMNS
        for metric in ["auroc", "auprc"]
    ]

    for iteration in range(N_BOOTSTRAPS):
        sampled_seeds = rng.choice(
            SEEDS, size=len(SEEDS), replace=True
        )

        replicate = {name: [] for name in metric_names}

        for seed in sampled_seeds:
            metrics = bootstrap_one_seed(seed_frames[int(seed)], rng)

            for name, value in metrics.items():
                if np.isfinite(value):
                    replicate[name].append(value)

        row = {"bootstrap_iteration": iteration}

        for name, values in replicate.items():
            row[name] = (
                float(np.mean(values)) if values else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def percentile_interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    alpha = 1 - CONFIDENCE_LEVEL
    return (
        float(np.quantile(values, alpha / 2)),
        float(np.quantile(values, 1 - alpha / 2)),
    )


def main():
    print("Machine-level hierarchical bootstrap")
    print("Noise strength:", NOISE_STRENGTH)
    print("Seeds:", SEEDS)
    print("Bootstrap iterations:", N_BOOTSTRAPS)

    seed_frames = {
        seed: load_seed_scores(seed)
        for seed in SEEDS
    }

    validate_seed_consistency(seed_frames)

    reference = seed_frames[SEEDS[0]]
    prevalence = reference[ERROR_COLUMN].mean()

    print("\nValidation rows:", len(reference))
    print("Machines:", reference[MACHINE_COLUMN].nunique())
    print("Baseline errors:", int(reference[ERROR_COLUMN].sum()))
    print("Error prevalence:", f"{prevalence:.8%}")

    # Full-data metrics for each seed
    per_seed_rows = []

    for seed, df in seed_frames.items():
        y = df[ERROR_COLUMN].to_numpy(dtype=int)
        row = {"seed": seed}

        for column in UNCERTAINTY_COLUMNS:
            auroc, auprc = metric_pair(
                y, df[column].to_numpy(dtype=float)
            )
            row[f"{column}_auroc"] = auroc
            row[f"{column}_auprc"] = auprc

        per_seed_rows.append(row)

    per_seed_df = pd.DataFrame(per_seed_rows)
    print("\nFull-data metrics by seed:")
    print(per_seed_df.to_string(index=False))

    point_estimates = {
        column: per_seed_df[column].mean()
        for column in per_seed_df.columns
        if column != "seed"
    }

    print("\nRunning hierarchical bootstrap...")
    bootstrap_df = hierarchical_bootstrap(seed_frames)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    bootstrap_path = (
        RESULTS_DIR / f"uncertainty_bootstrap_draws_s{NOISE_STRENGTH}.csv"
    )
    bootstrap_df.to_csv(bootstrap_path, index=False)

    summary_rows = []

    for name, estimate in point_estimates.items():
        lower, upper = percentile_interval(bootstrap_df[name])

        summary_rows.append({
            "metric": name,
            "point_estimate_mean_across_seeds": estimate,
            "ci_lower": lower,
            "ci_upper": upper,
            "confidence_level": CONFIDENCE_LEVEL,
            "valid_replicates": int(bootstrap_df[name].notna().sum()),
            "total_replicates": N_BOOTSTRAPS,
        })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = (
        RESULTS_DIR / f"uncertainty_bootstrap_summary_s{NOISE_STRENGTH}.csv"
    )
    per_seed_path = (
        RESULTS_DIR / f"uncertainty_bootstrap_per_seed_s{NOISE_STRENGTH}.csv"
    )

    summary_df.to_csv(summary_path, index=False)
    per_seed_df.to_csv(per_seed_path, index=False)

    print("\n95% machine-level hierarchical bootstrap intervals")
    print(summary_df.to_string(index=False))

    print("\nRandom-ranking AUPRC baseline:", f"{prevalence:.8f}")

    print("\nSaved:")
    print(summary_path)
    print(per_seed_path)
    print(bootstrap_path)


if __name__ == "__main__":
    main()
