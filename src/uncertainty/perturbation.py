
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml
import xgboost as xgb

from sklearn.metrics import (
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.features.build_features import (
    SENSOR_COLUMNS,
    build_features_from_data,
)


# --------------------------------------------------
# Paths and experiment configuration
# --------------------------------------------------

PROCESSED_PATH = Path("data/processed/machine_hourly.csv")
FEATURE_PATH = Path("data/features/baseline_features.csv")

ERRORS_PATH = Path("data/raw/PdM_errors.csv")
MAINTENANCE_PATH = Path("data/raw/PdM_maint.csv")

MODEL_PATH = Path("models/xgboost_baseline.json")
FEATURES_PATH = Path("models/xgboost_features.json")
METRICS_PATH = Path("metrics/baseline_metrics.json")

RESULTS_DIR = Path("results")
PER_SEED_OUTPUT_PATH = RESULTS_DIR / "perturbation_validation_per_seed.csv"
AGGREGATE_OUTPUT_PATH = RESULTS_DIR / "perturbation_validation_seed_summary.csv"

NOISE_STRENGTHS = [0.05, 0.1, 0.2, 0.3]
K = 10
SEEDS = [7, 21, 42]

TARGET = "failure_next_24h"
KEY_COLUMNS = ["machineID", "datetime"]


# --------------------------------------------------
# Load configuration and data
# --------------------------------------------------

def load_params():
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data():
    machine_hourly = pd.read_csv(PROCESSED_PATH)
    errors = pd.read_csv(ERRORS_PATH)
    maintenance = pd.read_csv(MAINTENANCE_PATH)
    baseline_features = pd.read_csv(FEATURE_PATH)

    for df in [
        machine_hourly,
        errors,
        maintenance,
        baseline_features,
    ]:
        df["datetime"] = pd.to_datetime(df["datetime"])

    return (
        machine_hourly,
        errors,
        maintenance,
        baseline_features,
    )


def load_model_artifacts():
    with open(FEATURES_PATH, encoding="utf-8") as f:
        feature_names = json.load(f)

    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    threshold = float(metrics["test"]["threshold"])

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    return model, feature_names, threshold


# --------------------------------------------------
# Feature building and alignment
# --------------------------------------------------

def build_validation_features(
    telemetry,
    errors,
    maintenance,
    params,
    validation_start,
    validation_end,
):
    engineered = build_features_from_data(
        machine_hourly=telemetry,
        errors=errors,
        maintenance=maintenance,
        rolling_windows=params["features"]["rolling_windows"],
        error_window_hours=params["features"]["error_window_hours"],
    )

    validation = engineered[
        (engineered["datetime"] >= validation_start)
        & (engineered["datetime"] < validation_end)
    ].copy()

    return validation.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)


def verify_alignment(
    actual,
    expected,
    feature_names,
    compare_features=True,
):
    """
    Always verify row identity and labels.

    compare_features=True:
        Verify all model features match the original.
        Used for unperturbed reconstruction.

    compare_features=False:
        Verify only row identity and labels.
        Used for perturbed reconstruction.
    """

    actual = actual.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    expected = expected.sort_values(
        KEY_COLUMNS
    ).reset_index(drop=True)

    # 1. Row count
    if len(actual) != len(expected):
        raise ValueError(
            f"Row count mismatch: rebuilt={len(actual)}, "
            f"expected={len(expected)}"
        )

    # 2. Machine and timestamp identity
    for column in KEY_COLUMNS:
        if not actual[column].equals(expected[column]):
            raise ValueError(
                f"Row alignment mismatch in {column}"
            )

    # 3. Labels must never change
    actual_labels = actual[TARGET].to_numpy(dtype=int)
    expected_labels = expected[TARGET].to_numpy(dtype=int)

    if not np.array_equal(actual_labels, expected_labels):
        raise ValueError("Ground-truth labels changed!")

    # 4. Compare features only for unperturbed reconstruction
    if compare_features:
        for column in feature_names:
            if column not in actual.columns:
                raise ValueError(
                    f"Missing rebuilt column: {column}"
                )

            if column not in expected.columns:
                raise ValueError(
                    f"Missing expected column: {column}"
                )

            a = actual[column].to_numpy(dtype=float)
            b = expected[column].to_numpy(dtype=float)

            if not np.allclose(
                a,
                b,
                rtol=1e-8,
                atol=1e-10,
                equal_nan=True,
            ):
                max_difference = np.nanmax(
                    np.abs(a - b)
                )

                raise ValueError(
                    f"Feature mismatch in {column}. "
                    f"Maximum absolute difference: {max_difference}"
                )


def verify_non_sensor_features(
    perturbed,
    expected,
    feature_names,
):
    """
    Ensure that perturbations affect only sensor-derived features.

    Error counts, maintenance features, machine metadata
    and other non-sensor features must remain unchanged.
    """

    sensor_derived_columns = set(SENSOR_COLUMNS)

    for sensor in SENSOR_COLUMNS:
        for column in feature_names:
            if column.startswith(f"{sensor}_"):
                sensor_derived_columns.add(column)

    unchanged_columns = [
        column
        for column in feature_names
        if column not in sensor_derived_columns
    ]

    for column in unchanged_columns:
        actual_values = perturbed[column].to_numpy(dtype=float)
        expected_values = expected[column].to_numpy(dtype=float)

        if not np.allclose(
            actual_values,
            expected_values,
            rtol=1e-8,
            atol=1e-10,
            equal_nan=True,
        ):
            raise ValueError(
                f"Unexpected change in non-sensor feature: {column}"
            )


# --------------------------------------------------
# Perturb raw sensor readings
# --------------------------------------------------

def perturb_sensors(
    telemetry,
    sensor_stds,
    strength,
    rng,
):
    noisy = telemetry.copy()

    noise = rng.normal(
        loc=0.0,
        scale=(
            strength
            * sensor_stds[SENSOR_COLUMNS].to_numpy()
        ),
        size=(len(noisy), len(SENSOR_COLUMNS)),
    )

    noisy.loc[:, SENSOR_COLUMNS] = (
        noisy[SENSOR_COLUMNS].to_numpy() + noise
    )

    return noisy


# --------------------------------------------------
# Uncertainty calculations
# --------------------------------------------------

def calculate_vote_entropy(vote_fraction):
    """
    Normalized entropy of binary prediction votes.

    0 = unanimous predictions
    1 = equally split predictions
    """

    vote_fraction = np.asarray(
        vote_fraction,
        dtype=float,
    )

    entropy = np.zeros_like(vote_fraction)

    # Avoid log(0); unanimous votes have exactly zero entropy.
    mask = (
        (vote_fraction > 0)
        & (vote_fraction < 1)
    )

    p = vote_fraction[mask]

    entropy[mask] = -(
        p * np.log(p)
        + (1 - p) * np.log(1 - p)
    ) / np.log(2)

    return entropy


def evaluate_error_detection(errors, uncertainty):
    """
    Evaluate how well uncertainty ranks incorrect predictions.

    Incorrect predictions are the positive class.
    """

    if len(np.unique(errors)) < 2:
        return np.nan, np.nan

    auroc = roc_auc_score(
        errors,
        uncertainty,
    )

    auprc = average_precision_score(
        errors,
        uncertainty,
    )

    return float(auroc), float(auprc)



# --------------------------------------------------
# Main validation experiment: multiple random seeds
# --------------------------------------------------

def main():
    params = load_params()

    (
        machine_hourly,
        errors,
        maintenance,
        baseline_features,
    ) = load_data()

    model, feature_names, threshold = load_model_artifacts()

    train_end = pd.Timestamp(params["split"]["train_end"])
    validation_end = pd.Timestamp(params["split"]["validation_end"])
    validation_start = train_end

    # 48-hour rolling window = current observation + previous 47.
    context_start = validation_start - pd.Timedelta(hours=47)

    print("Multi-seed validation perturbation experiment")
    print("---------------------------------------------")
    print("Validation start:", validation_start)
    print("Validation end:  ", validation_end)
    print("Threshold:       ", threshold)
    print("K:               ", K)
    print("Seeds:           ", SEEDS)
    print("Noise strengths: ", NOISE_STRENGTHS)

    # Compute sensor standard deviations from training data only.
    training_telemetry = machine_hourly[
        machine_hourly["datetime"] < train_end
    ]
    sensor_stds = training_telemetry[SENSOR_COLUMNS].std(ddof=0)

    print("\nTraining sensor standard deviations:")
    print(sensor_stds)

    if (sensor_stds <= 0).any() or not np.isfinite(sensor_stds).all():
        raise ValueError("Invalid training sensor standard deviation.")

    # Include the historical context needed for rolling features.
    telemetry_context = machine_hourly[
        (machine_hourly["datetime"] >= context_start)
        & (machine_hourly["datetime"] < validation_end)
    ].copy()

    expected = baseline_features[
        (baseline_features["datetime"] >= validation_start)
        & (baseline_features["datetime"] < validation_end)
    ].copy()
    expected = expected.sort_values(KEY_COLUMNS).reset_index(drop=True)

    print("\nRebuilding unperturbed validation features...")
    original_rebuilt = build_validation_features(
        telemetry_context,
        errors,
        maintenance,
        params,
        validation_start,
        validation_end,
    )

    # Critical integrity check: reconstructed baseline must match exactly.
    verify_alignment(
        actual=original_rebuilt,
        expected=expected,
        feature_names=feature_names,
        compare_features=True,
    )
    print("SUCCESS: Rebuilt validation features match the original.")

    X_original = original_rebuilt[feature_names]
    y_validation = original_rebuilt[TARGET].astype(int).to_numpy()

    original_probabilities = model.predict_proba(X_original)[:, 1]
    original_predictions = (
        original_probabilities >= threshold
    ).astype(int)

    original_f1 = f1_score(
        y_validation,
        original_predictions,
        zero_division=0,
    )
    baseline_errors = (
        original_predictions != y_validation
    ).astype(int)

    print("\nOriginal validation results:")
    print("Rows:", len(original_rebuilt))
    print("F1:", f"{original_f1:.6f}")
    print("Positive labels:", int(y_validation.sum()))
    print("Incorrect predictions:", int(baseline_errors.sum()))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # One row per (seed, noise strength).
    per_seed_results = []

    # Keep the validation target and original model predictions fixed.
    # Only the random sensor perturbations change between seeds.
    for seed in SEEDS:
        print(f"\n{'#' * 65}")
        print(f"RANDOM SEED: {seed}")
        print(f"{'#' * 65}")

        for strength in NOISE_STRENGTHS:
            print(f"\n{'=' * 55}")
            print(f"Seed: {seed} | Noise strength: {strength}")
            print(f"{'=' * 55}")

            # Reset independently for each (seed, strength) pair.
            # Within a seed, the same standardized random draws are used
            # across strengths, scaled by the chosen strength.
            rng = np.random.default_rng(seed)

            f1_scores = []
            mean_probability_changes = []
            mean_signed_probability_changes = []
            prediction_flip_rates = []

            probability_runs = []
            prediction_runs = []

            for run in range(K):
                print(f"\nRun {run + 1}/{K}")

                noisy_telemetry = perturb_sensors(
                    telemetry=telemetry_context,
                    sensor_stds=sensor_stds,
                    strength=strength,
                    rng=rng,
                )

                perturbed_features = build_validation_features(
                    noisy_telemetry,
                    errors,
                    maintenance,
                    params,
                    validation_start,
                    validation_end,
                )

                # Row identity and labels must remain unchanged.
                verify_alignment(
                    actual=perturbed_features,
                    expected=expected,
                    feature_names=feature_names,
                    compare_features=False,
                )

                # Error, maintenance, and metadata features must not change.
                verify_non_sensor_features(
                    perturbed=perturbed_features,
                    expected=expected,
                    feature_names=feature_names,
                )

                # Confirm that the raw sensor values really changed.
                sensor_changes = np.mean(
                    np.abs(
                        perturbed_features[SENSOR_COLUMNS].to_numpy()
                        - expected[SENSOR_COLUMNS].to_numpy()
                    ),
                    axis=0,
                )

                if not np.any(sensor_changes > 0):
                    raise ValueError(
                        "Sensor perturbation produced no changes."
                    )

                if run == 0:
                    print("Mean absolute sensor changes:")
                    for sensor, change in zip(
                        SENSOR_COLUMNS, sensor_changes
                    ):
                        print(f"  {sensor}: {change:.6f}")

                X_perturbed = perturbed_features[feature_names]
                probabilities = model.predict_proba(X_perturbed)[:, 1]
                predictions = (
                    probabilities >= threshold
                ).astype(int)

                perturbed_f1 = f1_score(
                    y_validation,
                    predictions,
                    zero_division=0,
                )

                mean_abs_change = np.mean(
                    np.abs(probabilities - original_probabilities)
                )
                mean_signed_change = np.mean(
                    probabilities - original_probabilities
                )
                flip_rate = np.mean(
                    predictions != original_predictions
                )

                probability_runs.append(probabilities.copy())
                prediction_runs.append(predictions.copy())

                f1_scores.append(perturbed_f1)
                mean_probability_changes.append(mean_abs_change)
                mean_signed_probability_changes.append(
                    mean_signed_change
                )
                prediction_flip_rates.append(flip_rate)

                print(
                    f"F1={perturbed_f1:.6f} | "
                    f"Mean |delta p|={mean_abs_change:.8f} | "
                    f"Flip rate={flip_rate:.6%}"
                )

            # Matrices have shape (K, number of validation observations).
            probability_matrix = np.stack(probability_runs, axis=0)
            prediction_matrix = np.stack(prediction_runs, axis=0)

            vote_fraction = prediction_matrix.mean(axis=0)
            u_pert = calculate_vote_entropy(vote_fraction)
            u_std = probability_matrix.std(axis=0, ddof=0)

            # Error-detection target is fixed baseline error:
            # 1 means the original, unperturbed model was incorrect.
            pert_auroc, pert_auprc = evaluate_error_detection(
                baseline_errors,
                u_pert,
            )
            std_auroc, std_auprc = evaluate_error_detection(
                baseline_errors,
                u_std,
            )

            print("\nUncertainty evaluation:")
            print("Original baseline errors:", int(baseline_errors.sum()))
            print(
                "Observations with nonzero vote entropy:",
                int((u_pert > 0).sum()),
            )
            print("u_pert AUROC:", f"{pert_auroc:.6f}")
            print("u_pert AUPRC:", f"{pert_auprc:.6f}")
            print("u_std AUROC:", f"{std_auroc:.6f}")
            print("u_std AUPRC:", f"{std_auprc:.6f}")

            # Save per-observation scores separately for every seed/strength.
            score_output = pd.DataFrame({
                "machine_id": original_rebuilt["machineID"].to_numpy(),
                "timestamp": original_rebuilt["datetime"].to_numpy(),
                "label": y_validation,
                "baseline_prob": original_probabilities,
                "baseline_pred": original_predictions,
                "baseline_error": baseline_errors,
                "seed": seed,
                "K": K,
                "noise_strength": strength,
                "u_pert": u_pert,
                "u_std": u_std,
                "vote_fraction": vote_fraction,
            })

            strength_label = f"{strength:g}"
            score_path = (
                RESULTS_DIR
                / f"perturbation_validation_scores_s{strength_label}_seed{seed}.csv"
            )
            score_output.to_csv(score_path, index=False)
            print("\nSaved uncertainty scores:", score_path)

            result = {
                "seed": seed,
                "noise_strength": strength,
                "K": K,
                "original_f1": float(original_f1),
                "mean_perturbed_f1": float(np.mean(f1_scores)),
                "std_perturbed_f1": float(np.std(f1_scores, ddof=0)),
                "min_perturbed_f1": float(np.min(f1_scores)),
                "max_perturbed_f1": float(np.max(f1_scores)),
                "mean_absolute_probability_change": float(
                    np.mean(mean_probability_changes)
                ),
                "mean_signed_probability_change": float(
                    np.mean(mean_signed_probability_changes)
                ),
                "mean_prediction_flip_rate": float(
                    np.mean(prediction_flip_rates)
                ),
                "baseline_errors": int(baseline_errors.sum()),
                "observations_with_nonzero_vote_entropy": int(
                    (u_pert > 0).sum()
                ),
                "mean_u_pert": float(u_pert.mean()),
                "mean_u_std": float(u_std.mean()),
                "u_pert_auroc": float(pert_auroc),
                "u_pert_auprc": float(pert_auprc),
                "u_std_auroc": float(std_auroc),
                "u_std_auprc": float(std_auprc),
            }
            per_seed_results.append(result)

    # --------------------------------------------------
    # Save per-seed results and aggregate across seeds
    # --------------------------------------------------

    per_seed_df = pd.DataFrame(per_seed_results)
    per_seed_path = RESULTS_DIR / "perturbation_validation_per_seed.csv"
    per_seed_df.to_csv(per_seed_path, index=False)

    metric_columns = [
        "mean_perturbed_f1",
        "std_perturbed_f1",
        "mean_absolute_probability_change",
        "mean_signed_probability_change",
        "mean_prediction_flip_rate",
        "observations_with_nonzero_vote_entropy",
        "mean_u_pert",
        "mean_u_std",
        "u_pert_auroc",
        "u_pert_auprc",
        "u_std_auroc",
        "u_std_auprc",
    ]

    aggregate_df = (
        per_seed_df
        .groupby("noise_strength")[metric_columns]
        .agg(["mean", "std"])
    )
    aggregate_df.columns = [
        f"{metric}_{stat}"
        for metric, stat in aggregate_df.columns
    ]
    aggregate_df = aggregate_df.reset_index()
    aggregate_df.insert(1, "num_seeds", len(SEEDS))
    aggregate_df.insert(2, "K", K)

    aggregate_path = RESULTS_DIR / "perturbation_validation_seed_summary.csv"
    aggregate_df.to_csv(aggregate_path, index=False)

    print("\n" + "=" * 75)
    print("PER-SEED RESULTS")
    print("=" * 75)
    print(per_seed_df.to_string(index=False))

    print("\n" + "=" * 75)
    print("AGGREGATED RESULTS: MEAN AND STANDARD DEVIATION ACROSS SEEDS")
    print("=" * 75)
    print(aggregate_df.to_string(index=False))

    print("\nSaved per-seed results:", per_seed_path)
    print("Saved aggregated summary:", aggregate_path)


if __name__ == "__main__":
    main()