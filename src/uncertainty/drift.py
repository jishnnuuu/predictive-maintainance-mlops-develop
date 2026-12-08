
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import f1_score

from src.features.build_features import SENSOR_COLUMNS

from src.uncertainty.perturbation import (
    load_params,
    load_data,
    load_model_artifacts,
    build_validation_features,
    verify_alignment,
    verify_non_sensor_features,
    perturb_sensors,
    calculate_vote_entropy,
    evaluate_error_detection,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("results")
ENSEMBLE_DIR = Path("models/xgb_ensemble")

TARGET = "failure_next_24h"
MACHINE_COLUMN = "machineID"
TIME_COLUMN = "datetime"

# Expected original test-set dimensions
EXPECTED_TEST_ROWS = 146400
EXPECTED_MACHINES = 100
EXPECTED_TEST_END = pd.Timestamp("2015-12-31 23:00:00")

DRIFT_SENSOR = "vibration"

# Selected using validation experiments.
PERTURBATION_STRENGTH = 0.20
K = 10
RANDOM_SEED = 42

SCENARIOS = [
    "normal",
    "mean_shift",
    "variance_shift",
    "combined_shift",
]


# --------------------------------------------------
# Drift transformations
# --------------------------------------------------

def mean_shift(raw, column, delta):
    drifted = raw.copy()
    drifted[column] = drifted[column] + delta
    return drifted


def variance_shift(raw, column, alpha, mu):
    drifted = raw.copy()
    drifted[column] = mu + alpha * (drifted[column] - mu)
    return drifted


def apply_drift(
    raw,
    scenario,
    sensor_mean,
    sensor_std,
):
    if scenario == "normal":
        return raw.copy()

    if scenario == "mean_shift":
        return mean_shift(
            raw,
            DRIFT_SENSOR,
            delta=0.5 * sensor_std,
        )

    if scenario == "variance_shift":
        return variance_shift(
            raw,
            DRIFT_SENSOR,
            alpha=1.5,
            mu=sensor_mean,
        )

    if scenario == "combined_shift":
        shifted = mean_shift(
            raw,
            DRIFT_SENSOR,
            delta=0.5 * sensor_std,
        )
        return variance_shift(
            shifted,
            DRIFT_SENSOR,
            alpha=1.5,
            mu=sensor_mean,
        )

    raise ValueError(f"Unknown drift scenario: {scenario}")


# --------------------------------------------------
# Load ensemble
# --------------------------------------------------

def load_ensemble():
    models = []

    for i in range(1, 6):
        path = ENSEMBLE_DIR / f"ensemble_{i}.json"

        model = xgb.XGBClassifier()
        model.load_model(path)

        models.append(model)

    return models


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    params = load_params()

    (
        machine_hourly,
        errors,
        maintenance,
        baseline_features,
    ) = load_data()

    model, feature_names, threshold = load_model_artifacts()
    ensemble_models = load_ensemble()

    train_end = pd.Timestamp(params["split"]["train_end"])
    
    test_start = pd.Timestamp(params["split"]["validation_end"])
    test_end = pd.Timestamp("2016-01-01 00:00:00")
    
    

    # 48-hour rolling features need 47 hours of prior context.
    context_start = test_start - pd.Timedelta(hours=47)

    print("Sensor drift experiment")
    print("=======================")
    print("Test start:", test_start)
    print("Test end:  ", test_end)
    print("Threshold: ", threshold)
    print("Drift sensor:", DRIFT_SENSOR)
    print("Perturbation strength:", PERTURBATION_STRENGTH)
    print("K:", K)

    # --------------------------------------------------
    # Training-only sensor statistics
    # --------------------------------------------------

    training_telemetry = machine_hourly[
        machine_hourly[TIME_COLUMN] < train_end
    ]

    sensor_means = training_telemetry[SENSOR_COLUMNS].mean()
    sensor_stds = training_telemetry[SENSOR_COLUMNS].std(ddof=0)

    sensor_mean = float(sensor_means[DRIFT_SENSOR])
    sensor_std = float(sensor_stds[DRIFT_SENSOR])

    print("\nTraining sensor statistics:")
    print("Vibration mean:", sensor_mean)
    print("Vibration std: ", sensor_std)

    if not np.isfinite(sensor_mean) or not np.isfinite(sensor_std):
        raise ValueError("Invalid training sensor statistics.")

    if sensor_std <= 0:
        raise ValueError("Vibration standard deviation must be positive.")

    print(
        "\nConfigured drift magnitudes:"
        f"\nMean shift: +{0.5 * sensor_std:.6f}"
        "\nVariance multiplier: 1.5"
    )

    # --------------------------------------------------
    # Raw test telemetry and expected original features
    # --------------------------------------------------

    telemetry_context = machine_hourly[
        (machine_hourly[TIME_COLUMN] >= context_start)
        & (machine_hourly[TIME_COLUMN] < test_end)
    ].copy()

    expected = baseline_features[
        (baseline_features[TIME_COLUMN] >= test_start)
        & (baseline_features[TIME_COLUMN] < test_end)
    ].copy()

    expected = expected.sort_values(
        [MACHINE_COLUMN, TIME_COLUMN]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Rebuild normal test features first
    # --------------------------------------------------

    print("\nRebuilding normal test features...")

    normal_features = build_validation_features(
        telemetry_context,
        errors,
        maintenance,
        params,
        test_start,
        test_end,
    )

    verify_alignment(
        actual=normal_features,
        expected=expected,
        feature_names=feature_names,
        compare_features=True,
    )

    print("SUCCESS: Normal test features match saved features.")

    # --------------------------------------------------
    # Evaluate each drift scenario
    # --------------------------------------------------

    summary_rows = []
    all_score_frames = []

    for scenario in SCENARIOS:

        print("\n" + "=" * 60)
        print("Scenario:", scenario)
        print("=" * 60)

        # Apply drift to raw telemetry.
        drifted_telemetry = apply_drift(
            telemetry_context,
            scenario,
            sensor_mean,
            sensor_std,
        )

        # Rebuild all engineered features.
        if scenario == "normal":
            scenario_features = normal_features.copy()
        else:
            scenario_features = build_validation_features(
                drifted_telemetry,
                errors,
                maintenance,
                params,
                test_start,
                test_end,
            )

            verify_alignment(
                actual=scenario_features,
                expected=expected,
                feature_names=feature_names,
                compare_features=False,
            )

            verify_non_sensor_features(
                perturbed=scenario_features,
                expected=expected,
                feature_names=feature_names,
            )

        scenario_features = scenario_features.sort_values(
            [MACHINE_COLUMN, TIME_COLUMN]
        ).reset_index(drop=True)

        X = scenario_features[feature_names]
        y = scenario_features[TARGET].astype(int).to_numpy()

        # --------------------------------------------------
        # Original model predictions and scenario errors
        # --------------------------------------------------

        original_prob = model.predict_proba(X)[:, 1]
        original_pred = (original_prob >= threshold).astype(int)

        scenario_errors = (original_pred != y).astype(int)

        scenario_f1 = f1_score(
            y,
            original_pred,
            zero_division=0,
        )

        # Plain entropy.
        eps = 1e-12
        p = np.clip(original_prob, eps, 1 - eps)

        u_entropy = -(
            p * np.log(p)
            + (1 - p) * np.log(1 - p)
        ) / np.log(2)

        # --------------------------------------------------
        # Ensemble disagreement
        # --------------------------------------------------

        ensemble_probabilities = np.vstack([
            ensemble_model.predict_proba(X)[:, 1]
            for ensemble_model in ensemble_models
        ])

        u_ensemble = ensemble_probabilities.std(
            axis=0,
            ddof=0,
        )

        # --------------------------------------------------
        # Perturbation uncertainty on top of drift
        # --------------------------------------------------

        probability_runs = []
        prediction_runs = []

        rng = np.random.default_rng(RANDOM_SEED)

        for run in range(K):

            noisy_telemetry = perturb_sensors(
                telemetry=drifted_telemetry,
                sensor_stds=sensor_stds,
                strength=PERTURBATION_STRENGTH,
                rng=rng,
            )

            noisy_features = build_validation_features(
                noisy_telemetry,
                errors,
                maintenance,
                params,
                test_start,
                test_end,
            )

            verify_alignment(
                actual=noisy_features,
                expected=expected,
                feature_names=feature_names,
                compare_features=False,
            )

            verify_non_sensor_features(
                perturbed=noisy_features,
                expected=expected,
                feature_names=feature_names,
            )

            noisy_features = noisy_features.sort_values(
                [MACHINE_COLUMN, TIME_COLUMN]
            ).reset_index(drop=True)

            noisy_prob = model.predict_proba(
                noisy_features[feature_names]
            )[:, 1]

            noisy_pred = (
                noisy_prob >= threshold
            ).astype(int)

            probability_runs.append(noisy_prob)
            prediction_runs.append(noisy_pred)

        probability_matrix = np.vstack(probability_runs)
        prediction_matrix = np.vstack(prediction_runs)

        # Standard deviation of probabilities.
        u_std = probability_matrix.std(
            axis=0,
            ddof=0,
        )

        # Entropy of binary prediction votes.
        vote_fraction = prediction_matrix.mean(axis=0)
        u_pert = calculate_vote_entropy(vote_fraction)

        # --------------------------------------------------
        # Error-detection metrics
        # --------------------------------------------------

        uncertainty_scores = {
            "u_entropy": u_entropy,
            "u_pert": u_pert,
            "u_std": u_std,
            "u_ensemble": u_ensemble,
        }

        score_row = {
            "scenario": scenario,
            "rows": len(y),
            "errors": int(scenario_errors.sum()),
            "error_rate": float(scenario_errors.mean()),
            "f1": float(scenario_f1),
        }

        for name, scores in uncertainty_scores.items():

            auroc, auprc = evaluate_error_detection(
                scenario_errors,
                scores,
            )

            score_row[f"{name}_auroc"] = auroc
            score_row[f"{name}_auprc"] = auprc
            score_row[f"{name}_mean"] = float(np.mean(scores))

        summary_rows.append(score_row)

        # --------------------------------------------------
        # Save per-observation scores
        # --------------------------------------------------

        output = scenario_features[
            [MACHINE_COLUMN, TIME_COLUMN, TARGET]
        ].copy()

        output["scenario"] = scenario
        output["baseline_probability"] = original_prob
        output["baseline_prediction"] = original_pred
        output["baseline_error"] = scenario_errors

        for name, scores in uncertainty_scores.items():
            output[name] = scores

        all_score_frames.append(output)

        print("Rows:", len(y))
        print("Errors:", int(scenario_errors.sum()))
        print("Error rate:", f"{scenario_errors.mean():.6%}")
        print("F1:", f"{scenario_f1:.6f}")

        for name in uncertainty_scores:
            print(
                f"{name}: "
                f"AUROC={score_row[f'{name}_auroc']:.6f}, "
                f"AUPRC={score_row[f'{name}_auprc']:.6f}, "
                f"mean={score_row[f'{name}_mean']:.8f}"
            )

    # --------------------------------------------------
    # Save combined results
    # --------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)
    scores_df = pd.concat(all_score_frames, ignore_index=True)

    summary_path = RESULTS_DIR / "drift_summary.csv"
    scores_path = RESULTS_DIR / "drift_test_scores.csv"

    summary_df.to_csv(summary_path, index=False)
    scores_df.to_csv(scores_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL DRIFT SUMMARY")
    print("=" * 60)

    print(
        summary_df[
            [
                "scenario",
                "errors",
                "error_rate",
                "f1",
                "u_entropy_auroc",
                "u_pert_auroc",
                "u_std_auroc",
                "u_ensemble_auroc",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(summary_path)
    print(scores_path)


if __name__ == "__main__":
    main()

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import f1_score

from src.features.build_features import SENSOR_COLUMNS

from src.uncertainty.perturbation import (
    load_params,
    load_data,
    load_model_artifacts,
    build_validation_features,
    verify_alignment,
    verify_non_sensor_features,
    perturb_sensors,
    calculate_vote_entropy,
    evaluate_error_detection,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

RESULTS_DIR = Path("results")
ENSEMBLE_DIR = Path("models/xgb_ensemble")

TARGET = "failure_next_24h"
MACHINE_COLUMN = "machineID"
TIME_COLUMN = "datetime"

DRIFT_SENSOR = "vibration"

# Selected using validation experiments.
PERTURBATION_STRENGTH = 0.20
K = 10
RANDOM_SEED = 42

SCENARIOS = [
    "normal",
    "mean_shift",
    "variance_shift",
    "combined_shift",
]


# --------------------------------------------------
# Drift transformations
# --------------------------------------------------

def mean_shift(raw, column, delta):
    drifted = raw.copy()
    drifted[column] = drifted[column] + delta
    return drifted


def variance_shift(raw, column, alpha, mu):
    drifted = raw.copy()
    drifted[column] = mu + alpha * (drifted[column] - mu)
    return drifted


def apply_drift(
    raw,
    scenario,
    sensor_mean,
    sensor_std,
):
    if scenario == "normal":
        return raw.copy()

    if scenario == "mean_shift":
        return mean_shift(
            raw,
            DRIFT_SENSOR,
            delta=0.5 * sensor_std,
        )

    if scenario == "variance_shift":
        return variance_shift(
            raw,
            DRIFT_SENSOR,
            alpha=1.5,
            mu=sensor_mean,
        )

    if scenario == "combined_shift":
        shifted = mean_shift(
            raw,
            DRIFT_SENSOR,
            delta=0.5 * sensor_std,
        )
        return variance_shift(
            shifted,
            DRIFT_SENSOR,
            alpha=1.5,
            mu=sensor_mean,
        )

    raise ValueError(f"Unknown drift scenario: {scenario}")


# --------------------------------------------------
# Load ensemble
# --------------------------------------------------

def load_ensemble():
    models = []

    for i in range(1, 6):
        path = ENSEMBLE_DIR / f"ensemble_{i}.json"

        model = xgb.XGBClassifier()
        model.load_model(path)

        models.append(model)

    return models


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    params = load_params()

    (
        machine_hourly,
        errors,
        maintenance,
        baseline_features,
    ) = load_data()

    model, feature_names, threshold = load_model_artifacts()
    ensemble_models = load_ensemble()

    train_end = pd.Timestamp(params["split"]["train_end"])
    
    test_start = pd.Timestamp(params["split"]["validation_end"])
    test_end = pd.Timestamp("2016-01-01 00:00:00")
    
    

    # 48-hour rolling features need 47 hours of prior context.
    context_start = test_start - pd.Timedelta(hours=47)

    print("Sensor drift experiment")
    print("=======================")
    print("Test start:", test_start)
    print("Test end:  ", test_end)
    print("Threshold: ", threshold)
    print("Drift sensor:", DRIFT_SENSOR)
    print("Perturbation strength:", PERTURBATION_STRENGTH)
    print("K:", K)

    # --------------------------------------------------
    # Training-only sensor statistics
    # --------------------------------------------------

    training_telemetry = machine_hourly[
        machine_hourly[TIME_COLUMN] < train_end
    ]

    sensor_means = training_telemetry[SENSOR_COLUMNS].mean()
    sensor_stds = training_telemetry[SENSOR_COLUMNS].std(ddof=0)

    sensor_mean = float(sensor_means[DRIFT_SENSOR])
    sensor_std = float(sensor_stds[DRIFT_SENSOR])

    print("\nTraining sensor statistics:")
    print("Vibration mean:", sensor_mean)
    print("Vibration std: ", sensor_std)

    if not np.isfinite(sensor_mean) or not np.isfinite(sensor_std):
        raise ValueError("Invalid training sensor statistics.")

    if sensor_std <= 0:
        raise ValueError("Vibration standard deviation must be positive.")

    print(
        "\nConfigured drift magnitudes:"
        f"\nMean shift: +{0.5 * sensor_std:.6f}"
        "\nVariance multiplier: 1.5"
    )

    # --------------------------------------------------
    # Raw test telemetry and expected original features
    # --------------------------------------------------

    telemetry_context = machine_hourly[
        (machine_hourly[TIME_COLUMN] >= context_start)
        & (machine_hourly[TIME_COLUMN] < test_end)
    ].copy()

    expected = baseline_features[
        (baseline_features[TIME_COLUMN] >= test_start)
        & (baseline_features[TIME_COLUMN] < test_end)
    ].copy()

    expected = expected.sort_values(
        [MACHINE_COLUMN, TIME_COLUMN]
    ).reset_index(drop=True)

    # Guard against accidentally including the 700 Jan 1 rows.
    if len(expected) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TEST_ROWS} original test rows, "
            f"found {len(expected)}."
        )

    if expected[MACHINE_COLUMN].nunique() != EXPECTED_MACHINES:
        raise ValueError(
            f"Expected {EXPECTED_MACHINES} machines in test data, "
            f"found {expected[MACHINE_COLUMN].nunique()}."
        )

    expected_max_time = expected[TIME_COLUMN].max()
    if expected_max_time != pd.Timestamp("2015-12-31 23:00:00"):
        raise ValueError(
            "Unexpected final test timestamp: "
            f"{expected_max_time}. Expected 2015-12-31 23:00:00."
        )

    print("\nVerified original test window:")
    print("Rows:", len(expected))
    print("Machines:", expected[MACHINE_COLUMN].nunique())
    print("Date range:", expected[TIME_COLUMN].min(), "to", expected_max_time)

    # --------------------------------------------------
    # Rebuild normal test features first
    # --------------------------------------------------

    print("\nRebuilding normal test features...")

    normal_features = build_validation_features(
        telemetry_context,
        errors,
        maintenance,
        params,
        test_start,
        test_end,
    )

    verify_alignment(
        actual=normal_features,
        expected=expected,
        feature_names=feature_names,
        compare_features=True,
    )

    if len(normal_features) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Normal reconstruction has {len(normal_features)} rows; "
            f"expected {EXPECTED_TEST_ROWS}."
        )

    print("SUCCESS: Normal test features match saved features.")
    print("Normal reconstruction rows:", len(normal_features))

    # --------------------------------------------------
    # Evaluate each drift scenario
    # --------------------------------------------------

    summary_rows = []
    all_score_frames = []

    for scenario in SCENARIOS:

        print("\n" + "=" * 60)
        print("Scenario:", scenario)
        print("=" * 60)

        # Apply drift to raw telemetry.
        drifted_telemetry = apply_drift(
            telemetry_context,
            scenario,
            sensor_mean,
            sensor_std,
        )

        # Rebuild all engineered features.
        if scenario == "normal":
            scenario_features = normal_features.copy()
        else:
            scenario_features = build_validation_features(
                drifted_telemetry,
                errors,
                maintenance,
                params,
                test_start,
                test_end,
            )

            verify_alignment(
                actual=scenario_features,
                expected=expected,
                feature_names=feature_names,
                compare_features=False,
            )

            verify_non_sensor_features(
                perturbed=scenario_features,
                expected=expected,
                feature_names=feature_names,
            )

        scenario_features = scenario_features.sort_values(
            [MACHINE_COLUMN, TIME_COLUMN]
        ).reset_index(drop=True)

        # Every scenario must score exactly the same test observations.
        expected_keys = expected[[MACHINE_COLUMN, TIME_COLUMN]].reset_index(drop=True)
        actual_keys = scenario_features[[MACHINE_COLUMN, TIME_COLUMN]].reset_index(drop=True)

        if len(scenario_features) != EXPECTED_TEST_ROWS:
            raise ValueError(
                f"Scenario {scenario} has {len(scenario_features)} rows; "
                f"expected {EXPECTED_TEST_ROWS}."
            )

        if not actual_keys.equals(expected_keys):
            raise ValueError(
                f"Machine/timestamp rows differ from the original test set "
                f"for scenario {scenario}."
            )

        X = scenario_features[feature_names]
        y = scenario_features[TARGET].astype(int).to_numpy()

        # --------------------------------------------------
        # Original model predictions and scenario errors
        # --------------------------------------------------

        original_prob = model.predict_proba(X)[:, 1]
        original_pred = (original_prob >= threshold).astype(int)

        scenario_errors = (original_pred != y).astype(int)

        scenario_f1 = f1_score(
            y,
            original_pred,
            zero_division=0,
        )

        # Plain entropy.
        eps = 1e-12
        p = np.clip(original_prob, eps, 1 - eps)

        u_entropy = -(
            p * np.log(p)
            + (1 - p) * np.log(1 - p)
        ) / np.log(2)

        # --------------------------------------------------
        # Ensemble disagreement
        # --------------------------------------------------

        ensemble_probabilities = np.vstack([
            ensemble_model.predict_proba(X)[:, 1]
            for ensemble_model in ensemble_models
        ])

        u_ensemble = ensemble_probabilities.std(
            axis=0,
            ddof=0,
        )

        # --------------------------------------------------
        # Perturbation uncertainty on top of drift
        # --------------------------------------------------

        probability_runs = []
        prediction_runs = []

        rng = np.random.default_rng(RANDOM_SEED)

        for run in range(K):

            noisy_telemetry = perturb_sensors(
                telemetry=drifted_telemetry,
                sensor_stds=sensor_stds,
                strength=PERTURBATION_STRENGTH,
                rng=rng,
            )

            noisy_features = build_validation_features(
                noisy_telemetry,
                errors,
                maintenance,
                params,
                test_start,
                test_end,
            )

            verify_alignment(
                actual=noisy_features,
                expected=expected,
                feature_names=feature_names,
                compare_features=False,
            )

            verify_non_sensor_features(
                perturbed=noisy_features,
                expected=expected,
                feature_names=feature_names,
            )

            noisy_features = noisy_features.sort_values(
                [MACHINE_COLUMN, TIME_COLUMN]
            ).reset_index(drop=True)

            noisy_prob = model.predict_proba(
                noisy_features[feature_names]
            )[:, 1]

            noisy_pred = (
                noisy_prob >= threshold
            ).astype(int)

            probability_runs.append(noisy_prob)
            prediction_runs.append(noisy_pred)

        probability_matrix = np.vstack(probability_runs)
        prediction_matrix = np.vstack(prediction_runs)

        # Standard deviation of probabilities.
        u_std = probability_matrix.std(
            axis=0,
            ddof=0,
        )

        # Entropy of binary prediction votes.
        vote_fraction = prediction_matrix.mean(axis=0)
        u_pert = calculate_vote_entropy(vote_fraction)

        # --------------------------------------------------
        # Error-detection metrics
        # --------------------------------------------------

        uncertainty_scores = {
            "u_entropy": u_entropy,
            "u_pert": u_pert,
            "u_std": u_std,
            "u_ensemble": u_ensemble,
        }

        score_row = {
            "scenario": scenario,
            "rows": len(y),
            "errors": int(scenario_errors.sum()),
            "error_rate": float(scenario_errors.mean()),
            "f1": float(scenario_f1),
        }

        for name, scores in uncertainty_scores.items():

            auroc, auprc = evaluate_error_detection(
                scenario_errors,
                scores,
            )

            score_row[f"{name}_auroc"] = auroc
            score_row[f"{name}_auprc"] = auprc
            score_row[f"{name}_mean"] = float(np.mean(scores))

        summary_rows.append(score_row)

        # --------------------------------------------------
        # Save per-observation scores
        # --------------------------------------------------

        output = scenario_features[
            [MACHINE_COLUMN, TIME_COLUMN, TARGET]
        ].copy()

        output["scenario"] = scenario
        output["baseline_probability"] = original_prob
        output["baseline_prediction"] = original_pred
        output["baseline_error"] = scenario_errors

        for name, scores in uncertainty_scores.items():
            output[name] = scores

        all_score_frames.append(output)

        print("Rows:", len(y))
        print("Errors:", int(scenario_errors.sum()))
        print("Error rate:", f"{scenario_errors.mean():.6%}")
        print("F1:", f"{scenario_f1:.6f}")

        for name in uncertainty_scores:
            print(
                f"{name}: "
                f"AUROC={score_row[f'{name}_auroc']:.6f}, "
                f"AUPRC={score_row[f'{name}_auprc']:.6f}, "
                f"mean={score_row[f'{name}_mean']:.8f}"
            )

    # --------------------------------------------------
    # Save combined results
    # --------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)
    scores_df = pd.concat(all_score_frames, ignore_index=True)

    expected_total_score_rows = EXPECTED_TEST_ROWS * len(SCENARIOS)
    if len(scores_df) != expected_total_score_rows:
        raise ValueError(
            f"Expected {expected_total_score_rows} combined score rows "
            f"({EXPECTED_TEST_ROWS} x {len(SCENARIOS)} scenarios), "
            f"found {len(scores_df)}."
        )

    summary_path = RESULTS_DIR / "drift_summary.csv"
    scores_path = RESULTS_DIR / "drift_test_scores.csv"

    summary_df.to_csv(summary_path, index=False)
    scores_df.to_csv(scores_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL DRIFT SUMMARY")
    print("=" * 60)

    print(
        summary_df[
            [
                "scenario",
                "errors",
                "error_rate",
                "f1",
                "u_entropy_auroc",
                "u_pert_auroc",
                "u_std_auroc",
                "u_ensemble_auroc",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(summary_path)
    print(scores_path)


if __name__ == "__main__":
    main()