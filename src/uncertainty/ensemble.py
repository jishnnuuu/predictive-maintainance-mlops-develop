
from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

FEATURE_PATH = Path("data/features/baseline_features.csv")
FEATURES_PATH = Path("models/xgboost_features.json")
METRICS_PATH = Path("metrics/baseline_metrics.json")

MODEL_DIR = Path("models/xgb_ensemble")
RESULTS_DIR = Path("results")

TARGET = "failure_next_24h"
MACHINE_COLUMN = "machineID"
TIME_COLUMN = "datetime"

N_MODELS = 5
BOOTSTRAP_SEED = 42

# Deliberately varied configurations for ensemble diversity.
MODEL_CONFIGS = [
    {"max_depth": 4, "learning_rate": 0.05},
    {"max_depth": 6, "learning_rate": 0.05},
    {"max_depth": 8, "learning_rate": 0.05},
    {"max_depth": 4, "learning_rate": 0.10},
    {"max_depth": 8, "learning_rate": 0.10},
]


# --------------------------------------------------
# Load artifacts and data
# --------------------------------------------------

def load_artifacts():
    with open(FEATURES_PATH, encoding="utf-8") as f:
        feature_names = json.load(f)

    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)

    # Use the existing baseline decision threshold.
    threshold = float(metrics["test"]["threshold"])

    return feature_names, threshold


def load_data():
    df = pd.read_csv(FEATURE_PATH)

    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN])

    df = df.sort_values(
        [MACHINE_COLUMN, TIME_COLUMN]
    ).reset_index(drop=True)

    return df


def temporal_split(df):
    train = df[
        df[TIME_COLUMN] < "2015-09-01"
    ].copy()

    validation = df[
        (df[TIME_COLUMN] >= "2015-09-01")
        & (df[TIME_COLUMN] < "2015-11-01")
    ].copy()

    return train, validation


# --------------------------------------------------
# Machine-level bootstrap sampling
# --------------------------------------------------


def bootstrap_machines(machine_ids, rng):
    """
    Sample machines with replacement.

    machine_ids: Series containing one machine ID per training row.

    All hourly observations belonging to a selected machine
    are included. If a machine is selected multiple times,
    its rows are duplicated.
    """

    machine_ids = np.asarray(machine_ids)

    machines = np.unique(machine_ids)

    sampled_machines = rng.choice(
        machines,
        size=len(machines),
        replace=True,
    )

    # Map each machine to its row positions.
    machine_indices = {
        machine: np.flatnonzero(machine_ids == machine)
        for machine in machines
    }

    # Include all rows for every sampled machine.
    sampled_indices = np.concatenate([
        machine_indices[machine]
        for machine in sampled_machines
    ])

    return sampled_indices, sampled_machines



# --------------------------------------------------
# Train ensemble
# --------------------------------------------------

def train_ensemble(
    X_train,
    y_train,
    machine_train,
):
    models = []

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for model_id, config in enumerate(MODEL_CONFIGS):

        print("\n" + "=" * 55)
        print(f"Training ensemble model {model_id + 1}/{N_MODELS}")
        print("=" * 55)

        # Separate deterministic RNG for each model.
        rng = np.random.default_rng(
            BOOTSTRAP_SEED + model_id
        )

        # Bootstrap whole machines, not individual rows.
        sampled_indices, sampled_machines = bootstrap_machines(
            machine_train,
            rng,
        )

        X_boot = X_train.iloc[sampled_indices]
        y_boot = y_train.iloc[sampled_indices]

        # Recalculate class imbalance after bootstrapping.
        positives = int(y_boot.sum())
        negatives = len(y_boot) - positives

        if positives == 0:
            raise ValueError(
                f"Model {model_id}: bootstrap sample has no positives."
            )

        scale_pos_weight = negatives / positives

        print("Training rows:", len(X_boot))
        print("Unique sampled machines:", len(np.unique(sampled_machines)))
        print("Positive samples:", positives)
        print("Negative samples:", negatives)
        print("scale_pos_weight:", round(scale_pos_weight, 3))
        print("Configuration:", config)

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="aucpr",
            n_estimators=300,
            max_depth=config["max_depth"],
            learning_rate=config["learning_rate"],
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            random_state=model_id,
            n_jobs=-1,
            verbosity=0,
        )

        model.fit(
            X_boot,
            y_boot,
            verbose=False,
        )

        model_path = MODEL_DIR / f"ensemble_{model_id + 1}.json"
        model.save_model(model_path)

        print("Saved:", model_path)

        models.append(model)

    return models


# --------------------------------------------------
# Error-detection metrics
# --------------------------------------------------

def detection_metrics(errors, uncertainty):
    if len(np.unique(errors)) < 2:
        return {
            "auroc": np.nan,
            "auprc": np.nan,
        }

    return {
        "auroc": float(
            roc_auc_score(errors, uncertainty)
        ),
        "auprc": float(
            average_precision_score(errors, uncertainty)
        ),
    }


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    print("Ensemble disagreement experiment")
    print("--------------------------------")

    feature_names, threshold = load_artifacts()
    df = load_data()

    train_df, validation_df = temporal_split(df)

    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Training machines:", train_df[MACHINE_COLUMN].nunique())
    print("Validation machines:", validation_df[MACHINE_COLUMN].nunique())
    print("Threshold:", threshold)

    # Verify required feature columns.
    missing = [
        col for col in feature_names
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    # Prepare training data.
    X_train = train_df[feature_names]
    y_train = train_df[TARGET].astype(int)
    machine_train = train_df[MACHINE_COLUMN]

    # Prepare validation data.
    X_validation = validation_df[feature_names]
    y_validation = validation_df[TARGET].astype(int).to_numpy()

    # --------------------------------------------------
    # Load original baseline model for error labels
    # --------------------------------------------------

    baseline_model = xgb.XGBClassifier()
    baseline_model.load_model("models/xgboost_baseline.json")

    baseline_prob = baseline_model.predict_proba(
        X_validation
    )[:, 1]

    baseline_pred = (
        baseline_prob >= threshold
    ).astype(int)

    # Important: evaluate whether uncertainty identifies
    # errors made by the ORIGINAL baseline model.
    baseline_errors = (
        baseline_pred != y_validation
    ).astype(int)

    print("\nOriginal baseline validation:")
    print("Rows:", len(validation_df))
    print("Errors:", int(baseline_errors.sum()))
    print(
        "Error prevalence:",
        f"{baseline_errors.mean():.8%}",
    )

    # --------------------------------------------------
    # Train five independent XGBoost models
    # --------------------------------------------------

    models = train_ensemble(
        X_train=X_train,
        y_train=y_train,
        machine_train=machine_train,
    )

    # --------------------------------------------------
    # Predict with all ensemble models
    # --------------------------------------------------

    probability_matrix = np.vstack([
        model.predict_proba(X_validation)[:, 1]
        for model in models
    ])

    # Shape: (5 models, number of validation rows)

    ensemble_mean_prob = probability_matrix.mean(axis=0)

    # Main ensemble uncertainty score.
    ensemble_uncertainty = probability_matrix.std(
        axis=0,
        ddof=0,
    )

    # --------------------------------------------------
    # Evaluate ensemble disagreement
    # --------------------------------------------------

    metrics = detection_metrics(
        baseline_errors,
        ensemble_uncertainty,
    )

    print("\nEnsemble uncertainty results")
    print("-----------------------------")
    print("AUROC:", f"{metrics['auroc']:.6f}")
    print("AUPRC:", f"{metrics['auprc']:.6f}")
    print("Mean disagreement:", f"{ensemble_uncertainty.mean():.8f}")
    print("Median disagreement:", f"{np.median(ensemble_uncertainty):.8f}")
    print("Maximum disagreement:", f"{ensemble_uncertainty.max():.8f}")

    # Check whether ensemble members are diverse.
    print("\nPairwise probability correlations:")

    correlation = np.corrcoef(probability_matrix)

    print(
        pd.DataFrame(
            correlation,
            index=[f"Model_{i+1}" for i in range(N_MODELS)],
            columns=[f"Model_{i+1}" for i in range(N_MODELS)],
        ).round(5)
    )

    # --------------------------------------------------
    # Save per-observation predictions and scores
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = validation_df[
        [MACHINE_COLUMN, TIME_COLUMN, TARGET]
    ].copy()

    output["baseline_prob"] = baseline_prob
    output["baseline_pred"] = baseline_pred
    output["baseline_error"] = baseline_errors
    output["ensemble_mean_prob"] = ensemble_mean_prob
    output["u_ensemble"] = ensemble_uncertainty

    for i in range(N_MODELS):
        output[f"model_{i+1}_prob"] = probability_matrix[i]

    output_path = RESULTS_DIR / "ensemble_validation_scores.csv"
    output.to_csv(output_path, index=False)

    # --------------------------------------------------
    # Save metrics and experiment configuration
    # --------------------------------------------------

    summary = {
        "n_models": N_MODELS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "threshold": threshold,
        "validation_rows": len(validation_df),
        "baseline_errors": int(baseline_errors.sum()),
        "error_prevalence": float(baseline_errors.mean()),
        "u_ensemble_auroc": metrics["auroc"],
        "u_ensemble_auprc": metrics["auprc"],
        "mean_disagreement": float(ensemble_uncertainty.mean()),
        "median_disagreement": float(np.median(ensemble_uncertainty)),
        "max_disagreement": float(ensemble_uncertainty.max()),
        "model_configs": MODEL_CONFIGS,
    }

    summary_path = RESULTS_DIR / "ensemble_validation_metrics.json"

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print("\nSaved:")
    print(output_path)
    print(summary_path)
    print(MODEL_DIR)


if __name__ == "__main__":
    main()
