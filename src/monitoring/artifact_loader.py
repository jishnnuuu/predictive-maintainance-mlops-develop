"""Load and unify offline benchmark results from Students 1, 2, and 3."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.monitoring.metrics import apply_platt_scaling, compute_calibration_metrics

REGIMES: tuple[str, ...] = ("normal", "mean_shift", "variance_shift", "combined_shift")


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def build_student3_summary_from_handoff(
    handoff_csv: Path,
    cache_path: Path | None = None,
    platt_a: float = 1.1375,
    platt_b: float = -1.9875,
) -> dict[str, Any]:
    """Compute regime-level calibration & uncertainty metrics from student_handoff_inputs.csv."""
    if not handoff_csv.is_file():
        return {}

    grouped_y_true: dict[str, list[int]] = {r: [] for r in REGIMES}
    grouped_y_prob: dict[str, list[float]] = {r: [] for r in REGIMES}
    grouped_y_prob_platt: dict[str, list[float]] = {r: [] for r in REGIMES}
    grouped_ent_ok: dict[str, list[float]] = {r: [] for r in REGIMES}
    grouped_ent_err: dict[str, list[float]] = {r: [] for r in REGIMES}
    grouped_ens_ok: dict[str, list[float]] = {r: [] for r in REGIMES}
    grouped_ens_err: dict[str, list[float]] = {r: [] for r in REGIMES}

    total_rows = 0
    total_errors = 0
    total_positives = 0
    machines: set[str] = set()

    with handoff_csv.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            regime = row.get("drift_type", "")
            if regime not in grouped_y_true:
                continue
            yt = int(row["y_true"])
            yp = float(row["y_prob"])
            ent = float(row["predictive_entropy"])
            ens = float(row["ensemble_uncertainty"])
            is_correct = row.get("is_correct", "True") == "True"

            total_rows += 1
            total_positives += yt
            if not is_correct:
                total_errors += 1
            machines.add(row["machineID"])

            grouped_y_true[regime].append(yt)
            grouped_y_prob[regime].append(yp)
            grouped_y_prob_platt[regime].append(apply_platt_scaling(yp, a=platt_a, b=platt_b))

            if is_correct:
                grouped_ent_ok[regime].append(ent)
                grouped_ens_ok[regime].append(ens)
            else:
                grouped_ent_err[regime].append(ent)
                grouped_ens_err[regime].append(ens)

    calibration_by_regime: list[dict[str, Any]] = []
    reliability_bins_by_regime: dict[str, list[dict[str, Any]]] = {}
    posthoc_results: list[dict[str, Any]] = []

    for regime in REGIMES:
        yt_list = grouped_y_true[regime]
        yp_list = grouped_y_prob[regime]
        yp_platt_list = grouped_y_prob_platt[regime]
        if not yt_list:
            continue

        raw_cal = compute_calibration_metrics(yt_list, yp_list, n_bins=10)
        platt_cal = compute_calibration_metrics(yt_list, yp_platt_list, n_bins=10)

        ent_ok = grouped_ent_ok[regime]
        ent_err = grouped_ent_err[regime]
        ens_ok = grouped_ens_ok[regime]
        ens_err = grouped_ens_err[regime]

        n_samples = len(yt_list)
        n_err = len(ent_err)

        calibration_by_regime.append(
            {
                "regime": regime,
                "n_samples": n_samples,
                "failure_rate": round(sum(yt_list) / n_samples, 6),
                "error_count": n_err,
                "error_rate": round(n_err / n_samples, 8),
                "ece_10": round(float(raw_cal["ece"]), 6),
                "mce_10": round(float(raw_cal["mce"]), 6),
                "brier_score": round(float(raw_cal["brier_score"]), 6),
                "nll_log_loss": round(float(raw_cal["nll_log_loss"]), 6),
                "mean_predictive_entropy": round(
                    (sum(ent_ok) + sum(ent_err)) / n_samples, 8
                ),
                "mean_ensemble_uncertainty": round(
                    (sum(ens_ok) + sum(ens_err)) / n_samples, 8
                ),
                "mean_entropy_correct": round(sum(ent_ok) / max(len(ent_ok), 1), 8),
                "mean_entropy_error": round(sum(ent_err) / max(len(ent_err), 1), 8),
                "mean_ensemble_correct": round(sum(ens_ok) / max(len(ens_ok), 1), 8),
                "mean_ensemble_error": round(sum(ens_err) / max(len(ens_err), 1), 8),
            }
        )
        reliability_bins_by_regime[regime] = list(raw_cal["bins"])
        posthoc_results.append(
            {
                "regime": regime,
                "raw_ece_10": round(float(raw_cal["ece"]), 6),
                "platt_ece_10": round(float(platt_cal["ece"]), 6),
                "raw_brier_score": round(float(raw_cal["brier_score"]), 6),
                "platt_brier_score": round(float(platt_cal["brier_score"]), 6),
                "raw_nll": round(float(raw_cal["nll_log_loss"]), 6),
                "platt_nll": round(float(platt_cal["nll_log_loss"]), 6),
            }
        )

    payload: dict[str, Any] = {
        "dataset": {
            "source_file": handoff_csv.name,
            "total_rows": total_rows,
            "unique_machines": len(machines),
            "failure_rate": round(total_positives / max(total_rows, 1), 6),
            "overall_error_count": total_errors,
            "overall_error_rate": round(total_errors / max(total_rows, 1), 8),
        },
        "calibration_by_regime": calibration_by_regime,
        "reliability_bins_by_regime": reliability_bins_by_regime,
        "posthoc_calibration": {
            "params": {"platt_a": platt_a, "platt_b": platt_b},
            "results": posthoc_results,
        },
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_student_benchmarks(root: Path) -> dict[str, Any]:
    """Load unified summaries from Student 1 (drift), Student 2 (uncertainty), and Student 3 (calibration)."""
    combined_csv = root / "results/distribution_shift/combined_drift_distribution_uncertainty.csv"
    drift_summary_csv = root / "results/drift_summary.csv"
    divergence_csv = root / "results/distribution_shift/sensor_distribution_divergence.csv"
    student3_output_json = root / "src/uncertainty/outputs/student3_summary.json"
    student3_cached_json = root / "results/monitoring/student3_cached_summary.json"

    combined_rows = _read_csv_rows(combined_csv)
    if not combined_rows:
        combined_rows = _read_csv_rows(drift_summary_csv)

    drift_scenarios: list[dict[str, Any]] = []
    for row in combined_rows:
        drift_scenarios.append(
            {
                "scenario": row.get("scenario", ""),
                "rows": _to_int(row.get("rows")),
                "errors": _to_int(row.get("errors")),
                "error_rate": _to_float(row.get("error_rate")),
                "f1": _to_float(row.get("f1")),
                "u_entropy_auroc": _to_float(row.get("u_entropy_auroc")),
                "u_entropy_auprc": _to_float(row.get("u_entropy_auprc")),
                "u_entropy_mean": _to_float(row.get("u_entropy_mean")),
                "u_ensemble_auroc": _to_float(row.get("u_ensemble_auroc")),
                "u_ensemble_auprc": _to_float(row.get("u_ensemble_auprc")),
                "u_ensemble_mean": _to_float(row.get("u_ensemble_mean")),
                "u_std_auroc": _to_float(row.get("u_std_auroc")),
                "u_std_auprc": _to_float(row.get("u_std_auprc")),
                "kl_divergence_nats": _to_float(row.get("KL_original_to_modified_nats")),
                "jsd_bits": _to_float(row.get("JSD_bits")),
            }
        )

    divergence_rows = [
        {
            "scenario": r["scenario"],
            "sensor": r["sensor"],
            "kl_divergence_nats": _to_float(r.get("KL_original_to_modified_nats")),
            "jsd_bits": _to_float(r.get("JSD_bits")),
        }
        for r in _read_csv_rows(divergence_csv)
        if r.get("experiment") == "synthetic_drift"
    ]

    student3_data: dict[str, Any] = {}
    if student3_cached_json.is_file():
        student3_data = json.loads(student3_cached_json.read_text(encoding="utf-8"))
    elif student3_output_json.is_file():
        student3_data = json.loads(student3_output_json.read_text(encoding="utf-8"))

    return {
        "drift_and_uncertainty_scenarios": drift_scenarios,
        "sensor_divergence_breakdown": divergence_rows,
        "calibration_summary": student3_data,
    }
