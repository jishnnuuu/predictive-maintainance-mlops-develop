"""End-to-end evaluation & benchmark caching for Student 4 MLOps Monitoring.

Run from the project root:
    python -m src.monitoring.evaluate_monitoring
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.monitoring.artifact_loader import REGIMES, build_student3_summary_from_handoff
from src.monitoring.engine import MonitoringAndInterventionEngine


def evaluate_handoff_error_capture(handoff_csv: Path, entropy_thr: float = 0.01, ensemble_thr: float = 0.005) -> dict[str, Any]:
    """Measure how many Student 1-3 prediction errors are escalated by Student 4 uncertainty gates."""
    by_regime: dict[str, dict[str, int]] = {
        r: {"rows": 0, "errors": 0, "flagged_total": 0, "errors_escalated": 0}
        for r in REGIMES
    }
    if not handoff_csv.is_file():
        return by_regime

    with handoff_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            regime = row.get("drift_type", "")
            if regime not in by_regime:
                continue
            ent = float(row["predictive_entropy"])
            ens = float(row["ensemble_uncertainty"])
            is_err = row.get("is_correct", "True") != "True"

            stats = by_regime[regime]
            stats["rows"] += 1
            if is_err:
                stats["errors"] += 1
            if ent >= entropy_thr or ens >= ensemble_thr:
                stats["flagged_total"] += 1
                if is_err:
                    stats["errors_escalated"] += 1

    summary: dict[str, Any] = {}
    for regime, s in by_regime.items():
        rows = max(s["rows"], 1)
        errs = max(s["errors"], 1)
        summary[regime] = {
            **s,
            "flagged_pct": round(100.0 * s["flagged_total"] / rows, 4),
            "error_capture_recall_pct": round(100.0 * s["errors_escalated"] / errs, 2),
        }
    return summary


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    handoff_csv = root / "results" / "student_handoff_inputs.csv"
    monitoring_dir = root / "results" / "monitoring"
    monitoring_dir.mkdir(parents=True, exist_ok=True)

    cache_path = monitoring_dir / "student3_cached_summary.json"
    print(f"Building Student 3 cached calibration summary from {handoff_csv} ...")
    student3_summary = build_student3_summary_from_handoff(
        handoff_csv=handoff_csv,
        cache_path=cache_path,
    )
    print(f"Saved: {cache_path}")

    print("Evaluating Student 4 uncertainty escalation on Student 1-3 handoff data ...")
    escalation_summary = evaluate_handoff_error_capture(handoff_csv)

    print("Simulating live drift & automated intervention pipeline across regimes ...")
    regime_simulations: list[dict[str, Any]] = []
    for scenario in REGIMES:
        engine = MonitoringAndInterventionEngine(root=root, persist_logs=False)
        status = engine.simulate_drift(scenario=scenario, n_samples=150, seed=42)
        drift = status["drift"]
        runtime = status["runtime"]
        regime_simulations.append(
            {
                "scenario": scenario,
                "drift_status": drift["overall_status"],
                "max_psi": drift["max_psi"],
                "max_kl_divergence": drift["max_kl_divergence"],
                "system_severity": status["system_severity"],
                "safe_mode_active": runtime["safe_mode_active"],
                "effective_threshold": runtime["effective_threshold"],
                "active_alerts": status["alerts"]["active_count"],
                "retraining_triggers": runtime["retraining_triggers_count"],
            }
        )

    report = {
        "student3_calibration_summary": student3_summary.get("calibration_by_regime", []),
        "error_capture_escalation": escalation_summary,
        "live_drift_intervention_simulation": regime_simulations,
    }
    report_path = monitoring_dir / "monitoring_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Student 4 Automated Error Escalation (Entropy >= 0.01 or Ensemble >= 0.005) ===")
    for regime, s in escalation_summary.items():
        print(
            f"  {regime:<15} | errors={s['errors']:>2} | escalated={s['errors_escalated']:>2} "
            f"({s['error_capture_recall_pct']:>6.2f}% recall) | traffic_flagged={s['flagged_pct']:.3f}%"
        )

    print("\n=== Student 4 Live Drift & Intervention Simulation ===")
    for sim in regime_simulations:
        print(
            f"  {sim['scenario']:<15} | status={sim['drift_status']:<8} | PSI={sim['max_psi']:.4f} "
            f"| KL={sim['max_kl_divergence']:.4f} | safe_mode={sim['safe_mode_active']!s:<5} "
            f"| alerts={sim['active_alerts']} | retrain_triggers={sim['retraining_triggers']}"
        )

    print(f"\nSaved monitoring report: {report_path}")


if __name__ == "__main__":
    main()
