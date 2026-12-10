"""Integrated MLOps Monitoring and Automated Intervention Engine (Student 4)."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.monitoring.artifact_loader import load_student_benchmarks
from src.monitoring.drift_detector import SensorDriftDetector
from src.monitoring.metrics import (
    apply_platt_scaling,
    calculate_predictive_entropy,
    compute_calibration_metrics,
)


@dataclass
class MonitoringConfig:
    """Configuration thresholds for drift detection, uncertainty, calibration, and interventions."""

    window_size: int = 200
    min_samples_for_drift: int = 60
    psi_warning: float = 0.15
    psi_critical: float = 0.25
    kl_warning: float = 0.08
    kl_critical: float = 0.15
    consecutive_critical_required: int = 5

    # Student 2/3 findings: errors consistently show entropy >= 0.0078, ensemble std >= 0.0079.
    entropy_review_threshold: float = 0.01
    ensemble_review_threshold: float = 0.005
    window_entropy_warning: float = 0.005
    window_entropy_critical: float = 0.02

    # Calibration thresholds (ECE-10)
    ece_warning: float = 0.003
    ece_critical: float = 0.01

    # Automated intervention policy
    base_threshold: float = 0.85
    safe_mode_threshold: float = 0.60
    platt_a: float = 1.1375
    platt_b: float = -1.9875
    auto_engage_safe_mode: bool = True
    auto_trigger_retraining: bool = True
    retrain_cooldown_predictions: int = 50
    webhook_url: str | None = None


class MonitoringAndInterventionEngine:
    """Central engine coordinating Student 1-3 signals and Student 4 automated interventions."""

    def __init__(
        self,
        root: Path | None = None,
        config: MonitoringConfig | None = None,
        persist_logs: bool = True,
    ) -> None:
        self.root = root or Path(__file__).resolve().parents[2]
        self.config = config or MonitoringConfig(
            webhook_url=os.environ.get("ALERT_WEBHOOK_URL") or None
        )
        self.persist_logs = persist_logs
        self.monitoring_dir = self.root / "results" / "monitoring"
        self.alerts_log_path = self.monitoring_dir / "alerts.jsonl"
        self.retrain_log_path = self.monitoring_dir / "retraining_triggers.jsonl"

        profile_path = self.monitoring_dir / "reference_profile.json"
        self.drift_detector = SensorDriftDetector(
            window_size=self.config.window_size,
            min_samples=self.config.min_samples_for_drift,
            psi_warning=self.config.psi_warning,
            psi_critical=self.config.psi_critical,
            kl_warning=self.config.kl_warning,
            kl_critical=self.config.kl_critical,
            profile_path=profile_path if profile_path.is_file() else None,
        )

        self._lock = threading.Lock()
        self.benchmarks = load_student_benchmarks(self.root)
        self._load_calibration_params_from_benchmarks()

        # Rolling runtime buffers
        self._recent_entropies: deque[float] = deque(maxlen=self.config.window_size)
        self._recent_ensemble_uncertainties: deque[float] = deque(maxlen=self.config.window_size)
        self._recent_probs: deque[float] = deque(maxlen=self.config.window_size)
        self._recent_preds: deque[int] = deque(maxlen=self.config.window_size)
        self._feedback_y_true: deque[int] = deque(maxlen=500)
        self._feedback_y_prob: deque[float] = deque(maxlen=500)

        # Intervention & alert state
        self.total_predictions = 0
        self.human_review_escalations = 0
        self.interventions_triggered = 0
        self.retraining_triggers_count = 0
        self._last_retrain_at_prediction = -self.config.retrain_cooldown_predictions
        self._safe_mode_active = False
        self._safe_mode_manual_override: bool | None = None
        self._safe_mode_reason: str | None = None
        self._active_severity = "NORMAL"
        self._consecutive_critical = 0

        self._alerts: deque[dict[str, Any]] = deque(maxlen=200)
        self._retraining_events: deque[dict[str, Any]] = deque(maxlen=50)
        self._intervention_history: deque[dict[str, Any]] = deque(maxlen=100)
        self._last_alert_by_key: dict[str, int] = {}

    def _load_calibration_params_from_benchmarks(self) -> None:
        cal = self.benchmarks.get("calibration_summary", {})
        posthoc = cal.get("posthoc_calibration", {}).get("params", {})
        if "platt_a" in posthoc and "platt_b" in posthoc:
            self.config.platt_a = float(posthoc["platt_a"])
            self.config.platt_b = float(posthoc["platt_b"])

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    def _emit_alert(
        self,
        key: str,
        severity: str,
        category: str,
        metric_name: str,
        metric_value: float,
        threshold: float,
        message: str,
        intervention_action: str,
        cooldown_predictions: int = 25,
    ) -> dict[str, Any] | None:
        """Create and optionally persist/dispatch an alert if outside cooldown."""
        last_seen = self._last_alert_by_key.get(key)
        if (
            last_seen is not None
            and (self.total_predictions - last_seen) < cooldown_predictions
            and any(a["key"] == key and not a["acknowledged"] for a in self._alerts)
        ):
            return None

        self._last_alert_by_key[key] = self.total_predictions
        alert = {
            "alert_id": str(uuid.uuid4())[:8],
            "key": key,
            "timestamp": self._now_iso(),
            "severity": severity,
            "category": category,
            "metric_name": metric_name,
            "metric_value": round(float(metric_value), 6),
            "threshold": round(float(threshold), 6),
            "message": message,
            "intervention_action": intervention_action,
            "acknowledged": False,
        }
        self._alerts.appendleft(alert)

        if self.persist_logs:
            try:
                self.monitoring_dir.mkdir(parents=True, exist_ok=True)
                with self.alerts_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(alert) + "\n")
            except OSError:
                pass

        if self.config.webhook_url:
            self._send_webhook(alert)

        return alert

    def _send_webhook(self, payload: dict[str, Any]) -> None:
        if not self.config.webhook_url:
            return
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                self.config.webhook_url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=1.5).close()
        except (urllib.error.URLError, ValueError, OSError):
            pass

    def _record_intervention(self, action: str, reason: str, details: dict[str, Any]) -> None:
        self.interventions_triggered += 1
        event = {
            "event_id": str(uuid.uuid4())[:8],
            "timestamp": self._now_iso(),
            "action": action,
            "reason": reason,
            "details": details,
        }
        self._intervention_history.appendleft(event)

    def _trigger_retraining_unlocked(self, reason: str, drift_report: dict[str, Any]) -> dict[str, Any]:
        self.retraining_triggers_count += 1
        self._last_retrain_at_prediction = self.total_predictions
        event = {
            "trigger_id": str(uuid.uuid4())[:8],
            "timestamp": self._now_iso(),
            "reason": reason,
            "prediction_count": self.total_predictions,
            "max_psi": drift_report.get("max_psi", 0.0),
            "max_kl_divergence": drift_report.get("max_kl_divergence", 0.0),
            "drifted_sensors": drift_report.get("drifted_sensors", []),
            "status": "QUEUED",
        }
        self._retraining_events.appendleft(event)
        self._record_intervention(
            action="TRIGGER_RETRAINING",
            reason=reason,
            details={"trigger_id": event["trigger_id"], "max_psi": event["max_psi"]},
        )
        if self.persist_logs:
            try:
                self.monitoring_dir.mkdir(parents=True, exist_ok=True)
                with self.retrain_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")
            except OSError:
                pass
        return event

    def process_prediction(
        self,
        features: Mapping[str, float],
        raw_probability: float,
        base_threshold: float | None = None,
        ensemble_probabilities: list[float] | None = None,
    ) -> dict[str, Any]:
        """Observe one prediction, compute drift & uncertainty, and apply automated interventions."""
        with self._lock:
            self.total_predictions += 1
            base_thresh = float(base_threshold if base_threshold is not None else self.config.base_threshold)

            # 1. Student 1: Update sliding-window sensor drift detector
            self.drift_detector.observe(features)
            drift_report = self.drift_detector.evaluate()
            drift_status = str(drift_report["overall_status"])
            max_psi = float(drift_report["max_psi"])
            max_kl = float(drift_report["max_kl_divergence"])

            # 2. Student 2: Compute uncertainty (predictive entropy + optional ensemble disagreement)
            prob = min(max(float(raw_probability), 0.0), 1.0)
            entropy = calculate_predictive_entropy(prob)
            self._recent_entropies.append(entropy)
            self._recent_probs.append(prob)

            ensemble_std: float | None = None
            if ensemble_probabilities:
                n_ens = len(ensemble_probabilities)
                ens_mean = sum(ensemble_probabilities) / n_ens
                ens_var = sum((p - ens_mean) ** 2 for p in ensemble_probabilities) / n_ens
                ensemble_std = float(ens_var**0.5)
                self._recent_ensemble_uncertainties.append(ensemble_std)

            mean_window_entropy = sum(self._recent_entropies) / len(self._recent_entropies)

            # 3. Evaluate live calibration (if feedback received)
            live_cal = compute_calibration_metrics(
                list(self._feedback_y_true), list(self._feedback_y_prob), n_bins=10
            )
            live_ece = float(live_cal["ece"]) if int(live_cal["count"]) >= 20 else 0.0

            # 4. Evaluate severity & automated interventions (Student 4)
            severity = "NORMAL"
            if drift_status == "CRITICAL" or (
                len(self._recent_entropies) >= 20 and mean_window_entropy >= self.config.window_entropy_critical
            ) or live_ece >= self.config.ece_critical:
                severity = "CRITICAL"
            elif drift_status == "WARNING" or (
                len(self._recent_entropies) >= 20 and mean_window_entropy >= self.config.window_entropy_warning
            ) or live_ece >= self.config.ece_warning:
                severity = "WARNING"

            self._active_severity = severity
            if severity == "CRITICAL":
                self._consecutive_critical += 1
            else:
                self._consecutive_critical = 0

            sustained_critical = (
                self._consecutive_critical >= self.config.consecutive_critical_required
            )

            # Safe-mode automation (unless manually overridden)
            if self._safe_mode_manual_override is not None:
                self._safe_mode_active = self._safe_mode_manual_override
            elif self.config.auto_engage_safe_mode and sustained_critical:
                if not self._safe_mode_active:
                    self._safe_mode_active = True
                    self._safe_mode_reason = (
                        f"Auto-engaged due to sustained CRITICAL state (PSI={max_psi:.3f}, KL={max_kl:.3f})"
                    )
                    self._record_intervention(
                        action="ENABLE_SAFE_MODE",
                        reason=self._safe_mode_reason,
                        details={"max_psi": max_psi, "max_kl": max_kl},
                    )
            elif self._safe_mode_manual_override is None and severity == "NORMAL" and self._safe_mode_active:
                self._safe_mode_active = False
                self._safe_mode_reason = None

            # Emit drift / uncertainty / calibration alerts
            if drift_status == "CRITICAL" and sustained_critical:
                self._emit_alert(
                    key="sensor_drift_critical",
                    severity="CRITICAL",
                    category="sensor_drift",
                    metric_name="max_psi",
                    metric_value=max_psi,
                    threshold=self.config.psi_critical,
                    message=(
                        f"Critical sensor drift detected on {drift_report['drifted_sensors']} "
                        f"(PSI={max_psi:.3f}, KL={max_kl:.3f}). Safe mode & retraining engaged."
                    ),
                    intervention_action="ENABLE_SAFE_MODE + TRIGGER_RETRAINING",
                )
                if (
                    self.config.auto_trigger_retraining
                    and (self.total_predictions - self._last_retrain_at_prediction)
                    >= self.config.retrain_cooldown_predictions
                ):
                    self._trigger_retraining_unlocked(
                        reason=f"Critical sensor drift (PSI={max_psi:.3f}, KL={max_kl:.3f})",
                        drift_report=drift_report,
                    )
            elif drift_status == "WARNING":
                self._emit_alert(
                    key="sensor_drift_warning",
                    severity="WARNING",
                    category="sensor_drift",
                    metric_name="max_psi",
                    metric_value=max_psi,
                    threshold=self.config.psi_warning,
                    message=(
                        f"Moderate sensor drift detected on {drift_report['drifted_sensors']} "
                        f"(PSI={max_psi:.3f}, KL={max_kl:.3f})."
                    ),
                    intervention_action="MONITOR_AND_FLAG_UNCERTAIN",
                )

            if len(self._recent_entropies) >= 20 and mean_window_entropy >= self.config.window_entropy_warning:
                ent_sev = (
                    "CRITICAL"
                    if mean_window_entropy >= self.config.window_entropy_critical
                    else "WARNING"
                )
                ent_thr = (
                    self.config.window_entropy_critical
                    if ent_sev == "CRITICAL"
                    else self.config.window_entropy_warning
                )
                self._emit_alert(
                    key="uncertainty_spike",
                    severity=ent_sev,
                    category="uncertainty",
                    metric_name="rolling_mean_predictive_entropy",
                    metric_value=mean_window_entropy,
                    threshold=ent_thr,
                    message=(
                        f"Rolling predictive entropy elevated ({mean_window_entropy:.4f} >= {ent_thr:.4f})."
                    ),
                    intervention_action="ESCALATE_HIGH_UNCERTAINTY",
                )

            if int(live_cal["count"]) >= 20 and live_ece >= self.config.ece_warning:
                cal_sev = "CRITICAL" if live_ece >= self.config.ece_critical else "WARNING"
                cal_thr = (
                    self.config.ece_critical if cal_sev == "CRITICAL" else self.config.ece_warning
                )
                self._emit_alert(
                    key="calibration_degradation",
                    severity=cal_sev,
                    category="calibration",
                    metric_name="live_ece_10",
                    metric_value=live_ece,
                    threshold=cal_thr,
                    message=f"Calibration ECE degraded ({live_ece:.4f} >= {cal_thr:.4f}).",
                    intervention_action="APPLY_PLATT_CALIBRATION",
                )

            # 5. Apply post-hoc calibration (Student 3) & effective threshold under Safe Mode
            calibrated_prob = apply_platt_scaling(
                prob, a=self.config.platt_a, b=self.config.platt_b
            )
            effective_threshold = (
                min(base_thresh, self.config.safe_mode_threshold)
                if self._safe_mode_active
                else base_thresh
            )
            predicted_failure = prob >= effective_threshold
            self._recent_preds.append(int(predicted_failure))

            # 6. Per-prediction human-in-the-loop uncertainty escalation
            high_entropy = entropy >= self.config.entropy_review_threshold
            high_ensemble = (
                ensemble_std is not None and ensemble_std >= self.config.ensemble_review_threshold
            )
            human_review_required = bool(
                high_entropy or high_ensemble or (self._safe_mode_active and prob >= 0.35)
            )
            if human_review_required:
                self.human_review_escalations += 1
                intervention_action = "ESCALATE_HUMAN_REVIEW"
                confidence_tier = "LOW"
            elif self._safe_mode_active:
                intervention_action = "SAFE_MODE_CONSERVATIVE_THRESHOLD"
                confidence_tier = "GUARDED"
            else:
                intervention_action = "NONE"
                confidence_tier = "HIGH"

            return {
                "failure_probability": prob,
                "calibrated_probability": round(calibrated_prob, 8),
                "predicted_failure": predicted_failure,
                "threshold": base_thresh,
                "effective_threshold": effective_threshold,
                "predictive_entropy": round(entropy, 8),
                "ensemble_uncertainty": round(ensemble_std, 8) if ensemble_std is not None else None,
                "confidence_tier": confidence_tier,
                "drift_status": drift_status,
                "max_psi": max_psi,
                "max_kl_divergence": max_kl,
                "system_severity": severity,
                "safe_mode_active": self._safe_mode_active,
                "human_review_required": human_review_required,
                "intervention_action": intervention_action,
            }

    def record_feedback(self, y_true: int, y_prob: float) -> dict[str, Any]:
        """Record observed ground-truth failure outcome for live calibration tracking."""
        with self._lock:
            self._feedback_y_true.append(1 if int(y_true) == 1 else 0)
            self._feedback_y_prob.append(min(max(float(y_prob), 0.0), 1.0))
            cal = compute_calibration_metrics(
                list(self._feedback_y_true), list(self._feedback_y_prob), n_bins=10
            )
            return cal

    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged."""
        with self._lock:
            for alert in self._alerts:
                if alert["alert_id"] == alert_id:
                    alert["acknowledged"] = True
                    return True
            return False

    def set_safe_mode(self, enabled: bool, reason: str = "Manual operator override") -> dict[str, Any]:
        """Manually enable, disable, or release safe mode."""
        with self._lock:
            self._safe_mode_manual_override = bool(enabled)
            self._safe_mode_active = bool(enabled)
            self._safe_mode_reason = reason if enabled else None
            self._record_intervention(
                action="ENABLE_SAFE_MODE" if enabled else "DISABLE_SAFE_MODE",
                reason=reason,
                details={"manual": True},
            )
            return {
                "safe_mode_active": self._safe_mode_active,
                "reason": self._safe_mode_reason,
            }

    def trigger_retraining_manual(self, reason: str = "Manual operator trigger") -> dict[str, Any]:
        """Manually queue a retraining trigger event."""
        with self._lock:
            drift_report = self.drift_detector.evaluate()
            return self._trigger_retraining_unlocked(reason=reason, drift_report=drift_report)

    def simulate_drift(
        self,
        scenario: str = "combined_shift",
        n_samples: int = 120,
        seed: int = 42,
        target_sensor: str = "vibration",
    ) -> dict[str, Any]:
        """Inject synthetic telemetry matching Student 1 drift scenarios into the live monitor."""
        samples = self.drift_detector.generate_synthetic_window(
            scenario=scenario,
            n_samples=n_samples,
            seed=seed,
            target_sensor=target_sensor,
        )
        # Simulated probabilities reflect realistic regime uncertainty observed in Student 2/3.
        last_result: dict[str, Any] = {}
        for idx, sample in enumerate(samples):
            if scenario == "normal":
                p = 0.0001
            elif scenario == "variance_shift":
                p = 0.0003 if idx % 15 != 0 else 0.025
            elif scenario == "mean_shift":
                p = 0.001 if idx % 8 != 0 else 0.08
            else:  # combined_shift
                p = 0.002 if idx % 5 != 0 else 0.18
            last_result = self.process_prediction(features=sample, raw_probability=p)

        status = self.get_status()
        status["simulation"] = {
            "scenario": scenario,
            "samples_injected": n_samples,
            "target_sensor": target_sensor,
            "last_prediction_result": last_result,
        }
        return status

    def reset(self) -> dict[str, Any]:
        """Reset runtime windows, alerts, and safe mode back to clean baseline."""
        with self._lock:
            self.drift_detector.reset()
            self._recent_entropies.clear()
            self._recent_ensemble_uncertainties.clear()
            self._recent_probs.clear()
            self._recent_preds.clear()
            self._feedback_y_true.clear()
            self._feedback_y_prob.clear()
            self._alerts.clear()
            self._last_alert_by_key.clear()
            self._safe_mode_active = False
            self._safe_mode_manual_override = None
            self._safe_mode_reason = None
            self._active_severity = "NORMAL"
            self._consecutive_critical = 0
            self._record_intervention(
                action="RESET_MONITORING_STATE",
                reason="Operator reset monitoring state to baseline",
                details={},
            )
        return self.get_status()

    def get_alerts(self, active_only: bool = False) -> list[dict[str, Any]]:
        """Return recent alerts (optionally filtered to unacknowledged alerts)."""
        with self._lock:
            alerts = list(self._alerts)
        if active_only:
            return [a for a in alerts if not a["acknowledged"]]
        return alerts

    def get_status(self) -> dict[str, Any]:
        """Return a complete JSON snapshot for the integrated dashboard and API."""
        with self._lock:
            drift = self.drift_detector.evaluate()
            n_ent = len(self._recent_entropies)
            mean_ent = sum(self._recent_entropies) / n_ent if n_ent else 0.0
            max_ent = max(self._recent_entropies) if n_ent else 0.0
            sorted_ent = sorted(self._recent_entropies)
            p95_ent = sorted_ent[int(0.95 * (n_ent - 1))] if n_ent else 0.0

            n_ens = len(self._recent_ensemble_uncertainties)
            mean_ens = (
                sum(self._recent_ensemble_uncertainties) / n_ens if n_ens else None
            )

            n_preds = len(self._recent_preds)
            rolling_fail_rate = sum(self._recent_preds) / n_preds if n_preds else 0.0

            live_calibration = compute_calibration_metrics(
                list(self._feedback_y_true), list(self._feedback_y_prob), n_bins=10
            )

            active_alerts = [a for a in self._alerts if not a["acknowledged"]]
            recent_alerts = list(self._alerts)[:20]
            retrain_events = list(self._retraining_events)[:10]
            interventions = list(self._intervention_history)[:20]

            effective_threshold = (
                min(self.config.base_threshold, self.config.safe_mode_threshold)
                if self._safe_mode_active
                else self.config.base_threshold
            )

            return {
                "timestamp": self._now_iso(),
                "system_severity": self._active_severity,
                "config": asdict(self.config),
                "runtime": {
                    "total_predictions": self.total_predictions,
                    "rolling_failure_rate": round(rolling_fail_rate, 6),
                    "human_review_escalations": self.human_review_escalations,
                    "interventions_triggered": self.interventions_triggered,
                    "retraining_triggers_count": self.retraining_triggers_count,
                    "safe_mode_active": self._safe_mode_active,
                    "safe_mode_reason": self._safe_mode_reason,
                    "base_threshold": self.config.base_threshold,
                    "effective_threshold": effective_threshold,
                },
                "drift": drift,
                "uncertainty": {
                    "window_count": n_ent,
                    "mean_predictive_entropy": round(mean_ent, 8),
                    "p95_predictive_entropy": round(p95_ent, 8),
                    "max_predictive_entropy": round(max_ent, 8),
                    "mean_ensemble_uncertainty": round(mean_ens, 8) if mean_ens is not None else None,
                    "entropy_review_threshold": self.config.entropy_review_threshold,
                    "ensemble_review_threshold": self.config.ensemble_review_threshold,
                },
                "live_calibration": live_calibration,
                "alerts": {
                    "active_count": len(active_alerts),
                    "total_buffered": len(self._alerts),
                    "items": recent_alerts,
                },
                "interventions": {
                    "recent_actions": interventions,
                    "retraining_triggers": retrain_events,
                },
                "benchmarks": self.benchmarks,
            }
