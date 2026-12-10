"""Unit and integration tests for Student 4 MLOps Monitoring & Automated Intervention."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.monitoring.drift_detector import SensorDriftDetector
from src.monitoring.engine import MonitoringAndInterventionEngine, MonitoringConfig
from src.monitoring.metrics import (
    apply_platt_scaling,
    apply_temperature_scaling,
    calculate_kl_and_jsd,
    calculate_predictive_entropy,
    calculate_psi,
    compute_calibration_metrics,
)


class TestMonitoringMetrics:
    def test_predictive_entropy_bounds(self):
        assert calculate_predictive_entropy(0.0) < 1e-9
        assert calculate_predictive_entropy(1.0) < 1e-9
        assert abs(calculate_predictive_entropy(0.5) - 1.0) < 1e-9
        assert 0.0 < calculate_predictive_entropy(0.15) < 1.0

    def test_psi_and_kl_zero_for_identical_distributions(self):
        ref = [0.1] * 10
        counts = [100] * 10
        psi = calculate_psi(ref, counts, pseudocount=0.0)
        kl, jsd = calculate_kl_and_jsd(ref, counts, pseudocount=0.0)
        assert psi < 1e-9
        assert kl < 1e-9
        assert jsd < 1e-9

    def test_psi_and_kl_increase_on_shifted_distribution(self):
        ref = [0.1] * 10
        shifted = [0, 0, 0, 5, 10, 15, 30, 40, 50, 50]
        psi = calculate_psi(ref, shifted, pseudocount=1.0)
        kl, jsd = calculate_kl_and_jsd(ref, shifted, pseudocount=1.0)
        assert psi > 0.25
        assert kl > 0.15
        assert jsd > 0.05

    def test_calibration_metrics_and_posthoc(self):
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_prob = [0.1, 0.1, 0.2, 0.2, 0.8, 0.8, 0.9, 0.9]
        cal = compute_calibration_metrics(y_true, y_prob, n_bins=5)
        assert cal["count"] == 8
        assert 0.0 <= cal["ece"] < 0.2
        assert 0.0 <= cal["brier_score"] < 0.05

        p_platt = apply_platt_scaling(0.8, a=1.1375, b=-1.9875)
        p_temp = apply_temperature_scaling(0.8, temperature=1.5)
        assert 0.0 < p_platt < 0.8
        assert 0.5 < p_temp < 0.8


class TestSensorDriftDetector:
    def test_collecting_before_min_samples(self):
        detector = SensorDriftDetector(window_size=100, min_samples=20)
        detector.observe({"volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0})
        report = detector.evaluate()
        assert report["ready"] is False
        assert report["overall_status"] == "COLLECTING"

    def test_normal_vs_combined_shift_detection(self):
        detector = SensorDriftDetector(window_size=200, min_samples=60)
        normal_samples = detector.generate_synthetic_window("normal", n_samples=150, seed=42)
        detector.observe_batch(normal_samples)
        normal_report = detector.evaluate()
        assert normal_report["ready"] is True
        assert normal_report["overall_status"] == "NORMAL"
        assert normal_report["max_psi"] < 0.15

        detector.reset()
        assert detector.evaluate()["overall_status"] == "COLLECTING"

        drift_samples = detector.generate_synthetic_window("combined_shift", n_samples=150, seed=42)
        detector.observe_batch(drift_samples)
        drift_report = detector.evaluate()
        assert drift_report["overall_status"] == "CRITICAL"
        assert drift_report["max_psi"] >= 0.25
        assert "vibration" in drift_report["drifted_sensors"]


class TestMonitoringAndInterventionEngine:
    def test_normal_prediction_and_uncertainty_escalation(self):
        engine = MonitoringAndInterventionEngine(
            config=MonitoringConfig(min_samples_for_drift=30),
            persist_logs=False,
        )
        base_features = {"volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0}

        low_unc = engine.process_prediction(base_features, raw_probability=0.0001)
        assert low_unc["human_review_required"] is False
        assert low_unc["intervention_action"] == "NONE"
        assert low_unc["safe_mode_active"] is False

        high_unc = engine.process_prediction(base_features, raw_probability=0.50)
        assert high_unc["human_review_required"] is True
        assert high_unc["intervention_action"] == "ESCALATE_HUMAN_REVIEW"
        assert high_unc["confidence_tier"] == "LOW"

    def test_drift_triggers_safe_mode_alerts_and_retraining(self):
        engine = MonitoringAndInterventionEngine(
            config=MonitoringConfig(min_samples_for_drift=50, consecutive_critical_required=3),
            persist_logs=False,
        )
        status = engine.simulate_drift(scenario="combined_shift", n_samples=120, seed=42)
        assert status["drift"]["overall_status"] == "CRITICAL"
        assert status["runtime"]["safe_mode_active"] is True
        assert status["runtime"]["effective_threshold"] == 0.60
        assert status["alerts"]["active_count"] >= 1
        assert status["runtime"]["retraining_triggers_count"] >= 1

        alert_id = status["alerts"]["items"][0]["alert_id"]
        assert engine.acknowledge_alert(alert_id) is True

        feedback = engine.record_feedback(y_true=1, y_prob=0.9)
        assert feedback["count"] == 1

        reset_status = engine.reset()
        assert reset_status["runtime"]["safe_mode_active"] is False
        assert reset_status["alerts"]["active_count"] == 0

    def test_sample_cases_trigger_all_alert_types(self):
        # 1. Sensor drift warning alert (moderate variance shift)
        warn_engine = MonitoringAndInterventionEngine(
            config=MonitoringConfig(min_samples_for_drift=60),
            persist_logs=False,
        )
        warn_engine.simulate_drift(scenario="variance_shift", n_samples=150, seed=42)
        warn_keys = {a["key"] for a in warn_engine.get_alerts(active_only=True)}
        assert "sensor_drift_warning" in warn_keys

        # 2. Uncertainty spike alert via repeated uncertain /predict inputs
        unc_engine = MonitoringAndInterventionEngine(
            config=MonitoringConfig(min_samples_for_drift=60),
            persist_logs=False,
        )
        sample = {"volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0}
        for _ in range(25):
            res = unc_engine.process_prediction(sample, raw_probability=0.30)
        assert res["human_review_required"] is True
        assert res["intervention_action"] == "ESCALATE_HUMAN_REVIEW"
        unc_alerts = [a for a in unc_engine.get_alerts(active_only=True) if a["key"] == "uncertainty_spike"]
        assert len(unc_alerts) >= 1
        assert unc_alerts[0]["severity"] == "CRITICAL"

        # 3. Calibration degradation alert via overconfident feedback outcomes
        cal_engine = MonitoringAndInterventionEngine(
            config=MonitoringConfig(min_samples_for_drift=60),
            persist_logs=False,
        )
        for _ in range(20):
            cal_engine.record_feedback(y_true=0, y_prob=0.80)
        cal_engine.process_prediction(sample, raw_probability=0.0001)
        cal_alerts = [
            a for a in cal_engine.get_alerts(active_only=True) if a["key"] == "calibration_degradation"
        ]
        assert len(cal_alerts) >= 1
        assert cal_alerts[0]["severity"] == "CRITICAL"


SCHEMA_PATH = Path("src/serving/feature_schema.json")


@pytest.fixture(scope="module")
def monitoring_client():
    if not SCHEMA_PATH.exists():
        pytest.skip("feature_schema.json not found")

    import xgboost as xgb
    from fastapi.testclient import TestClient

    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.95, 0.05]])

    with patch.object(xgb, "XGBClassifier", return_value=mock_model):
        from src.serving.app import app

        client = TestClient(app)
        client.post("/monitoring/interventions/reset")
        yield client
        client.post("/monitoring/interventions/reset")


class TestMonitoringAPIEndpoints:
    def test_dashboard_html_served(self, monitoring_client):
        res = monitoring_client.get("/dashboard")
        assert res.status_code == 200
        assert "Integrated MLOps Monitoring" in res.text

    def test_monitoring_status_and_simulation_flow(self, monitoring_client):
        res = monitoring_client.get("/monitoring/status")
        assert res.status_code == 200
        body = res.json()
        assert "drift" in body
        assert "uncertainty" in body
        assert "alerts" in body

        sim = monitoring_client.post(
            "/monitoring/interventions/simulate-drift",
            json={"scenario": "combined_shift", "n_samples": 120, "target_sensor": "vibration"},
        )
        assert sim.status_code == 200
        sim_body = sim.json()
        assert sim_body["runtime"]["safe_mode_active"] is True
        assert sim_body["alerts"]["active_count"] >= 1

        alerts = monitoring_client.get("/monitoring/alerts?active_only=true")
        assert alerts.status_code == 200
        assert alerts.json()["count"] >= 1

        alert_id = alerts.json()["alerts"][0]["alert_id"]
        ack = monitoring_client.post(f"/monitoring/alerts/{alert_id}/acknowledge")
        assert ack.status_code == 200
        assert ack.json()["acknowledged"] is True

    def test_predict_includes_student4_monitoring_fields(self, monitoring_client):
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        res = monitoring_client.post("/predict", json={"features": schema["sample"]})
        assert res.status_code == 200
        body = res.json()
        for key in (
            "failure_probability",
            "calibrated_probability",
            "predictive_entropy",
            "drift_status",
            "safe_mode_active",
            "human_review_required",
            "intervention_action",
        ):
            assert key in body

    def test_prometheus_metrics_expose_mlops_gauges(self, monitoring_client):
        res = monitoring_client.get("/metrics")
        assert res.status_code == 200
        assert b"mlops_sensor_psi" in res.content
        assert b"mlops_model_safe_mode" in res.content
        assert b"mlops_predictive_entropy" in res.content
