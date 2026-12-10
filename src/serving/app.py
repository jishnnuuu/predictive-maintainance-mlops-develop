"""FastAPI serving application with integrated MLOps monitoring and interventions."""

import json
import time
from pathlib import Path

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from src.monitoring.drift_detector import SENSORS
from src.monitoring.engine import MonitoringAndInterventionEngine, MonitoringConfig

# ==================================================
# 1. PATHS AND MODEL LOADING
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/xgboost_baseline.json"
ENSEMBLE_DIR = ROOT / "models/xgb_ensemble"
SCHEMA_PATH = ROOT / "src/serving/feature_schema.json"
DASHBOARD_PATH = ROOT / "src/monitoring/dashboard.html"

with SCHEMA_PATH.open(encoding="utf-8") as file:
    schema = json.load(file)

FEATURE_COLUMNS = schema["feature_columns"]
SAMPLE = schema["sample"]
THRESHOLD = schema.get("threshold", 0.85)

model = xgb.XGBClassifier()
model.load_model(str(MODEL_PATH))

ensemble_models: list[xgb.XGBClassifier] = []
if ENSEMBLE_DIR.is_dir():
    for idx in range(1, 6):
        member_path = ENSEMBLE_DIR / f"ensemble_{idx}.json"
        if member_path.is_file():
            member = xgb.XGBClassifier()
            member.load_model(str(member_path))
            ensemble_models.append(member)

monitoring_engine = MonitoringAndInterventionEngine(
    root=ROOT,
    config=MonitoringConfig(base_threshold=float(THRESHOLD)),
)


# ==================================================
# 2. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Predictive Maintenance API",
    description=(
        "Predicts machine failure risk using engineered telemetry features "
        "with integrated sensor drift detection, uncertainty estimation, "
        "calibration monitoring, and automated interventions."
    ),
    version="2.0.0",
)


# ==================================================
# 3. PROMETHEUS METRICS
# ==================================================

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "HTTP request latency in seconds",
    ["endpoint"],
)

PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total model predictions",
    ["result"],
)

REQUEST_ERRORS = Counter(
    "api_errors_total",
    "Total failed API requests",
)

PREDICTION_PROBABILITY = Histogram(
    "model_prediction_probability",
    "Distribution of predicted failure probabilities",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)

FAILURE_RATE_GAUGE = Gauge(
    "model_failure_rate_current",
    "Rolling failure prediction rate (last 100 predictions)",
)

# Student 1-4 MLOps Monitoring & Intervention Metrics
SENSOR_PSI_GAUGE = Gauge(
    "mlops_sensor_psi",
    "Population Stability Index (PSI) per sensor",
    ["sensor"],
)

SENSOR_KL_GAUGE = Gauge(
    "mlops_sensor_kl_divergence",
    "KL divergence (nats) per sensor vs reference baseline",
    ["sensor"],
)

PREDICTIVE_ENTROPY_HIST = Histogram(
    "mlops_predictive_entropy",
    "Distribution of binary predictive entropy scores",
    buckets=[0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0],
)

ROLLING_ENTROPY_GAUGE = Gauge(
    "mlops_rolling_mean_entropy",
    "Rolling mean predictive entropy across recent predictions",
)

ENSEMBLE_UNCERTAINTY_GAUGE = Gauge(
    "mlops_rolling_ensemble_uncertainty",
    "Rolling mean ensemble disagreement std across recent predictions",
)

CALIBRATION_ECE_GAUGE = Gauge(
    "mlops_calibration_ece",
    "Expected Calibration Error (ECE-10) from live feedback or baseline",
)

CALIBRATION_BRIER_GAUGE = Gauge(
    "mlops_calibration_brier",
    "Brier score from live feedback or baseline",
)

ACTIVE_ALERTS_GAUGE = Gauge(
    "mlops_active_alerts_count",
    "Number of unacknowledged monitoring alerts",
)

ALERT_SEVERITY_GAUGE = Gauge(
    "mlops_alert_active",
    "1 if monitoring severity matches label, else 0",
    ["severity"],
)

SAFE_MODE_GAUGE = Gauge(
    "mlops_model_safe_mode",
    "1 if automated Safe Mode intervention is active, else 0",
)

INTERVENTION_COUNT = Counter(
    "mlops_interventions_total",
    "Total automated and manual MLOps interventions",
    ["action"],
)

HUMAN_REVIEW_COUNT = Counter(
    "mlops_human_review_escalations_total",
    "Total predictions escalated for human review due to high uncertainty",
)

RETRAINING_TRIGGER_COUNT = Counter(
    "mlops_retraining_triggers_total",
    "Total automated or manual retraining triggers emitted",
)

_recent_predictions: list[int] = []
_synced_interventions_count = 0
_synced_retrain_count = 0


def _sync_prometheus_metrics(status: dict) -> None:
    """Synchronize Prometheus gauges and counters with MonitoringAndInterventionEngine."""
    global _synced_interventions_count, _synced_retrain_count

    drift_sensors = status.get("drift", {}).get("sensors", {})
    for sensor in SENSORS:
        sdata = drift_sensors.get(sensor, {})
        SENSOR_PSI_GAUGE.labels(sensor=sensor).set(float(sdata.get("psi", 0.0)))
        SENSOR_KL_GAUGE.labels(sensor=sensor).set(float(sdata.get("kl_divergence", 0.0)))

    unc = status.get("uncertainty", {})
    ROLLING_ENTROPY_GAUGE.set(float(unc.get("mean_predictive_entropy", 0.0)))
    ens_mean = unc.get("mean_ensemble_uncertainty")
    ENSEMBLE_UNCERTAINTY_GAUGE.set(float(ens_mean) if ens_mean is not None else 0.0)

    live_cal = status.get("live_calibration", {})
    if int(live_cal.get("count", 0)) > 0:
        CALIBRATION_ECE_GAUGE.set(float(live_cal.get("ece", 0.0)))
        CALIBRATION_BRIER_GAUGE.set(float(live_cal.get("brier_score", 0.0)))
    else:
        cal_regimes = (
            status.get("benchmarks", {})
            .get("calibration_summary", {})
            .get("calibration_by_regime", [])
        )
        normal_cal = next((r for r in cal_regimes if r.get("regime") == "normal"), None)
        if normal_cal:
            CALIBRATION_ECE_GAUGE.set(float(normal_cal.get("ece_10", 0.0)))
            CALIBRATION_BRIER_GAUGE.set(float(normal_cal.get("brier_score", 0.0)))

    ACTIVE_ALERTS_GAUGE.set(int(status.get("alerts", {}).get("active_count", 0)))
    sev = status.get("system_severity", "NORMAL")
    for level in ("NORMAL", "WARNING", "CRITICAL"):
        ALERT_SEVERITY_GAUGE.labels(severity=level).set(1 if sev == level else 0)

    runtime = status.get("runtime", {})
    SAFE_MODE_GAUGE.set(1 if runtime.get("safe_mode_active", False) else 0)
    FAILURE_RATE_GAUGE.set(float(runtime.get("rolling_failure_rate", 0.0)))

    # Increment counters for newly recorded retraining & intervention actions
    total_retrains = int(runtime.get("retraining_triggers_count", 0))
    if total_retrains > _synced_retrain_count:
        RETRAINING_TRIGGER_COUNT.inc(total_retrains - _synced_retrain_count)
        _synced_retrain_count = total_retrains

    recent_actions = status.get("interventions", {}).get("recent_actions", [])
    total_interventions = int(runtime.get("interventions_triggered", 0))
    if total_interventions > _synced_interventions_count:
        delta = total_interventions - _synced_interventions_count
        for act in recent_actions[:delta]:
            INTERVENTION_COUNT.labels(action=act.get("action", "UNKNOWN")).inc()
        _synced_interventions_count = total_interventions


_sync_prometheus_metrics(monitoring_engine.get_status())


# ==================================================
# 4. REQUEST MONITORING MIDDLEWARE
# ==================================================

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = None

    try:
        response = await call_next(request)
        return response

    finally:
        endpoint = request.url.path

        # Exclude Prometheus scrapes from application metrics.
        if endpoint != "/metrics":
            status = (
                str(response.status_code)
                if response is not None
                else "500"
            )

            REQUEST_COUNT.labels(
                method=request.method,
                endpoint=endpoint,
                status=status,
            ).inc()

            REQUEST_LATENCY.labels(
                endpoint=endpoint,
            ).observe(
                time.perf_counter() - start_time
            )

            if response is None or response.status_code >= 400:
                REQUEST_ERRORS.inc()


# ==================================================
# 5. REQUEST SCHEMAS
# ==================================================

class PredictionRequest(BaseModel):
    features: dict[str, float]


class DriftSimulationRequest(BaseModel):
    scenario: str = Field(
        default="combined_shift",
        pattern="^(normal|mean_shift|variance_shift|combined_shift)$",
    )
    n_samples: int = Field(default=120, ge=20, le=500)
    target_sensor: str = Field(default="vibration")


class SafeModeRequest(BaseModel):
    enabled: bool
    reason: str = "Manual operator override"


class FeedbackRequest(BaseModel):
    y_true: int = Field(ge=0, le=1)
    y_prob: float = Field(ge=0.0, le=1.0)


class RetrainRequest(BaseModel):
    reason: str = "Manual retraining request"


# ==================================================
# 6. API ENDPOINTS
# ==================================================

@app.get("/")
def root():
    return {
        "message": "Predictive Maintenance API is running",
        "dashboard": "/dashboard",
        "monitoring_status": "/monitoring/status",
    }


@app.get("/health")
def health():
    status = monitoring_engine.get_status()
    return {
        "status": "healthy",
        "model": "xgboost_baseline",
        "ensemble_members": len(ensemble_models),
        "features": len(FEATURE_COLUMNS),
        "system_severity": status["system_severity"],
        "safe_mode_active": status["runtime"]["safe_mode_active"],
        "active_alerts": status["alerts"]["active_count"],
    }


@app.get("/sample")
def sample():
    return {
        "features": SAMPLE
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    received = set(request.features)
    expected = set(FEATURE_COLUMNS)

    # Validate feature names.
    missing = sorted(expected - received)
    extra = sorted(received - expected)

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "extra_features": extra,
            },
        )

    try:
        # Preserve the feature order used during training.
        row = pd.DataFrame(
            [
                [
                    request.features[column]
                    for column in FEATURE_COLUMNS
                ]
            ],
            columns=FEATURE_COLUMNS,
        )

        probability = float(
            model.predict_proba(row)[0, 1]
        )
        ensemble_probs = (
            [float(member.predict_proba(row)[0, 1]) for member in ensemble_models]
            if ensemble_models
            else None
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    monitored = monitoring_engine.process_prediction(
        features=request.features,
        raw_probability=probability,
        base_threshold=THRESHOLD,
        ensemble_probabilities=ensemble_probs,
    )

    predicted_failure = bool(monitored["predicted_failure"])

    # Record prediction outcome.
    PREDICTION_COUNT.labels(
        result=(
            "failure"
            if predicted_failure
            else "no_failure"
        )
    ).inc()

    PREDICTION_PROBABILITY.observe(probability)
    PREDICTIVE_ENTROPY_HIST.observe(float(monitored["predictive_entropy"]))

    if monitored["human_review_required"]:
        HUMAN_REVIEW_COUNT.inc()
        INTERVENTION_COUNT.labels(action="ESCALATE_HUMAN_REVIEW").inc()

    # Update rolling failure rate gauge (last 100 predictions).
    _recent_predictions.append(int(predicted_failure))
    if len(_recent_predictions) > 100:
        _recent_predictions.pop(0)
    FAILURE_RATE_GAUGE.set(
        sum(_recent_predictions) / len(_recent_predictions)
    )

    _sync_prometheus_metrics(monitoring_engine.get_status())
    return monitored


# ==================================================
# 7. STUDENT 4 MONITORING & INTERVENTION ENDPOINTS
# ==================================================

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    if not DASHBOARD_PATH.is_file():
        raise HTTPException(status_code=404, detail="Monitoring dashboard file not found")
    return HTMLResponse(content=DASHBOARD_PATH.read_text(encoding="utf-8"))


@app.get("/monitoring/status")
def monitoring_status():
    status = monitoring_engine.get_status()
    _sync_prometheus_metrics(status)
    return status


@app.get("/monitoring/alerts")
def monitoring_alerts(active_only: bool = False):
    alerts = monitoring_engine.get_alerts(active_only=active_only)
    return {
        "active_only": active_only,
        "count": len(alerts),
        "alerts": alerts,
    }


@app.post("/monitoring/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: str):
    ok = monitoring_engine.acknowledge_alert(alert_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    status = monitoring_engine.get_status()
    _sync_prometheus_metrics(status)
    return {"acknowledged": True, "alert_id": alert_id, "active_alerts": status["alerts"]["active_count"]}


@app.post("/monitoring/interventions/simulate-drift")
def simulate_drift(request: DriftSimulationRequest):
    try:
        status = monitoring_engine.simulate_drift(
            scenario=request.scenario,
            n_samples=request.n_samples,
            target_sensor=request.target_sensor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _sync_prometheus_metrics(status)
    return status


@app.post("/monitoring/interventions/safe-mode")
def toggle_safe_mode(request: SafeModeRequest):
    res = monitoring_engine.set_safe_mode(enabled=request.enabled, reason=request.reason)
    _sync_prometheus_metrics(monitoring_engine.get_status())
    return res


@app.post("/monitoring/interventions/reset")
def reset_monitoring():
    status = monitoring_engine.reset()
    _sync_prometheus_metrics(status)
    return status


@app.post("/monitoring/feedback")
def record_feedback(request: FeedbackRequest):
    cal = monitoring_engine.record_feedback(y_true=request.y_true, y_prob=request.y_prob)
    _sync_prometheus_metrics(monitoring_engine.get_status())
    return cal


@app.post("/monitoring/retrain")
def trigger_retrain(request: RetrainRequest):
    event = monitoring_engine.trigger_retraining_manual(reason=request.reason)
    _sync_prometheus_metrics(monitoring_engine.get_status())
    return event


# ==================================================
# 8. PROMETHEUS METRICS ENDPOINT
# ==================================================

@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
