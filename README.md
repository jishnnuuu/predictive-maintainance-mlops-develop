
# Predictive Maintenance MLOps

An end-to-end MLOps pipeline that predicts machine failures 24 hours in advance using the **Microsoft Azure Predictive Maintenance** dataset. Demonstrates every layer of a production-grade ML system: data versioning, experiment tracking, containerisation, orchestration, and monitoring.

---

## Table of Contents

1. [Project Goal](#1-project-goal)
2. [Dataset](#2-dataset)
3. [Architecture Overview](#3-architecture-overview)
4. [MLOps Stack](#4-mlops-stack)
5. [Repository Layout](#5-repository-layout)
6. [Quick Start — Local Setup](#6-quick-start--local-setup)
7. [Reproducing the Full Pipeline](#7-reproducing-the-full-pipeline)
8. [Running the API](#8-running-the-api)
9. [Monitoring with Prometheus & Grafana](#9-monitoring-with-prometheus--grafana)
10. [Experiment Tracking with MLflow](#10-experiment-tracking-with-mlflow)
11. [Kubernetes Deployment](#11-kubernetes-deployment)
12. [CI/CD with GitHub Actions](#12-cicd-with-github-actions)
13. [Running Tests](#13-running-tests)
14. [Model Results](#14-model-results)
15. [Uncertainty, Drift, and Calibration](#15-uncertainty-drift-and-calibration)
16. [Pipeline Parameters](#16-pipeline-parameters)

---

## 1. Project Goal

> **For every machine and every hour, predict whether that machine will experience a failure within the next 24 hours.**

Early warning enables maintenance teams to act before a breakdown occurs, reducing downtime and repair cost.

---

## 2. Dataset

**Source:** [Microsoft Azure Predictive Maintenance — Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)

Download the dataset and place all five CSV files in `data/raw/`:

```
data/raw/
├── PdM_telemetry.csv   # hourly sensor readings (volt, rotate, pressure, vibration)
├── PdM_errors.csv      # 5 error types logged at event time
├── PdM_maint.csv       # component replacement records
├── PdM_failures.csv    # actual failure events (ground truth)
└── PdM_machines.csv    # machine metadata (model type, age)
```

| Attribute | Value |
|---|---|
| Machines | 100 |
| Time span | Jan 2015 – Jan 2016 (hourly) |
| Raw rows | 876,100 |
| Feature rows (after engineering) | 871,400 |
| Positive label rate | ~1.96% (class-imbalanced) |

---

## 3. Architecture Overview

```
Raw CSVs  ──►  DVC prepare  ──►  DVC features  ──►  DVC train  ──►  DVC evaluate
                                                         │
                                                    ┌────▼────┐
                                                    │ MLflow  │
                                                    │Tracking │
                                                    └────┬────┘
                                                         │
                                                    ┌────▼────┐      ┌─────────────┐
                                                    │ FastAPI │◄─────│ Docker      │
                                                    │   API   │      │ Compose /   │
                                                    └────┬────┘      │ Kubernetes  │
                                                         │           └─────────────┘
                                              ┌──────────▼──────────┐
                                              │  /metrics endpoint  │
                                              └──────────┬──────────┘
                                                         │
                                              ┌──────────▼──────────┐
                                              │    Prometheus        │
                                              └──────────┬──────────┘
                                                         │
                                              ┌──────────▼──────────┐
                                              │      Grafana         │
                                              └─────────────────────┘
```

---

## 4. MLOps Stack

| Tool | Role |
|---|---|
| **DVC** | Pipeline reproducibility, data & model versioning |
| **MLflow** | Experiment tracking — params, metrics, artifacts for all 3 models |
| **Docker + Compose** | Containerise API + Prometheus + Grafana as a single stack |
| **FastAPI** | Async prediction REST API with Pydantic v2 validation |
| **Prometheus** | Pull-based metrics scraping from `/metrics` every 5 s |
| **Grafana** | Pre-provisioned dashboard wired to Prometheus |
| **GitHub Actions** | Lint → test → DVC pipeline → Docker build on every push |
| **Kubernetes** | Deployment, Service, and HPA manifests for production |
| **pytest + ruff** | Unit tests and linting |
| **Bootstrap / perturbation analysis** | Error-ranking uncertainty estimates and drift evaluation |
| **Calibration analysis** | ECE/MCE/ACE, Brier/NLL, reliability bins, and post-hoc calibration |

---

## 5. Repository Layout

```
.
├── .github/workflows/pipeline.yml   # CI/CD pipeline
├── data/
│   ├── raw/                         # Raw CSVs (git-ignored, DVC-tracked)
│   ├── processed/                   # machine_hourly.csv (DVC output)
│   └── features/                    # baseline_features.csv (DVC output)
├── k8s/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── hpa.yaml
├── metrics/                         # JSON metrics files (DVC outputs)
├── models/                          # Trained model files (DVC outputs)
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       └── provisioning/
├── src/
│   ├── data/
│   │   └── prepare.py               # DVC stage: prepare
│   ├── features/
│   │   └── build_features.py        # DVC stage: features
│   ├── models/
│   │   ├── train.py                 # DVC stage: train (XGBoost)
│   │   ├── train_lstm.py            # DVC stage: train_lstm
│   │   ├── train_transformer.py     # DVC stage: train_transformer
│   │   └── evaluate.py              # DVC stage: evaluate
│   ├── uncertainty/
│   │   ├── entropy.py               # Predictive entropy
│   │   ├── perturbation.py          # Perturbed-feature stability
│   │   ├── ensemble.py             # Independent ensemble disagreement
│   │   ├── bootstrap_ensemble.py   # Machine-level bootstrap ensembles
│   │   ├── drift.py                # Controlled drift evaluation
│   │   ├── sensor_distribution_divergence.py
│   │   ├── combine_drift_results.py
│   │   ├── export_student_handoff.py
│   │   └── student3_calibration_eval.py
│   └── serving/
│       ├── app.py                   # FastAPI application
│       ├── feature_schema.json      # Feature list + serving threshold
│       └── export_schema.py
├── tests/
│   ├── test_pipeline.py             # Unit tests
│   └── create_ci_dataset.py         # Synthetic data for CI
├── docker-compose.yml
├── Dockerfile
├── dvc.yaml                         # DVC pipeline definition
├── dvc.lock                         # DVC pipeline lock file
├── params.yaml                      # All configurable parameters
├── requirements.txt
├── requirements-dev.txt
└── requirements-serving.txt
```

---

## 6. Quick Start — Local Setup

### Prerequisites

- Python 3.11
- Git
- Docker + Docker Compose
- `brew install libomp` (macOS only — required by XGBoost)

### Step 1 — Clone and create virtual environment

```bash
git clone <repo-url>
cd predictive-maintainance-mlops

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

### Step 2 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3 — Add the raw dataset

Download from [Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance) and place the five CSV files in `data/raw/`:

```bash
mkdir -p data/raw
# Copy PdM_telemetry.csv, PdM_errors.csv, PdM_maint.csv,
#         PdM_failures.csv, PdM_machines.csv  →  data/raw/
```

---

## 7. Reproducing the Full Pipeline

Run all stages in order, or use `dvc repro` once a DVC remote is configured.

### Option A — Run each stage manually

```bash
# Stage 1: prepare — merge tables, create 24h failure labels
python -m src.data.prepare

# Stage 2: features — rolling stats, error counts, maintenance features
python -m src.features.build_features

# Stage 3: train XGBoost + log to MLflow
python -m src.models.train

# Stage 4: evaluate — write metrics/baseline_metrics.json
python -m src.models.evaluate

# Stage 5: train LSTM  (~30 min on CPU)
python -m src.models.train_lstm

# Stage 6: train Transformer  (~30 min on CPU)
python -m src.models.train_transformer
```

### Option B — DVC repro (after configuring a remote)

```bash
# Configure a local DVC remote (example — use S3/GCS in production)
dvc remote add -d myremote /tmp/dvc-remote
dvc push                    # push data/models to remote

# Reproduce the full pipeline (only re-runs changed stages)
dvc repro

# Compare metrics across runs
dvc metrics show
dvc metrics diff
```

### All configurable parameters live in `params.yaml`

```yaml
data:
  prediction_horizon_hours: 24   # label window

split:
  train_end:       "2015-08-31 23:00:00"
  validation_end:  "2015-10-31 23:00:00"
  test_end:        "2015-12-31 23:00:00"

models:
  baseline:
    n_estimators: 300
    max_depth:    6
    learning_rate: 0.05
  sequence:
    window_hours: 24
    hidden_size:  64
    num_layers:   2
  transformer:
    window_hours: 24
    d_model: 64
    nhead:   4
    num_layers: 2

training:
  batch_size: 256
  epochs:     10
  learning_rate: 0.0001
  early_stopping_patience: 3
```

---

## 8. Running the API

### Locally (no Docker)

```bash
source .venv/bin/activate
uvicorn src.serving.app:app --host 127.0.0.1 --port 8000 --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive Swagger UI.

### API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service info |
| `GET` | `/health` | Health check — model name + feature count |
| `GET` | `/sample` | Example request payload |
| `POST` | `/predict` | Predict failure probability |
| `GET` | `/metrics` | Prometheus metrics |

### Example prediction request

```bash
# Get a valid sample payload
curl http://127.0.0.1:8000/sample

# Send a prediction
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "volt": 174.1, "rotate": 489.2, "pressure": 91.9, "vibration": 32.3,
      "age": 18.0,
      "volt_mean_6h": 178.4, "volt_std_6h": 8.1,
      ...
    }
  }'

# Response
{
  "failure_probability": 0.000003,
  "predicted_failure": false,
  "threshold": 0.89
}
```

---

## 9. Monitoring with Prometheus & Grafana

### Start the full observability stack

```bash
docker compose up -d
```

This starts three containers:

| Service | URL | Credentials |
|---|---|---|
| FastAPI API | http://127.0.0.1:8000 | — |
| Prometheus | http://127.0.0.1:9090 | — |
| Grafana | http://127.0.0.1:3000 | admin / admin |

### Grafana dashboard

A pre-provisioned dashboard (**Predictive Maintenance Monitoring**) is automatically loaded. It shows:

- API requests per second
- Total predictions (failure vs no-failure)
- Prediction distribution (pie chart)
- Average API latency (histogram)
- API error count

### Stop the stack

```bash
docker compose down
```

### Prometheus metrics exposed

| Metric | Type | Description |
|---|---|---|
| `api_requests_total` | Counter | Requests by method, endpoint, status |
| `api_request_latency_seconds` | Histogram | Request latency by endpoint |
| `model_predictions_total` | Counter | Predictions by result (failure / no_failure) |
| `api_errors_total` | Counter | Total failed requests |

---

## 10. Experiment Tracking with MLflow

All three models log to the same `predictive-maintenance` experiment.

```bash
# Launch the MLflow UI
mlflow ui --host 127.0.0.1 --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

Each run logs:

- **Params:** model type, hyperparameters, class weights
- **Metrics:** PR-AUC, Precision, Recall, F1 (validation + test)
- **Artifacts:** model file, feature names, metrics JSON
- **Training history:** per-epoch loss and val PR-AUC (LSTM/Transformer)

### Compare runs from the CLI

```bash
mlflow experiments search --experiment-name predictive-maintenance
```

---

## 11. Kubernetes Deployment

### Prerequisites

- kubectl
- A local cluster: [minikube](https://minikube.sigs.k8s.io/) or [kind](https://kind.sigs.k8s.io/)

### Build and load the image

```bash
# Build
docker build -t predictive-maintenance-api:latest .

# Load into minikube
minikube image load predictive-maintenance-api:latest
```

### Deploy

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml

# Verify
kubectl get pods
kubectl get svc predictive-maintenance-api
```

### Access the API

```bash
# minikube
minikube service predictive-maintenance-api --url

# kind / bare cluster
kubectl port-forward svc/predictive-maintenance-api 8000:80
# then open http://127.0.0.1:8000
```

### HPA — Horizontal Pod Autoscaler

The HPA scales the deployment between **2 and 6 replicas** based on:
- CPU utilisation > 70%
- Memory utilisation > 80%

---

## 12. CI/CD with GitHub Actions

The workflow file at [`.github/workflows/pipeline.yml`](.github/workflows/pipeline.yml) runs on every push and pull request to `main`.

### Pipeline stages

```
push to main
     │
     ▼
┌─────────┐    ┌──────────┐    ┌─────────────────┐    ┌──────────────┐
│  lint   │───►│  tests   │───►│  DVC pipeline   │───►│ Docker build │
│ (ruff)  │    │ (pytest) │    │  (XGBoost only) │    │ + smoke test │
└─────────┘    └──────────┘    └─────────────────┘    └──────────────┘
```

1. **Lint** — `ruff check src/`
2. **Test** — `pytest tests/ -v`
3. **Train** — runs prepare → features → train → evaluate with a synthetic CI dataset
4. **Docker** — builds the image and runs a live `/health` smoke test

> **Note:** LSTM and Transformer are excluded from CI to keep the job under 10 minutes. Run them locally for full training.

---

## 13. Running Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

The test suite covers:

- Label creation correctness (no leakage, correct 24h window)
- Feature engineering (rolling stats are strictly backward-looking)
- Threshold search (valid range, returns float)
- API endpoints (`/health`, `/sample`, `/predict`, `/metrics`)
- Missing-feature validation (422 on incomplete request)

---

## 14. Model Results

All results are on the **held-out test set** (Nov–Dec 2015).

| Model | PR-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|
| **XGBoost** ✅ serving | 0.9998 | 0.9981 | 0.9966 | 0.9974 | 0.89 |
| LSTM (10 epochs) | 0.8129 | 0.6774 | 0.8188 | 0.7414 | 0.98 |
| Transformer (10 epochs) | 0.9768 | 0.9242 | 0.9369 | 0.9305 | 0.96 |

> XGBoost dominates on this tabular dataset. Deep models benefit from their ability to model temporal dynamics but require full training to reach competitive performance.

The optimal threshold is automatically determined on the validation set and written to `src/serving/feature_schema.json` — the API reads it at startup, so no manual updates are needed after retraining.

---

## 15. Uncertainty, Drift, and Calibration

The project now includes a separate uncertainty and calibration study after the baseline model training/evaluation stages. It treats uncertainty as an error-ranking signal: the goal is to identify predictions that may be wrong, not to produce a second failure probability.

### Uncertainty estimation

The scripts in [`src/uncertainty/`](src/uncertainty) evaluate four uncertainty signals:

| Signal | Method | Interpretation |
|---|---|---|
| Predictive entropy | `-p log(p) - (1-p)log(1-p)` | High when a prediction probability is close to 0.5 |
| Perturbation vote entropy | Repeat sensor perturbations and measure disagreement among predicted classes | High when small sensor changes change the predicted class |
| Probability standard deviation | Repeat perturbed-feature inference and measure probability variation | Captures sensitivity even when the predicted class remains unchanged |
| Ensemble disagreement | Train bootstrap XGBoost ensembles and measure probability disagreement | High when independently trained models assign different probabilities |

Perturbation experiments rebuild engineered features from noisy raw sensor values. The main perturbation strength is `0.20`, with 10 repetitions per observation. Independent models are trained with machine-level bootstrap samples.

On the validation set, ensemble disagreement was the strongest error-ranking signal:

| Method | AUROC | AUPRC |
|---|---:|---:|
| Predictive entropy | 0.9984 | 0.0357 |
| Vote entropy (`s = 0.20`) | 0.6140 | 0.0660 |
| Probability standard deviation (`s = 0.20`) | 0.9950 | 0.0989 |
| Ensemble disagreement | **0.9992** | **0.1040** |

These metrics rank incorrect baseline predictions, which are rare; therefore AUPRC is an important complement to AUROC.

### Controlled sensor drift

The drift study keeps the trained XGBoost model fixed and changes only the sensor distribution. Synthetic vibration scenarios compare:

- Normal / baseline
- Mean shift
- Variance shift
- Combined mean and variance shift

Distribution shift is measured with histogram-based KL divergence and Jensen-Shannon divergence (JSD):

| Scenario | KL divergence (nats) | JSD (bits) |
|---|---:|---:|
| Normal | 0.000000 | 0.000000 |
| Mean shift | 0.132499 | 0.045340 |
| Variance shift | 0.118294 | 0.048284 |
| Combined shift | 0.234177 | 0.094184 |

Combined drift produced the largest distribution divergence and the highest baseline error impact: 22 errors under combined shift versus 12 under normal conditions. Probability standard deviation was the strongest perturbation-based AUPRC signal across drift scenarios.

### Probability calibration

The Student 3 evaluation covers 585,600 predictions across 100 machines and Nov–Dec 2015. There are 65 prediction errors: 30 false positives and 35 false negatives, for an overall error rate of 1.11%. Uncertainty error detection, calibration, and post-hoc calibration are evaluated across normal, mean-shift, variance-shift, and combined-shift regimes.

| Regime | Accuracy | ECE-10 | Brier | NLL |
|---|---:|---:|---:|---:|
| Normal | 99.9918% | 0.000239 | 0.000195 | 0.000720 |
| Mean shift | 99.9877% | 0.000361 | 0.000254 | 0.000910 |
| Variance shift | 99.9911% | 0.000258 | 0.000192 | 0.000718 |
| Combined shift | 99.9850% | 0.000468 | 0.000329 | 0.001159 |
| Overall | 99.9889% | 0.000331 | 0.000243 | 0.000877 |

ECE-10 increased by 51.1% under mean shift and 95.5% under combined shift relative to normal. The combined regime also increased the Brier score by 68.4% and NLL by 61.1%. Because the dataset is highly imbalanced, MCE can remain much larger than ECE: MCE captures the worst calibration bin, while ECE averages calibration gaps across bins.

### Out-of-sample post-hoc calibration

Temperature scaling and Platt scaling were fit only on normal-regime data from machines 1–50, then evaluated on held-out machines 51–100 across all four regimes.

- Temperature scaling: temperature `T = 0.924`
- Platt scaling: `a = 1.134`, `b = -1.941`

Platt scaling reduced held-out ECE by approximately 54–61% and held-out Brier score by approximately 57–59% across the drifted regimes. It improved calibration while retaining a measurable drift signal: combined-shift ECE remained 0.000333 versus 0.000210 under normal conditions after calibration.

### Operational starting points

The evaluated ensemble threshold of `0.01` captured 64 of 65 errors (98.5%) while flagging 0.33% of predictions. The threshold can serve as an initial monitoring rule, but it is not a universally validated production threshold; prevalence and drift patterns should be reassessed as production data changes.

Recommended monitoring signals:

- Ensemble uncertainty exceedance rate
- Predictive entropy trend
- ECE-10 trend
- Brier score and NLL trends
- Normal-vs-drift regime comparisons

### Reproduce and inspect uncertainty outputs

```bash
# Export the drifted prediction handoff for uncertainty evaluation
python -m src.uncertainty.export_student_handoff

# Run uncertainty and calibration evaluation
python -m src.uncertainty.student3_calibration_eval

# Combine distribution divergence with drift performance
python -m src.uncertainty.combine_drift_results
python -m src.uncertainty.plot_combined_drift_results
```

Key result locations:

| Artifact | Location |
|---|---|
| Handoff predictions | `results/student_handoff_inputs.csv` |
| Entropy and ensemble metrics | `results/entropy_metrics.json`, `results/ensemble_validation_metrics.json` |
| Perturbation sensitivity | `results/perturbation_validation.csv` |
| Drift bootstrap summaries | `results/drift_summary.csv`, `results/drift_bootstrap_summary.csv` |
| Sensor divergence | `results/distribution_shift/sensor_distribution_divergence.csv` |
| Combined drift plots and CSV | `results/distribution_shift/` |
| Student 3 calibration summary | `src/uncertainty/outputs/student3_summary.json` |
| Calibration and threshold CSVs | `src/uncertainty/outputs/` |
| Reliability and post-hoc figures | `src/uncertainty/outputs/figures/` |

The uncertainty study is descriptive and evaluation-oriented. Uncertainty scores should be used to trigger review or monitoring, not as guarantees that any individual prediction is wrong.

---

## 16. Pipeline Parameters

All parameters are in [`params.yaml`](params.yaml). Changing any value and running `dvc repro` (or the relevant stage manually) will re-run only the affected downstream stages.

| Parameter | Default | Effect |
|---|---|---|
| `data.prediction_horizon_hours` | 24 | Redefines the label window |
| `data.history_hours` | 48 | Minimum observations needed per machine |
| `features.rolling_windows` | [6, 12, 24, 48] | Rolling window sizes for telemetry stats |
| `features.error_window_hours` | 24 | Error count lookback |
| `models.baseline.*` | XGBoost hyperparams | Affects train + evaluate stages |
| `models.sequence.*` | LSTM architecture | Affects train_lstm stage |
| `models.transformer.*` | Transformer architecture | Affects train_transformer stage |
| `training.epochs` | 10 | Deep model training budget |
| `training.early_stopping_patience` | 3 | Stop if val PR-AUC doesn't improve |
| `split.*` | 2015 date boundaries | Affects all train + evaluate stages |

demo

