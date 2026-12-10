FROM python:3.11-slim

WORKDIR /app

# Install the runtime library required by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Copy application, monitoring module, benchmark summaries, and trained model
COPY src/serving/ src/serving/
COPY src/monitoring/ src/monitoring/
COPY results/drift_summary.csv results/drift_summary.csv
COPY results/distribution_shift/ results/distribution_shift/
COPY results/monitoring/student3_cached_summary.json results/monitoring/student3_cached_summary.json
COPY models/xgboost_baseline.json models/xgboost_baseline.json

# Expose the API port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]