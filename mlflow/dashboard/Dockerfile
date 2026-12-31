# Build from ml-platform/:  docker build -f deployment/dashboard/Dockerfile -t product-classifier-dashboard .
# Read-only dashboard: needs MLflow access only (no torch / GPU).
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir "streamlit>=1.40" "mlflow>=3,<4" "pandas>=2.0" "pyarrow>=15" "numpy>=1.24" "pyyaml>=6"
COPY configs ./configs
COPY src ./src
ENV PYTHONPATH=/app/src MLFLOW_TRACKING_URI=http://mlflow:5000
EXPOSE 8501
CMD ["streamlit", "run", "src/ml_platform/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
