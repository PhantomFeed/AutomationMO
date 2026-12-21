FROM apache/airflow:2.10.5-python3.11

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN install -d -o airflow -g 0 /workspace /workspace/runtime
USER airflow
WORKDIR /workspace
COPY --chown=airflow:0 requirements.txt .
RUN python -m venv /home/airflow/mlenv \
    && /home/airflow/mlenv/bin/pip install --no-cache-dir -r requirements.txt \
    && /home/airflow/mlenv/bin/python -c "import lightgbm; from pycaret.classification import ClassificationExperiment"
COPY --chown=airflow:0 pipeline.py app.py experiment.py reporting.py check_airflow.py ./
COPY --chown=airflow:0 dags ./dags
