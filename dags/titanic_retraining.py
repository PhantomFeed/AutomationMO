import json
import os
import subprocess
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.operators.python import get_current_context


ROOT = Path(os.environ.get("PIPELINE_ROOT", "/workspace"))
PYTHON = os.environ.get("PIPELINE_PYTHON", "/home/airflow/mlenv/bin/python")
RUNTIME = Path(os.environ.get("PIPELINE_RUNTIME", ROOT / "runtime"))


def pipeline(step, *args):
    subprocess.run([PYTHON, str(ROOT / "pipeline.py"), step, *args], cwd=ROOT, check=True)


@dag(
    dag_id="titanic_drift_retraining",
    description="Check PSI and register an offline-validated PyCaret candidate",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    params={"batch": Param("drifted", type="string", enum=["stable", "drifted"])},
    default_args={"retries": 1},
    tags=["titanic", "mlops"],
)
def retraining():
    @task
    def prepare():
        pipeline("prepare")

    @task.short_circuit
    def detect_drift():
        context = get_current_context()
        run_key = str(context["dag_run"].id)
        pipeline("check", "--batch", context["params"]["batch"], "--run-id", run_key)
        result = json.loads((RUNTIME / "runs" / run_key / "drift.json").read_text(encoding="utf-8"))
        return result["retrain"]

    @task
    def automl():
        pipeline("train", "--run-id", str(get_current_context()["dag_run"].id))

    @task
    def registry():
        pipeline("register", "--run-id", str(get_current_context()["dag_run"].id))

    prepare() >> detect_drift() >> automl() >> registry()


retraining()
