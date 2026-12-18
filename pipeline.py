import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from urllib.request import urlretrieve

os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("PIPELINE_RUNTIME", ROOT / "runtime")).resolve()
DATA = RUNTIME / "data"
REGISTRY = "titanic-survival"
SEED = 42
TARGET = "survived"
NUMERIC = ["pclass", "age", "sibsp", "parch", "fare"]
FEATURES = NUMERIC + ["embarked"]
DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DRIFT_THRESHOLD = float(os.environ.get("DRIFT_THRESHOLD", "0.20"))
MIN_OFFLINE_F1 = float(os.environ.get("MIN_OFFLINE_F1", "0.45"))
MAX_OFFLINE_F1_LOSS = float(os.environ.get("MAX_OFFLINE_F1_LOSS", "0.10"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def connect():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(RUNTIME / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def latest(client, stage):
    try:
        versions = client.get_latest_versions(REGISTRY, stages=[stage])
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    return versions[0] if versions else None


def load_version(version):
    return mlflow.sklearn.load_model(f"models:/{REGISTRY}/{version}")


def save_run_model(model, example):
    signature = infer_signature(example, model.predict(example))
    return mlflow.sklearn.log_model(
        model, "model", signature=signature, input_example=example.head(3)
    ).model_uri


def register_run(client, run_id, uri, stage, tags):
    try:
        versions = client.search_model_versions(f"name = '{REGISTRY}'")
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        versions = []
    version = next((item for item in versions if item.run_id == run_id), None)
    if version is None:
        version = mlflow.register_model(uri, REGISTRY, tags=tags)
    if version.current_stage in {"None", stage} and version.current_stage != stage:
        client.transition_model_version_stage(
            REGISTRY, version.version, stage, archive_existing_versions=True
        )
    return str(version.version)


def prepare_data():
    DATA.mkdir(parents=True, exist_ok=True)
    raw = DATA / "titanic.csv"
    if not raw.exists():
        temporary = raw.with_suffix(".tmp")
        urlretrieve(DATA_URL, temporary)
        temporary.replace(raw)
    data = pd.read_csv(raw)[FEATURES + [TARGET]]
    data["embarked"] = data["embarked"].fillna("unknown")
    stratify = data[TARGET].astype(str) + "-" + data["pclass"].astype(str)
    past, rest = train_test_split(data, test_size=0.6, random_state=SEED, stratify=stratify)
    recent, evaluation = train_test_split(
        rest, test_size=0.5, random_state=SEED,
        stratify=stratify.loc[rest.index],
    )
    offline, online = train_test_split(
        evaluation, test_size=0.65, random_state=SEED,
        stratify=stratify.loc[evaluation.index],
    )
    # Keep every third-class row and a random 15% of each other class.
    shifted = pd.concat([
        recent.loc[recent["pclass"].eq(3)],
        recent.loc[recent["pclass"].ne(3)].groupby("pclass", group_keys=False)
        .sample(frac=0.15, random_state=SEED),
    ])
    for name, frame in {
        "reference": past, "stable": recent, "drifted": shifted,
        "offline": offline, "online": online,
    }.items():
        destination = DATA / f"{name}.csv"
        temporary = destination.with_suffix(".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(destination)


def bootstrap():
    prepare_data()
    client = connect()
    production = latest(client, "Production")
    if production is not None:
        return str(production.version)
    source = pd.read_csv(DATA / "reference.csv")
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("embarked", OneHotEncoder(handle_unknown="ignore"), ["embarked"]),
        ]),
        LogisticRegression(class_weight="balanced", max_iter=500, random_state=SEED),
    )
    model.fit(source[FEATURES], source[TARGET])
    offline = pd.read_csv(DATA / "offline.csv")
    mlflow.set_experiment("titanic-baseline")
    with mlflow.start_run(run_name="baseline-logistic-regression") as run:
        mlflow.log_artifact(str(DATA / "reference.csv"), artifact_path="evaluation")
        mlflow.log_params(model[-1].get_params())
        mlflow.log_metric("offline_f1", f1_score(offline[TARGET], model.predict(offline[FEATURES])))
        uri = save_run_model(model, offline[FEATURES])
    return register_run(client, run.info.run_id, uri, "Production", {"role": "baseline"})


def psi(reference, current):
    categories = [1, 2, 3]
    distributions = []
    for values in (reference, current):
        counts = values.value_counts().reindex(categories, fill_value=0).astype(float) + 0.5
        distributions.append(counts / counts.sum())
    expected, actual = distributions
    return float(((actual - expected) * np.log(actual / expected)).sum())


def production_reference(client, production):
    # The model version determines the reference, including after a rollback.
    if production.tags.get("role") == "baseline":
        paths = {a.path for a in client.list_artifacts(production.run_id, "evaluation")}
        if "evaluation/reference.csv" not in paths:
            return DATA / "reference.csv"  # Original local baseline predates snapshot logging.
        return Path(client.download_artifacts(production.run_id, "evaluation/reference.csv"))
    path = Path(client.download_artifacts(production.run_id, "evaluation/training.csv"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != production.tags.get("data_sha256"):
        raise ValueError("Production training snapshot does not match the registered model")
    return path


def drift_check(batch, run_dir):
    override = os.environ.get("CURRENT_DATA") if batch == "drifted" else None
    source = Path(override) if override else DATA / f"{batch}.csv"
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    report = run_dir / "drift.json"
    if report.exists():
        existing = read_json(report)
        if existing["data_sha256"] != digest or existing["batch"] != batch:
            raise ValueError("This run ID already refers to another batch")
        return existing
    current = pd.read_csv(io.BytesIO(raw))
    if current.empty or not set(FEATURES + [TARGET]).issubset(current):
        raise ValueError("Current data must include all model features and the target")
    if not current["pclass"].isin([1, 2, 3]).all() or not current[TARGET].isin([0, 1]).all():
        raise ValueError("pclass must be 1, 2 or 3 and survived must be 0 or 1")
    client = connect()
    production = latest(client, "Production")
    expected = pd.read_csv(production_reference(client, production))["pclass"]
    score = psi(expected, current["pclass"])
    replicas = client.search_model_versions(f"name = '{REGISTRY}'")
    registered = any(item.tags.get("data_sha256") == digest for item in replicas)
    result = {
        "reference_version": str(production.version),
        "batch": batch, "column": "pclass", "psi": score, "threshold": DRIFT_THRESHOLD,
        "already_registered": registered, "retrain": score > DRIFT_THRESHOLD and not registered,
        "data_sha256": digest,
        "reference_counts": expected.value_counts().sort_index().to_dict(),
        "current_counts": current["pclass"].value_counts().sort_index().to_dict(),
    }
    if result["retrain"]:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "training.csv").write_bytes(raw)
    write_json(report, result)
    return result


def train_candidate(run_dir):
    if (run_dir / "candidate.json").exists():
        return read_json(run_dir / "candidate.json")
    if not read_json(run_dir / "drift.json")["retrain"]:
        raise ValueError("This run has no drift-triggered training batch")
    from pycaret.classification import ClassificationExperiment

    client = connect()
    production = latest(client, "Production")
    if read_json(run_dir / "drift.json").get("reference_version") != str(production.version):
        raise RuntimeError("Production changed after the drift check. Start a new run.")
    current = pd.read_csv(run_dir / "training.csv")[FEATURES + [TARGET]]
    offline = pd.read_csv(DATA / "offline.csv")
    experiment = ClassificationExperiment()
    experiment.setup(
        data=current, target=TARGET, test_data=offline, index=False, session_id=SEED,
        fold=3, fold_shuffle=True, n_jobs=1, html=False, verbose=False,
        categorical_features=["embarked"], log_experiment=True,
        experiment_name="titanic-pycaret",
    )
    best = experiment.compare_models(
        include=["lr", "rf", "et", "gbc"], sort="F1", errors="raise", verbose=False
    )
    experiment.pull().to_csv(run_dir / "leaderboard.csv")
    pipeline, _ = experiment.save_model(best, str(run_dir / "best_model"), verbose=False)
    x, y = offline[FEATURES], offline[TARGET]
    score = float(f1_score(y, pipeline.predict(x)))
    baseline = float(f1_score(y, load_version(production.version).predict(x)))
    passed = score >= MIN_OFFLINE_F1 and score >= baseline - MAX_OFFLINE_F1_LOSS
    if mlflow.active_run() is not None:
        mlflow.end_run()
    mlflow.set_experiment("titanic-candidate")
    with mlflow.start_run(run_name=run_dir.name) as run:
        mlflow.log_params({"model": type(best).__name__, **best.get_params()})
        mlflow.log_metrics({"offline_f1": score, "production_offline_f1": baseline})
        mlflow.log_artifacts(str(run_dir), artifact_path="evaluation")
        uri = save_run_model(pipeline, x)
    result = {
        "passed_offline": passed, "offline_f1": score, "production_offline_f1": baseline,
        "model": type(best).__name__, "uri": uri, "run_id": run.info.run_id,
        "production_version": str(production.version),
    }
    write_json(run_dir / "candidate.json", result)
    return result


def stage_candidate(run_dir):
    candidate = read_json(run_dir / "candidate.json")
    if not candidate["passed_offline"]:
        return {"staged": False, "reason": "offline_quality_gate"}
    client = connect()
    if str(latest(client, "Production").version) != candidate["production_version"]:
        return {"staged": False, "reason": "production_changed"}
    version = register_run(
        client, candidate["run_id"], candidate["uri"], "Staging",
        {"data_sha256": read_json(run_dir / "drift.json")["data_sha256"]},
    )
    result = {"staged": True, "version": version}
    write_json(run_dir / "registration.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Titanic drift and retraining workflow")
    parser.add_argument("step", choices=["prepare", "check", "train", "register", "run"])
    parser.add_argument("--batch", choices=["stable", "drifted"], default="drifted")
    parser.add_argument("--run-id", default="local")
    args = parser.parse_args()
    if not args.run_id or not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.run_id):
        parser.error("--run-id must contain only ASCII letters, digits, hyphens and underscores")
    run_dir = RUNTIME / "runs" / args.run_id
    if args.step == "prepare":
        result = {"production_version": bootstrap()}
    elif args.step == "check":
        result = drift_check(args.batch, run_dir)
    elif args.step == "train":
        result = train_candidate(run_dir)
    elif args.step == "register":
        result = stage_candidate(run_dir)
    else:
        result = {"production_version": bootstrap(), "drift": drift_check(args.batch, run_dir)}
        if result["drift"]["retrain"]:
            result["candidate"] = train_candidate(run_dir)
            result["registration"] = stage_candidate(run_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
