import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

from app import database
from pipeline import (DATA, FEATURES, REGISTRY, RUNTIME, TARGET, connect, latest,
                      production_reference, read_json, write_json)
from reporting import render


MIN_PER_ARM = int(os.environ.get("MIN_AB_PER_ARM", "25"))
ALPHA = float(os.environ.get("AB_ALPHA", "0.05"))


def replay(url, trial):
    data = json.loads(pd.read_csv(DATA / "online.csv").to_json(orient="records"))

    def post(path, payload):
        req = Request(
            url.rstrip("/") + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    predictions = []
    for row_id, row in enumerate(data):
        key = f"{trial}:{row_id}"
        predictions.append(post("/predict", {
            "request_id": key, "user_id": f"titanic-{row_id}",
            "features": {name: row[name] for name in FEATURES},
        }))
    for prediction, row in zip(predictions, data, strict=True):
        post("/outcome", {"request_id": prediction["request_id"], "actual": row[TARGET]})
    experiments = {prediction["experiment"] for prediction in predictions}
    if len(experiments) != 1:
        raise RuntimeError("The registered A/B pair changed during replay")
    return experiments.pop()


def arm_metrics(frame):
    actual, predicted = frame["actual"], frame["prediction"]
    return {
        "n": int(len(frame)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, frame["probability"])) if actual.nunique() == 2 else None,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
    }


def analyze(experiment, trial):
    with database() as db:
        frame = pd.read_sql_query("""
            SELECT arm, actual, prediction, probability, traffic_b, user_id
            FROM predictions WHERE experiment = ? AND substr(request_id, 1, ?) = ?
        """, db, params=(experiment, len(trial) + 1, trial + ":"))
    if frame.empty or frame["actual"].isna().any():
        raise ValueError("Wait for outcomes on all requests for this trial")
    if frame["traffic_b"].nunique() != 1 or frame["user_id"].duplicated().any():
        raise ValueError("Use a fixed traffic split and one prediction per user in a trial")
    a, b = (frame.loc[frame["arm"].eq(arm)] for arm in ("A", "B"))
    if min(len(a), len(b)) == 0:
        raise ValueError("Both arms must have requests to compare")
    metrics_a, metrics_b = arm_metrics(a), arm_metrics(b)
    counts = [
        [int(group["actual"].eq(group["prediction"]).sum()), int(group["actual"].ne(group["prediction"]).sum())]
        for group in (a, b)
    ]
    test = "Fisher exact"
    p_value = float(fisher_exact(counts).pvalue)
    if all(sum(column) > 0 for column in zip(*counts)):
        chi_square = chi2_contingency(counts, correction=False)
        if (chi_square.expected_freq >= 5).all():
            test, p_value = "Pearson chi-square", float(chi_square.pvalue)
    gain = metrics_b["accuracy"] - metrics_a["accuracy"]
    promote = (
        min(len(a), len(b)) >= MIN_PER_ARM and a["actual"].nunique() == b["actual"].nunique() == 2
        and gain > 0 and p_value < ALPHA and metrics_b["recall"] >= metrics_a["recall"]
    )
    return {
        "experiment": experiment, "trial": trial, "traffic_b_percent": float(frame["traffic_b"].iloc[0]),
        "A": metrics_a, "B": metrics_b, "accuracy_gain": gain, "test": test,
        "correct_incorrect_counts": counts, "p_value": p_value,
        "alpha": ALPHA, "minimum_per_arm": MIN_PER_ARM, "promote": promote,
    }


def finalize(result):
    client = connect()
    production, staging = latest(client, "Production"), latest(client, "Staging")
    if production is None or staging is None or result["experiment"] != f"{production.version}:{staging.version}":
        raise RuntimeError("Registered stages changed since the A/B test")
    if result["promote"]:
        production_reference(client, staging)
    with database() as db:
        db.execute("UPDATE traffic SET percent_b = 0 WHERE id = 1")
    if result["promote"]:
        client.transition_model_version_stage(REGISTRY, staging.version, "Production", archive_existing_versions=True)
    return {"production": str(latest(client, "Production").version), "traffic_b": 0}


def report(result, apply):
    client = connect()
    _, version = result["experiment"].split(":")
    candidate = client.get_model_version(REGISTRY, version)
    run = client.get_run(candidate.run_id)
    def artifact(name):
        return Path(client.download_artifacts(candidate.run_id, "evaluation/" + name))

    drift = read_json(artifact("drift.json"))
    leaderboard = pd.read_csv(artifact("leaderboard.csv"), index_col=0)
    decision = finalize(result) if apply else None
    directory = RUNTIME / "reports"
    path = directory / f"ab-{result['trial']}.json"
    write_json(path, result)
    summary = directory / f"summary-{result['trial']}.html"
    summary.write_text(render(result, drift, leaderboard, run.data.metrics, decision), encoding="utf-8")
    if apply:
        for file in (path, summary):
            client.log_artifact(candidate.run_id, str(file), "ab/" + result["trial"])
    print(summary)
    return decision


def main():
    parser = argparse.ArgumentParser(description="Replay held-out data through Flask and analyze A/B")
    parser.add_argument("--url", default="http://127.0.0.1:5001")
    parser.add_argument("--trial", default="demo")
    parser.add_argument("--experiment", help="Analyze existing logs, without replay")
    parser.add_argument("--promote", action="store_true", help="Promote only if the A/B criteria pass")
    args = parser.parse_args()
    if not args.trial.isascii() or not args.trial.replace("-", "").replace("_", "").isalnum():
        parser.error("--trial must contain only ASCII letters, digits, hyphens and underscores")
    experiment = args.experiment or replay(args.url, args.trial)
    result = analyze(experiment, args.trial)
    print(json.dumps(result, indent=2))
    print(report(result, args.promote) or "Analysis only")


if __name__ == "__main__":
    main()
