import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from functools import lru_cache

import pandas as pd
from flask import Flask, jsonify, request

from pipeline import FEATURES, NUMERIC, RUNTIME, connect, latest, load_version


@contextmanager
def database():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RUNTIME / "requests.db", timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def bucket_for(user_id):
    digest = hashlib.sha256(user_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 10000


def valid_percent(value):
    return type(value) in (float, int) and 0 <= value <= 100


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16_384
    client = connect()
    default = float(os.environ.get("TRAFFIC_B_PERCENT", "50"))
    if not valid_percent(default):
        raise ValueError("TRAFFIC_B_PERCENT must be in [0, 100]")
    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS traffic (id INTEGER PRIMARY KEY, percent_b REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS predictions (
              request_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, experiment TEXT NOT NULL,
              arm TEXT NOT NULL, version TEXT NOT NULL, traffic_b REAL NOT NULL,
              features TEXT NOT NULL, prediction INTEGER NOT NULL, probability REAL NOT NULL,
              requested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              actual INTEGER, labeled_at TEXT
            );
        """)
        db.execute("INSERT OR IGNORE INTO traffic VALUES (1, ?)", (default,))

    @lru_cache(maxsize=4)
    def predictor(version):
        return load_version(version)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.route("/traffic", methods=["GET", "PUT"])
    def traffic():
        with database() as db:
            if request.method == "PUT":
                body = request.get_json(silent=True)
                value = body.get("percent_b") if isinstance(body, dict) else None
                if not valid_percent(value):
                    return {"error": "percent_b must be a number in [0, 100]"}, 400
                db.execute("UPDATE traffic SET percent_b = ? WHERE id = 1", (value,))
            percent_b = db.execute("SELECT percent_b FROM traffic WHERE id = 1").fetchone()[0]
        return {"percent_a": 100 - percent_b, "percent_b": percent_b}

    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return {"error": "Expected a JSON object"}, 400
        request_id, user_id, features = (body.get(key) for key in ("request_id", "user_id", "features"))
        if any(not isinstance(value, str) or not 1 <= len(value) <= 128 for value in (request_id, user_id)):
            return {"error": "request_id and user_id must be nonempty strings of up to 128 characters"}, 400
        if not isinstance(features, dict) or set(features) != set(FEATURES):
            return {"error": "Expected these features", "features": FEATURES}, 400
        if any(
            value is not None and (type(value) not in (float, int) or abs(value) > 1e9 or not math.isfinite(value))
            for value in (features[name] for name in NUMERIC)
        ) or features["pclass"] not in (1, 2, 3) or not isinstance(features["embarked"], str):
            return {"error": "Invalid feature types or values"}, 400
        payload = json.dumps(features, sort_keys=True)
        with database() as db:
            previous = db.execute("SELECT * FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
            percent_b = db.execute("SELECT percent_b FROM traffic WHERE id = 1").fetchone()[0]
        if previous is None:
            production, staging = latest(client, "Production"), latest(client, "Staging")
            if production is None:
                return {"error": "Production model has not been seeded"}, 503
            route_b = staging is not None and bucket_for(user_id) < percent_b * 100
            version = str((staging if route_b else production).version)
            experiment = f"{production.version}:{staging.version if staging else 'none'}"
            model = predictor(version)
            frame = pd.DataFrame([{name: features[name] for name in FEATURES}])
            frame[NUMERIC] = frame[NUMERIC].astype(float)
            probability = float(model.predict_proba(frame)[0, list(model.classes_).index(1)])
            prediction = int(model.predict(frame)[0])
            with database() as db:
                db.execute("""
                    INSERT OR IGNORE INTO predictions
                    (request_id, user_id, experiment, arm, version, traffic_b, features, prediction, probability)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (request_id, user_id, experiment, "B" if route_b else "A", version, percent_b,
                      payload, prediction, probability))
                previous = db.execute("SELECT * FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
        if previous["user_id"] != user_id or previous["features"] != payload:
            return {"error": "request_id already used for a different request"}, 409
        return jsonify({key: previous[key] for key in (
            "request_id", "experiment", "arm", "version", "prediction", "probability"
        )})

    @app.post("/outcome")
    def outcome():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("request_id"), str):
            return {"error": "Expected request_id and actual"}, 400
        request_id, actual = body["request_id"], body.get("actual")
        if type(actual) is not int or actual not in (0, 1):
            return {"error": "actual must be 0 or 1"}, 400
        with database() as db:
            update = db.execute("""
                UPDATE predictions SET actual = ?, labeled_at = CURRENT_TIMESTAMP
                WHERE request_id = ? AND actual IS NULL
            """, (actual, request_id))
            if update.rowcount == 0:
                known = db.execute("SELECT actual FROM predictions WHERE request_id = ?", (request_id,)).fetchone()
                if known is None:
                    return {"error": "Unknown request_id"}, 404
                if known["actual"] != actual:
                    return {"error": "Outcome was already recorded with a different value"}, 409
        return {"request_id": request_id, "actual": actual}

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5001)
