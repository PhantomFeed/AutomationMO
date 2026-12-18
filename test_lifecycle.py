"""Run after the local demo. Only temporary SQLite snapshots are modified."""
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app
import experiment
import pipeline as p


class Lifecycle(unittest.TestCase):
    def test_decisions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("mlflow.db", "requests.db"):
                with sqlite3.connect(f"file:{p.RUNTIME / name}?mode=ro", uri=True) as src:
                    copy = sqlite3.connect(root / name)
                    src.backup(copy)
                    copy.close()
            uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
            with patch.dict(os.environ, MLFLOW_TRACKING_URI=uri, CURRENT_DATA=""), patch.object(app, "RUNTIME", root):
                client = p.connect()
                try:
                    self.check_routes(root)
                finally:
                    # Release the SQLite file on Windows before temporary cleanup.
                    client._tracking_client.store.engine.dispose()
                    client._get_registry_client().store.engine.dispose()

    def check_routes(self, root):
        http = app.create_app().test_client()
        real = experiment.analyze("1:2", "demo")
        self.assertFalse(real["promote"])
        self.assertEqual(real, p.read_json(p.ROOT / "reports" / "ab-demo.json"))
        features = json.loads(p.pd.read_csv(p.DATA / "online.csv")[p.FEATURES].head(1).to_json(orient="records"))[0]

        def predict(key):
            response = http.post("/predict", json={"user_id": key, "request_id": key, "features": features})
            self.assertEqual(response.status_code, 200)
            return response.json["version"]

        http.put("/traffic", json={"percent_b": 100})
        self.assertEqual(predict("before-rejection"), "2")
        self.assertEqual(experiment.finalize(real)["production"], "1")
        self.assertEqual(http.get("/traffic").json["percent_b"], 0)
        self.assertEqual(predict("after-rejection"), "1")
        for batch, retrain in [("stable", False), ("drifted", False)]:
            check = p.drift_check(batch, root / batch)
            self.assertEqual(check["retrain"], retrain)
            self.assertEqual(check["already_registered"], batch == "drifted")
            self.assertEqual(check["reference_version"], "1")

        # Controlled positive case, independent of the historical A/B result.
        with app.database() as db:
            for i in range(80):
                actual = i % 2
                db.execute("""INSERT INTO predictions
                    (request_id,user_id,experiment,arm,version,traffic_b,features,prediction,probability,actual)
                    VALUES (?,?,?,?,?,50,'{}',?,?,?)""",
                    (f"synthetic:{i}", str(i), "1:2", "A" if i < 40 else "B",
                     "1" if i < 40 else "2", 0 if i < 40 else actual, float(actual), actual))
        winner = experiment.analyze("1:2", "synthetic")
        self.assertTrue(winner["promote"])
        http.put("/traffic", json={"percent_b": 50})
        self.assertEqual(experiment.finalize(winner)["production"], "2")
        self.assertEqual(http.get("/traffic").json["percent_b"], 0)
        self.assertEqual(predict("after-promotion"), "2")
        check = p.drift_check("drifted", root / "updated")
        self.assertEqual(check["reference_version"], "2")
        self.assertEqual(check["psi"], 0)
        self.assertTrue(p.drift_check("stable", root / "reverse")["retrain"])
        with self.assertRaises(RuntimeError):
            experiment.finalize(real)


if __name__ == "__main__":
    unittest.main()
