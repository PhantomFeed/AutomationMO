"""Integration check for an empty CI installation only."""
import pendulum
from airflow.models import DagBag


def main():
    bag = DagBag(dag_folder="/workspace/dags", include_examples=False)
    assert not bag.import_errors, bag.import_errors
    dag = bag.dags["titanic_drift_retraining"]
    for day, batch, expected in [(1, "stable", "skipped"), (2, "drifted", "success"),
                                 (3, "drifted", "skipped")]:
        run = dag.test(execution_date=pendulum.datetime(2025, 2, day, tz="UTC"),
                       run_conf={"batch": batch})
        states = {task.task_id: task.state for task in run.get_task_instances()}
        print(batch, states)
        assert run.state == "success", states
        assert states["detect_drift"] == states["prepare"] == "success", states
        assert states["automl"] == states["registry"] == expected, states


if __name__ == "__main__":
    main()
