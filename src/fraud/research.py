"""Optional sensitivity study on training data only. No path to test selection."""

from pathlib import Path

import optuna
from mlflow import MlflowClient
from threadpoolctl import threadpool_limits

from fraud.data import SEED, features, snapshot, split
from fraud.metrics import evaluate
from fraud.train import fit_candidate


def main() -> None:
    train, _, _ = split(snapshot())
    boundary = train.Time.iloc[len(train) * 4 // 5 - 1]
    inner, dev = train[train.Time <= boundary], train[train.Time > boundary]
    folder = Path("artifacts").resolve()
    folder.mkdir(exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{folder / 'tracking.db'}")
    name = "fraud-train-only"
    existing = client.get_experiment_by_name(name)
    experiment = (
        existing.experiment_id
        if existing
        else client.create_experiment(name, artifact_location=folder.as_uri())
    )

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 4, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "iterations": trial.suggest_int("iterations", 100, 300, step=100),
        }
        model = fit_candidate("CatBoost", inner, params)
        metrics, _ = evaluate(dev, model.predict_proba(features(dev))[:, 1])
        run_id = client.create_run(experiment).info.run_id
        for param, value in params.items():
            client.log_param(run_id, param, value)
        for metric, score in metrics.items():
            client.log_metric(run_id, metric, score)
        client.set_terminated(run_id)
        return metrics["ap"]

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.RandomSampler(seed=SEED)
    )
    with threadpool_limits(limits=2, user_api="blas"):
        study.optimize(objective, n_trials=5)
    print("Inner temporal split only", study.best_params, study.best_value)


if __name__ == "__main__":
    main()
