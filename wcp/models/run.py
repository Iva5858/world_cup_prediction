"""Model training entry point.

Usage:
    python -m wcp.models.run

For each active model (config.yaml models.active_models):
  1. Builds a training dataset via SQL joins against the feature store.
  2. Splits chronologically: last test_fraction of rows held out.
  3. Trains the model.
  4. Evaluates: log-loss, accuracy, MAE on goals (if model supports it).
  5. Logs parameters and metrics to MLflow.
  6. Records the run in the model_runs DuckDB table.
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from wcp import db
from wcp.models import registry, training_data
from wcp.models.training_data import FEATURE_COLS, META_COLS, TARGET_COLS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    import yaml
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def _chronological_split(df: pd.DataFrame, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = int(len(df) * (1 - test_fraction))
    return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()


def _evaluate(model, X_test: pd.DataFrame, y_test: pd.DataFrame) -> dict[str, float]:
    proba_df = model.predict_proba(X_test)
    proba = np.clip(proba_df[["home_win", "draw", "away_win"]].values, 1e-7, 1.0)
    proba /= proba.sum(axis=1, keepdims=True)

    labels = y_test["outcome"].values
    one_hot = np.zeros_like(proba)
    one_hot[np.arange(len(labels)), labels] = 1
    metrics: dict[str, float] = {
        "log_loss":    round(float(log_loss(labels, proba)), 6),
        "accuracy":    round(float((proba.argmax(axis=1) == labels).mean()), 6),
        "brier_score": round(float(np.mean(np.sum((proba - one_hot) ** 2, axis=1))), 6),
    }

    try:
        score_df = model.expected_score(X_test)
        # Use .values to avoid pandas index-alignment NaN when indices differ.
        metrics["mae_home_goals"] = round(
            float(np.abs(score_df["home_xg"].values - y_test["home_score"].values).mean()), 6
        )
        metrics["mae_away_goals"] = round(
            float(np.abs(score_df["away_xg"].values - y_test["away_score"].values).mean()), 6
        )
    except NotImplementedError:
        pass

    return metrics


def _record_run(
    con,
    run_id: str,
    model_name: str,
    mlflow_run_id: str,
    n_samples: int,
    features: list[str],
    metrics: dict,
) -> None:
    con.execute(
        """INSERT INTO model_runs
               (run_id, model_name, mlflow_run_id, trained_at,
                n_samples, features_json, metrics_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (run_id) DO NOTHING""",
        [
            run_id,
            model_name,
            mlflow_run_id,
            datetime.now(timezone.utc),
            n_samples,
            json.dumps(features),
            json.dumps(metrics),
        ],
    )


def main() -> None:
    cfg = _cfg()
    model_cfg = cfg.get("models", {})
    experiment = model_cfg.get("mlflow_experiment", "wcp_baseline_models")
    test_fraction = float(model_cfg.get("test_fraction", 0.2))

    db.init_schema()
    con = db.connect()

    try:
        log.info("Building training data …")
        data = training_data.build(con)
        log.info(
            "Dataset: %d rows  %s – %s",
            len(data),
            data["match_date"].min(),
            data["match_date"].max(),
        )

        train_df, test_df = _chronological_split(data, test_fraction)
        log.info("Train: %d  Test: %d", len(train_df), len(test_df))

        X_train = train_df[FEATURE_COLS]
        y_train = train_df[TARGET_COLS]
        X_test  = test_df[FEATURE_COLS]
        y_test  = test_df[TARGET_COLS]

        active = registry.get_active()
        if not active:
            log.error("No active models — check config.yaml models.active_models")
            sys.exit(1)

        mlflow.set_experiment(experiment)

        for model_name, model in active.items():
            log.info("Training %s …", model_name)
            with mlflow.start_run(run_name=model_name) as run:
                mlflow.log_params(model.hyperparameters)
                mlflow.log_param("n_train", len(train_df))
                mlflow.log_param("n_test", len(test_df))
                mlflow.log_param("features", json.dumps(model.required_features))

                model.fit(X_train, y_train)

                models_dir = _PROJECT_ROOT / "data" / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                pkl_path = models_dir / f"{model_name}.pkl"
                with open(pkl_path, "wb") as fh:
                    pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
                log.info("  Persisted to %s", pkl_path)

                metrics = _evaluate(model, X_test, y_test)
                mlflow.log_metrics(metrics)
                log.info("  %s: %s", model_name, metrics)

                _record_run(
                    con,
                    run_id=str(uuid.uuid4()),
                    model_name=model_name,
                    mlflow_run_id=run.info.run_id,
                    n_samples=len(train_df),
                    features=model.required_features,
                    metrics=metrics,
                )

        log.info("All models trained and logged to experiment '%s'.", experiment)
    finally:
        con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Model training failed: %s", exc)
        sys.exit(1)
