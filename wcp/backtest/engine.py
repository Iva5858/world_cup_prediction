"""Walk-forward backtest engine.

Algorithm
---------
1. Build the full historical training DataFrame once (SQL join against
   the feature store, ~8 s).  Pre-2000 data is included here so ELO
   ratings are warm by the time the evaluation window starts.

2. Walk T from start_date to end_date in step_size_days increments:
     train  = all matches with match_date <  T
     window = all matches with match_date in [T, T + window_size_days)

   Models are re-fitted every retrain_interval_days to keep runtime
   manageable (quarterly for ordered logistic ≈ 105 fits, ~1 min total).
   Between retrain points the last fitted model is used.

3. Each window's predictions are collected and bulk-inserted into
   backtest_predictions at the end of the run.

4. Summary metrics are computed via wcp.backtest.metrics and written to
   the backtest_runs table.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime, timedelta, timezone

import duckdb
import numpy as np
import pandas as pd

from wcp.backtest import metrics as metrics_mod
from wcp.models import training_data
from wcp.models.base import BaseModel
from wcp.models.training_data import FEATURE_COLS, META_COLS, TARGET_COLS

log = logging.getLogger(__name__)


def run(
    con: duckdb.DuckDBPyConnection,
    models: dict[str, BaseModel],
    *,
    start_date: date,
    end_date: date,
    window_size_days: int,
    step_size_days: int,
    retrain_interval_days: int,
    min_train_samples: int,
    backtest_run_id: str,
) -> dict[str, dict[str, float]]:
    """Execute the walk-forward backtest.  Returns per-model summary metrics."""
    log.info("Building full training dataset …")
    all_data = training_data.build(con)
    all_data["match_date"] = pd.to_datetime(all_data["match_date"]).dt.date
    log.info("Dataset: %d rows  %s – %s", len(all_data),
             all_data["match_date"].min(), all_data["match_date"].max())

    T = start_date
    last_retrain: date | None = None
    n_windows = 0
    prediction_rows: list[dict] = []
    logged_at = datetime.now(timezone.utc)

    while T <= end_date:
        window_end = T + timedelta(days=window_size_days)

        train_mask = all_data["match_date"] < T
        test_mask  = (all_data["match_date"] >= T) & (all_data["match_date"] < window_end)

        train_df = all_data[train_mask]
        test_df  = all_data[test_mask]

        if len(train_df) < min_train_samples or len(test_df) == 0:
            T += timedelta(days=step_size_days)
            continue

        # Re-train only every retrain_interval_days to keep runtime bounded.
        needs_retrain = (
            last_retrain is None
            or (T - last_retrain).days >= retrain_interval_days
        )
        if needs_retrain:
            log.debug("Retraining at %s (%d train samples)", T, len(train_df))
            X_tr = train_df[FEATURE_COLS]
            y_tr = train_df[TARGET_COLS]
            for model in models.values():
                model.fit(X_tr, y_tr)
            last_retrain = T

        X_test = test_df[FEATURE_COLS]

        for model_name, model in models.items():
            proba_df = model.predict_proba(X_test).reset_index(drop=True)
            test_reset = test_df.reset_index(drop=True)

            try:
                score_df = model.expected_score(X_test).reset_index(drop=True)
            except NotImplementedError:
                score_df = pd.DataFrame(
                    {"home_xg": [None] * len(test_reset),
                     "away_xg": [None] * len(test_reset)}
                )

            for i in range(len(test_reset)):
                row = test_reset.iloc[i]
                feats = {col: row[col] for col in FEATURE_COLS}
                prediction_rows.append({
                    "pred_id":           str(uuid.uuid4()),
                    "backtest_run_id":   backtest_run_id,
                    "match_id":          row["match_id"],
                    "match_date":        row["match_date"],
                    "home_team_id":      row["home_team_id"],
                    "away_team_id":      row["away_team_id"],
                    "model_name":        model_name,
                    "train_cutoff":      T,
                    "p_home_win":        float(proba_df.at[i, "home_win"]),
                    "p_draw":            float(proba_df.at[i, "draw"]),
                    "p_away_win":        float(proba_df.at[i, "away_win"]),
                    "home_xg":           _nullable(score_df.at[i, "home_xg"]),
                    "away_xg":           _nullable(score_df.at[i, "away_xg"]),
                    "actual_outcome":    int(row["outcome"]),
                    "actual_home_score": int(row["home_score"]),
                    "actual_away_score": int(row["away_score"]),
                    "features_json":     json.dumps(
                        {k: (float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None)
                         for k, v in feats.items()}
                    ),
                    "logged_at":         logged_at,
                })

        n_windows += 1
        if n_windows % 50 == 0:
            log.info("  … %d windows done  T=%s  predictions so far: %d",
                     n_windows, T, len(prediction_rows))

        T += timedelta(days=step_size_days)

    log.info("Walk-forward complete: %d windows, %d prediction rows", n_windows, len(prediction_rows))

    if not prediction_rows:
        log.warning("No predictions generated — check start_date and data availability")
        return {}

    _bulk_insert(con, prediction_rows)

    pred_df = pd.DataFrame(prediction_rows)
    summary = metrics_mod.per_model_summary(pred_df)
    return summary


def _nullable(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _bulk_insert(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    con.register("_bt_pending", df)
    try:
        con.execute("""
            INSERT INTO backtest_predictions
            SELECT * FROM _bt_pending
            ON CONFLICT (pred_id) DO NOTHING
        """)
    finally:
        con.unregister("_bt_pending")
    log.info("Inserted %d rows into backtest_predictions", len(rows))
