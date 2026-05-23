"""Backtesting entry point.

Usage:
    python -m wcp.backtest.run

Runs a walk-forward backtest for all active models, stores per-match
predictions in backtest_predictions, and prints a summary metrics table.

Config keys consumed (all under backtest.*):
    start_date, window_size_days, step_size_days,
    retrain_interval_days, min_train_samples
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from wcp import db
from wcp.backtest import engine, metrics as metrics_mod
from wcp.models import registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def main() -> None:
    cfg = _cfg()
    bt = cfg.get("backtest", {})

    start_date          = date.fromisoformat(bt["start_date"])
    window_size_days    = int(bt.get("window_size_days", 30))
    step_size_days      = int(bt.get("step_size_days", 7))
    retrain_interval    = int(bt.get("retrain_interval_days", 90))
    min_train_samples   = int(bt.get("min_train_samples", 1000))

    db.init_schema()
    con = db.connect()

    try:
        active = registry.get_active()
        if not active:
            log.error("No active models — check config.yaml models.active_models")
            sys.exit(1)

        # Determine end_date from the latest match in the DB.
        end_row = con.execute(
            "SELECT MAX(match_date) FROM silver_matches WHERE home_score IS NOT NULL"
        ).fetchone()
        if not end_row or end_row[0] is None:
            log.error("No completed matches in silver_matches")
            sys.exit(1)
        end_date = end_row[0]
        if isinstance(end_date, str):
            end_date = date.fromisoformat(end_date)

        run_id = str(uuid.uuid4())
        started_at = datetime.now(timezone.utc)

        log.info(
            "Backtest run %s | models: %s | %s – %s | window=%d step=%d retrain=%d",
            run_id[:8],
            list(active.keys()),
            start_date,
            end_date,
            window_size_days,
            step_size_days,
            retrain_interval,
        )

        con.execute(
            """INSERT INTO backtest_runs
                   (run_id, start_date, end_date, model_names, started_at)
               VALUES (?, ?, ?, ?, ?)""",
            [run_id, start_date, end_date, json.dumps(list(active.keys())), started_at],
        )

        summary = engine.run(
            con,
            active,
            start_date=start_date,
            end_date=end_date,
            window_size_days=window_size_days,
            step_size_days=step_size_days,
            retrain_interval_days=retrain_interval,
            min_train_samples=min_train_samples,
            backtest_run_id=run_id,
        )

        if not summary:
            log.warning("No predictions were generated.")
            sys.exit(0)

        # Count total predictions stored
        n_pred = con.execute(
            "SELECT COUNT(*) FROM backtest_predictions WHERE backtest_run_id = ?",
            [run_id],
        ).fetchone()[0]

        # Update the run record
        con.execute(
            """UPDATE backtest_runs
               SET finished_at = ?, n_predictions = ?, metrics_json = ?
               WHERE run_id = ?""",
            [datetime.now(timezone.utc), n_pred, json.dumps(summary), run_id],
        )

        log.info("\n=== Backtest Results ===")
        for model_name, m in summary.items():
            log.info(
                "  %-22s  log_loss=%.4f  brier=%.4f  accuracy=%.3f  n=%d",
                model_name,
                m["log_loss"],
                m["brier_score"],
                m["accuracy"],
                m["n"],
            )
        log.info("Run ID: %s", run_id)

    finally:
        con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Backtest failed: %s", exc)
        sys.exit(1)
