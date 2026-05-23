"""Live update scheduler — Milestone 6.

Runs two jobs on a BlockingScheduler so the process dedicates itself to
tournament housekeeping:

  poll_job  — every N seconds, call api_football.ingest_latest() to pull
              completed match results and write them via bracket.record_result()

  sim_job   — every N seconds, check pending_resimulation; if set, load the
              trained tournament model and run Monte Carlo re-simulation, then
              clear the flag

Each job opens its own DuckDB connection and closes it before returning so
the write lock is never held across scheduler ticks.

Usage:
    python -m wcp.simulator.live
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml
from apscheduler.schedulers.blocking import BlockingScheduler

from wcp import db
from wcp.models import registry
from wcp.pipelines.ingestion import api_football
from wcp.simulator import bracket, monte_carlo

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


def _cfg_int(keys: str, default: int) -> int:
    """Read a dot-separated key path from config.yaml, returning an int."""
    cfg = _cfg()
    val = cfg
    for k in keys.split("."):
        if not isinstance(val, dict):
            return default
        val = val.get(k, default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Scheduled jobs
# ---------------------------------------------------------------------------

def poll_job() -> None:
    """Fetch latest API-Football results and record them."""
    con = db.connect()
    try:
        n = api_football.ingest_latest(con)
        if n:
            log.info("poll_job: recorded %d new result(s)", n)
    except Exception:
        log.exception("poll_job failed")
    finally:
        con.close()


def sim_job() -> None:
    """Run Monte Carlo re-simulation if pending_resimulation is set."""
    con = db.connect()
    try:
        if not bracket.is_pending(con):
            return

        model = registry.get_tournament_model()
        if model is None:
            log.error(
                "sim_job: no trained model available — run python -m wcp.models.run"
            )
            return

        log.info("sim_job: pending_resimulation=True — starting Monte Carlo")
        n_iter    = _cfg_int("simulation.monte_carlo_iterations", 10000)
        n_workers = _cfg_int("simulation.process_pool_workers", 4)

        sim_run_id = monte_carlo.run(con, model, n_iter, n_workers)
        bracket.set_pending(con, False)
        log.info("sim_job: complete — sim_run_id=%s", sim_run_id)
    except Exception:
        log.exception("sim_job failed")
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = _cfg()
    poll_interval  = int(
        cfg.get("ingestion", {}).get("api_football", {}).get("poll_interval_seconds", 60)
    )
    # Sim check runs on the same cadence as the poll so results trigger
    # re-simulation within one poll cycle.
    sim_interval = poll_interval

    db.init_schema()

    # Ensure tournament structure is loaded before the live loop starts.
    con = db.connect()
    try:
        bracket.ensure_loaded(con)
    finally:
        con.close()

    scheduler = BlockingScheduler()
    scheduler.add_job(poll_job, "interval", seconds=poll_interval,  id="poll")
    scheduler.add_job(sim_job,  "interval", seconds=sim_interval,   id="sim")

    log.info(
        "Live loop starting — poll every %ds, sim-check every %ds",
        poll_interval, sim_interval,
    )
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Live loop stopped")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Live loop failed: %s", exc)
        sys.exit(1)
