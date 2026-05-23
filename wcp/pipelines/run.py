"""Pipeline entry point for historical data ingestion.

Run with:
    python -m wcp.pipelines.run

This script is idempotent: running it twice produces the same result.
Already-ingested bronze records are skipped; already-promoted silver
records are skipped via ON CONFLICT DO NOTHING.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import wcp.db as db
from wcp.pipelines.ingestion import martj42, statsbomb
from wcp.pipelines.ingestion import statsbomb_events
from wcp.pipelines.transformation import martj42 as transform_martj42
from wcp.pipelines.transformation import statsbomb as transform_statsbomb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def run_historical() -> None:
    run_start = datetime.now(timezone.utc)
    log.info("=== Initialising DuckDB schema ===")
    db.init_schema()

    con = db.connect()
    try:
        log.info("=== Bronze: martj42 ingestion ===")
        martj42.ingest(con)

        log.info("=== Silver: martj42 transformation ===")
        transform_martj42.transform(con)

        log.info("=== Bronze: StatsBomb ingestion ===")
        statsbomb.ingest_all_matches(con)

        log.info("=== Silver: StatsBomb transformation ===")
        transform_statsbomb.transform(con)

        log.info("=== xG: StatsBomb events ingestion ===")
        statsbomb_events.ingest_match_xg(con)

        _print_summary(con, run_start)
    finally:
        con.close()


def _print_summary(con, run_start: datetime) -> None:
    log.info("=== Pipeline complete — summary ===")

    rows = con.execute(
        "SELECT source, COUNT(*) as n FROM silver_matches GROUP BY source ORDER BY source"
    ).fetchall()
    for source, n in rows:
        log.info("  silver_matches[%s]: %d rows", source, n)

    teams = con.execute("SELECT COUNT(*) FROM silver_teams").fetchone()[0]
    log.info("  silver_teams: %d rows", teams)

    failures = con.execute(
        "SELECT source, check_name, COUNT(*) FROM validation_log "
        "WHERE status = 'fail' AND ts >= ? "
        "GROUP BY source, check_name",
        [run_start],
    ).fetchall()
    if failures:
        log.warning("  Validation failures this run:")
        for source, check, n in failures:
            log.warning("    [%s] %s: %d failure(s)", source, check, n)
    else:
        log.info("  All validation checks passed")


if __name__ == "__main__":
    run_historical()
