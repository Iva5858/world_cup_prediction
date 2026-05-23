"""Validation gates for data entering the bronze layer.

All checks run BEFORE a raw record is committed to bronze storage.
Raise ValueError to hard-reject; log_check writes audit results to validation_log.
"""

from __future__ import annotations

from datetime import date, timedelta

import duckdb

from wcp.pipelines.validation.reporter import log_check

_MIN_MATCH_DATE = date(1872, 1, 1)   # earliest recorded international match
_MAX_FUTURE_DAYS = 2                  # reject dates more than 48 h ahead


def is_duplicate(con: duckdb.DuckDBPyConnection, source: str, source_id: str) -> bool:
    result = con.execute(
        "SELECT 1 FROM bronze_ingestion_log WHERE source = ? AND source_id = ?",
        [source, source_id],
    ).fetchone()
    return result is not None


def assert_required_fields(
    record: dict,
    required: list[str],
    *,
    source: str,
    source_id: str,
    con: duckdb.DuckDBPyConnection,
) -> None:
    missing = [f for f in required if record.get(f) is None]
    if missing:
        msg = f"Missing required fields: {missing}"
        log_check(con, layer="bronze", source=source, check_name="required_fields",
                  status="fail", details=f"{source_id}: {msg}")
        raise ValueError(msg)
    log_check(con, layer="bronze", source=source, check_name="required_fields",
              status="pass", details=source_id)


def assert_date_plausible(
    match_date: date,
    *,
    source: str,
    source_id: str,
    con: duckdb.DuckDBPyConnection,
) -> None:
    today = date.today()
    if match_date < _MIN_MATCH_DATE:
        msg = f"match_date {match_date} is before 1872"
        log_check(con, layer="bronze", source=source, check_name="date_plausibility",
                  status="fail", details=f"{source_id}: {msg}")
        raise ValueError(msg)
    if match_date > today + timedelta(days=_MAX_FUTURE_DAYS):
        log_check(con, layer="bronze", source=source, check_name="date_plausibility",
                  status="warn",
                  details=f"{source_id}: match_date {match_date} > 48h ahead")
    else:
        log_check(con, layer="bronze", source=source, check_name="date_plausibility",
                  status="pass", details=source_id)
