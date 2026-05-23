"""Validation gates for data entering the silver layer.

All checks run BEFORE a batch is written to silver_matches / silver_teams.
Hard failures raise ValueError; soft warnings are logged but do not block.
"""

from __future__ import annotations

import logging

import duckdb
import pandas as pd

from wcp.pipelines.schemas.silver_v1 import SilverMatchSchemaV1
from wcp.pipelines.validation.reporter import log_check

log = logging.getLogger(__name__)


def validate_matches(
    df: pd.DataFrame,
    source: str,
    con: duckdb.DuckDBPyConnection,
) -> pd.DataFrame:
    """Run all silver match validations. Returns validated DataFrame.

    Raises ValueError on any hard failure so the caller does not write
    corrupt data to silver.
    """
    # 1. Pandera schema — null checks, score range, type coercion
    try:
        validated = SilverMatchSchemaV1.validate(df, lazy=True)
        log_check(con, layer="silver", source=source, check_name="pandera_schema",
                  status="pass", details=f"{len(df)} rows")
    except Exception as exc:
        log_check(con, layer="silver", source=source, check_name="pandera_schema",
                  status="fail", details=str(exc)[:500])
        raise ValueError(f"Pandera validation failed for {source}") from exc

    # 2. Score range sanity — warn (don't reject) on scores > 20.
    # Extreme but legitimate results exist (e.g. Australia 31–0 American Samoa).
    for col in ("home_score", "away_score"):
        outliers = df[df[col].notna() & (df[col] > 20)]
        if not outliers.empty:
            sample = outliers[["match_id", col]].head(5).to_dict(orient="records")
            log_check(con, layer="silver", source=source, check_name="score_range",
                      status="warn",
                      details=f"{len(outliers)} {col} > 20; sample={sample}")
            log.warning("[%s] %d rows with %s > 20 — flagged for review", source, len(outliers), col)
        else:
            log_check(con, layer="silver", source=source, check_name="score_range",
                      status="pass", details=f"{col} all ≤ 20")

    # 3. Referential integrity: every team_id in the batch must exist in silver_teams
    known_teams = {
        row[0] for row in con.execute("SELECT team_id FROM silver_teams").fetchall()
    }
    unknown = (
        set(df["home_team_id"]) | set(df["away_team_id"])
    ) - known_teams
    if unknown:
        msg = f"Unknown team_ids: {sorted(unknown)[:10]}"
        log_check(con, layer="silver", source=source,
                  check_name="team_referential_integrity",
                  status="fail", details=msg)
        raise ValueError(f"Referential integrity failure for {source}: {msg}")
    log_check(con, layer="silver", source=source,
              check_name="team_referential_integrity",
              status="pass", details=f"{len(df)} rows OK")

    return validated


def check_row_count_delta(
    new_count: int,
    source: str,
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Job-level check: halt if the full reload produces < 80% of prior row count.

    Call this ONCE per full-reload job (e.g. martj42 CSV re-download), not
    per batch. Not appropriate for incremental per-file sources like StatsBomb.
    """
    prev_count = con.execute(
        "SELECT COUNT(*) FROM silver_matches WHERE source = ?", [source]
    ).fetchone()[0]
    if prev_count > 0 and new_count < 0.8 * prev_count:
        msg = f"Full reload produced {new_count} rows, < 80% of prior {prev_count}"
        log_check(con, layer="silver", source=source, check_name="row_count_delta",
                  status="fail", details=msg)
        raise ValueError(f"Row count delta failure for {source}: {msg}")
    log_check(con, layer="silver", source=source, check_name="row_count_delta",
              status="pass", details=f"new={new_count} prior={prev_count}")
