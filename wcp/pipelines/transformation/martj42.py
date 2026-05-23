"""Transform martj42 bronze records into silver_teams and silver_matches."""

from __future__ import annotations

import csv
import io
import logging
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from wcp.pipelines.validation.silver import validate_matches, check_row_count_delta

log = logging.getLogger(__name__)

_SOURCE = "martj42"


def _slugify(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _team_id(team_name: str) -> str:
    return f"martj42_{_slugify(team_name)}"


def transform(con: duckdb.DuckDBPyConnection) -> None:
    """Promote all successful martj42 bronze records to silver."""
    rows = con.execute(
        """SELECT ingestion_id, raw_path
           FROM bronze_ingestion_log
           WHERE source = 'martj42' AND status = 'success'"""
    ).fetchall()

    if not rows:
        log.info("No martj42 bronze records to transform")
        return

    for ingestion_id, raw_path in rows:
        _transform_file(con, ingestion_id, Path(raw_path))


def _transform_file(
    con: duckdb.DuckDBPyConnection,
    ingestion_id: str,
    path: Path,
) -> None:
    text = path.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    records = list(reader)

    now = datetime.now(timezone.utc)
    teams: dict[str, dict] = {}
    matches: list[dict] = []

    for row in records:
        home_name = row["home_team"].strip()
        away_name = row["away_team"].strip()
        h_id = _team_id(home_name)
        a_id = _team_id(away_name)

        for tid, name in ((h_id, home_name), (a_id, away_name)):
            if tid not in teams:
                teams[tid] = {
                    "team_id": tid,
                    "team_name": name,
                    "country_code": None,
                    "source": _SOURCE,
                    "source_team_id": name,
                    "created_at": now,
                }

        date_str = row["date"].strip()
        hs = row["home_score"].strip()
        as_ = row["away_score"].strip()
        home_score = int(hs) if hs and hs != "NA" else None
        away_score = int(as_) if as_ and as_ != "NA" else None
        neutral = row["neutral"].strip().upper() == "TRUE"
        year = date_str[:4]
        src_match_id = f"{date_str}_{_slugify(home_name)}_{_slugify(away_name)}"

        matches.append({
            "match_id": f"martj42_{src_match_id}",
            "match_date": pd.Timestamp(date_str),
            "home_team_id": h_id,
            "away_team_id": a_id,
            "home_score": home_score,
            "away_score": away_score,
            "competition": row["tournament"].strip(),
            "season": year,
            "stage": None,
            "neutral_venue": neutral,
            "source": _SOURCE,
            "source_match_id": src_match_id,
            "bronze_ingestion_id": ingestion_id,
        })

    # Row count delta: check BEFORE inserting so we catch a degraded source file.
    check_row_count_delta(len(matches), _SOURCE, con)

    _upsert_teams(con, list(teams.values()), now)

    df = pd.DataFrame(matches)
    df = validate_matches(df, _SOURCE, con)
    _upsert_matches(con, df)
    log.info("Promoted %d teams, %d matches from martj42", len(teams), len(matches))


def _upsert_teams(
    con: duckdb.DuckDBPyConnection,
    teams: list[dict],
    created_at: datetime,
) -> None:
    if not teams:
        return
    df = pd.DataFrame(teams)
    con.register("_teams_pending", df)
    try:
        con.execute("""
            INSERT INTO silver_teams
                (team_id, team_name, country_code, source, source_team_id, created_at)
            SELECT team_id, team_name, country_code, source, source_team_id, created_at
            FROM _teams_pending
            ON CONFLICT (team_id) DO NOTHING
        """)
    finally:
        con.unregister("_teams_pending")


def _upsert_matches(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    df = df.copy()
    df["created_at"] = datetime.now(timezone.utc)
    con.register("_matches_pending", df)
    try:
        con.execute("""
            INSERT INTO silver_matches (
                match_id, match_date, home_team_id, away_team_id,
                home_score, away_score, competition, season, stage,
                neutral_venue, source, source_match_id,
                bronze_ingestion_id, created_at
            )
            SELECT
                match_id, match_date, home_team_id, away_team_id,
                home_score, away_score, competition, season, stage,
                neutral_venue, source, source_match_id,
                bronze_ingestion_id, created_at
            FROM _matches_pending
            ON CONFLICT (match_id) DO NOTHING
        """)
    finally:
        con.unregister("_matches_pending")
