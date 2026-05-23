"""Transform StatsBomb bronze records into silver_teams and silver_matches."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from wcp.pipelines.validation.silver import validate_matches

log = logging.getLogger(__name__)

_SOURCE = "statsbomb"


def transform(con: duckdb.DuckDBPyConnection) -> None:
    """Promote all successful StatsBomb bronze records to silver."""
    rows = con.execute(
        """SELECT ingestion_id, raw_path
           FROM bronze_ingestion_log
           WHERE source = 'statsbomb' AND status = 'success'"""
    ).fetchall()

    if not rows:
        log.info("No StatsBomb bronze records to transform")
        return

    for ingestion_id, raw_path in rows:
        _transform_file(con, ingestion_id, Path(raw_path))


def _transform_file(
    con: duckdb.DuckDBPyConnection,
    ingestion_id: str,
    path: Path,
) -> None:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    records = envelope["records"]
    if not records:
        log.warning("Empty records in %s", path.name)
        return

    now = datetime.now(timezone.utc)
    teams: dict[str, dict] = {}
    matches: list[dict] = []

    # statsbombpy >= 1.x returns a fully-flattened DataFrame — all nested fields
    # are promoted to top-level columns (home_team_id, home_team, competition_name, etc.)
    for rec in records:
        h_id = f"statsbomb_{rec.get('home_team_id', '')}"
        a_id = f"statsbomb_{rec.get('away_team_id', '')}"
        home_name = rec.get("home_team", "")
        away_name = rec.get("away_team", "")

        for tid, name in ((h_id, home_name), (a_id, away_name)):
            if tid not in teams:
                teams[tid] = {
                    "team_id": tid,
                    "team_name": str(name),
                    "country_code": rec.get(
                        "home_team_country_name" if tid == h_id else "away_team_country_name"
                    ),
                    "source": _SOURCE,
                    "source_team_id": str(tid.replace("statsbomb_", "")),
                    "created_at": now,
                }

        match_id_raw = rec.get("match_id", "")
        date_str = rec.get("match_date", "")
        competition = rec.get("competition_name") or rec.get("competition") or ""
        season = str(rec.get("season") or "")
        stage = rec.get("competition_stage")

        matches.append({
            "match_id": f"statsbomb_{match_id_raw}",
            "match_date": pd.Timestamp(date_str) if date_str else None,
            "home_team_id": h_id,
            "away_team_id": a_id,
            "home_score": rec.get("home_score"),
            "away_score": rec.get("away_score"),
            "competition": str(competition),
            "season": season,
            "stage": str(stage) if stage else None,
            "neutral_venue": False,   # StatsBomb does not expose this field
            "source": _SOURCE,
            "source_match_id": str(match_id_raw),
            "bronze_ingestion_id": ingestion_id,
        })

    _upsert_teams(con, list(teams.values()))

    df = pd.DataFrame(matches)
    df = df.dropna(subset=["match_date"])   # drop records with no date
    if df.empty:
        log.warning("No valid matches in %s after date filter", path.name)
        return
    df = validate_matches(df, _SOURCE, con)
    _upsert_matches(con, df)
    log.info("Promoted %d teams, %d matches from %s", len(teams), len(df), path.name)


def _upsert_teams(con: duckdb.DuckDBPyConnection, teams: list[dict]) -> None:
    if not teams:
        return
    df = pd.DataFrame(teams)
    con.register("_sb_teams_pending", df)
    try:
        con.execute("""
            INSERT INTO silver_teams
                (team_id, team_name, country_code, source, source_team_id, created_at)
            SELECT team_id, team_name, country_code, source, source_team_id, created_at
            FROM _sb_teams_pending
            ON CONFLICT (team_id) DO NOTHING
        """)
    finally:
        con.unregister("_sb_teams_pending")


def _upsert_matches(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    df = df.copy()
    df["created_at"] = datetime.now(timezone.utc)
    con.register("_sb_matches_pending", df)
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
            FROM _sb_matches_pending
            ON CONFLICT (match_id) DO NOTHING
        """)
    finally:
        con.unregister("_sb_matches_pending")
