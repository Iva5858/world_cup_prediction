"""Ingest StatsBomb shot-event data and aggregate per-match expected goals.

For each match already in silver_matches (source='statsbomb') that does not yet
have an entry in match_xg, this job:
  1. Fetches events from the StatsBomb open-data repository via statsbombpy.
  2. Filters to Shot events and sums shot_statsbomb_xg per team.
  3. Inserts (match_id, home_xg, away_xg) into match_xg.

# DEBT: Full event streams are not written to the bronze layer — they are
# aggregated in-memory because ~1K events × 3,464 matches × avg 100 KB each
# is impractical to store.  match_xg acts as a derived silver record.
# If event-level replay is ever needed, re-ingest from statsbombpy directly.

Usage:
    python -m wcp.pipelines.ingestion.statsbomb_events
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

import wcp.db as db

log = logging.getLogger(__name__)


def ingest_match_xg(con) -> int:
    """Fetch StatsBomb events for unprocessed matches; write xG to match_xg.

    Returns the number of new match_xg rows inserted.
    """
    try:
        from statsbombpy import sb
    except ImportError:
        raise RuntimeError("statsbombpy not installed. Run: pip install statsbombpy")

    rows = con.execute("""
        SELECT m.match_id, m.source_match_id, m.home_team_id, m.away_team_id
        FROM silver_matches m
        LEFT JOIN match_xg x ON x.match_id = m.match_id
        WHERE m.source = 'statsbomb' AND x.match_id IS NULL
        ORDER BY m.match_date
    """).fetchall()

    if not rows:
        log.info("match_xg: all StatsBomb matches already processed")
        return 0

    log.info("match_xg: processing %d matches …", len(rows))

    # Build team_id → team_name lookup for StatsBomb teams.
    team_names: dict[str, str] = dict(
        con.execute(
            "SELECT team_id, team_name FROM silver_teams WHERE source = 'statsbomb'"
        ).fetchall()
    )

    records: list[dict] = []
    for i, (match_id, source_match_id, home_team_id, away_team_id) in enumerate(rows):
        if (i + 1) % 200 == 0:
            log.info("  … %d / %d", i + 1, len(rows))
        try:
            events = sb.events(match_id=int(source_match_id))
        except Exception as exc:
            log.debug("Could not fetch events match=%s: %s", source_match_id, exc)
            continue

        if "type" not in events.columns or "shot_statsbomb_xg" not in events.columns:
            records.append({"match_id": match_id, "home_xg": 0.0, "away_xg": 0.0})
            continue

        shots = events[events["type"] == "Shot"]
        if shots.empty or "team" not in shots.columns:
            records.append({"match_id": match_id, "home_xg": 0.0, "away_xg": 0.0})
            continue

        home_name = team_names.get(home_team_id, "")
        away_name = team_names.get(away_team_id, "")

        home_xg = float(
            shots.loc[shots["team"] == home_name, "shot_statsbomb_xg"].sum()
        )
        away_xg = float(
            shots.loc[shots["team"] == away_name, "shot_statsbomb_xg"].sum()
        )
        records.append({"match_id": match_id, "home_xg": home_xg, "away_xg": away_xg})

    if not records:
        return 0

    df = pd.DataFrame(records)
    con.register("_xg_match_pending", df)
    try:
        con.execute("""
            INSERT INTO match_xg (match_id, home_xg, away_xg)
            SELECT match_id, home_xg, away_xg
            FROM _xg_match_pending
            ON CONFLICT (match_id) DO NOTHING
        """)
    finally:
        con.unregister("_xg_match_pending")

    log.info("match_xg: inserted %d rows", len(records))
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )
    db.init_schema()
    con = db.connect()
    try:
        n = ingest_match_xg(con)
        log.info("Done — %d rows inserted into match_xg", n)
    finally:
        con.close()
