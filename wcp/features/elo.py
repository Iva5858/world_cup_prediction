"""ELO rating feature.

ELO is built by processing silver_matches in strict chronological order.
After processing all matches on date D, the resulting ELO is stored with
as_of_date = D.  To predict a match on date P:

    SELECT elo_rating FROM feature_elo
    WHERE team_id = ? AND as_of_date < P
    ORDER BY as_of_date DESC LIMIT 1

This guarantees no data leakage: only matches strictly before the prediction
date are used.

K-factor and initial rating come from config.yaml (features.elo.*).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def _elo_params() -> tuple[float, float]:
    cfg = _cfg()
    p = cfg.get("features", {}).get("elo", {})
    return float(p.get("k_factor", 20)), float(p.get("initial_rating", 1500))


def build_timeline(con: duckdb.DuckDBPyConnection) -> int:
    """Compute ELO for all teams at all historical match dates.

    Processes every match in chronological order. The ELO stored for date D
    reflects all matches played on or before D (valid for predictions on D+1
    and later).

    Returns number of (team_id, as_of_date) rows inserted.
    """
    k, initial = _elo_params()

    matches = con.execute("""
        SELECT match_date::DATE AS match_date,
               match_id,
               home_team_id,
               away_team_id,
               home_score,
               away_score
        FROM silver_matches
        WHERE home_score IS NOT NULL AND away_score IS NOT NULL
        ORDER BY match_date, match_id
    """).df()

    if matches.empty:
        return 0

    elo: dict[str, float] = {}
    records: list[dict] = []

    for match_date, day_grp in matches.groupby("match_date", sort=True):
        for _, row in day_grp.iterrows():
            h = row["home_team_id"]
            a = row["away_team_id"]
            r_h = elo.get(h, initial)
            r_a = elo.get(a, initial)

            e_h = 1.0 / (1.0 + 10.0 ** ((r_a - r_h) / 400.0))
            if row["home_score"] > row["away_score"]:
                s_h = 1.0
            elif row["home_score"] == row["away_score"]:
                s_h = 0.5
            else:
                s_h = 0.0

            elo[h] = r_h + k * (s_h - e_h)
            elo[a] = r_a + k * ((1.0 - s_h) - (1.0 - e_h))

        # Snapshot the full ELO state after processing today's matches.
        # This as_of_date value is valid for predictions on any later date.
        for team_id, rating in elo.items():
            records.append({
                "team_id": team_id,
                "as_of_date": match_date,
                "elo_rating": rating,
            })

    df = pd.DataFrame(records)
    con.register("_elo_pending", df)
    try:
        before = con.execute("SELECT COUNT(*) FROM feature_elo").fetchone()[0]
        con.execute("""
            INSERT INTO feature_elo (team_id, as_of_date, elo_rating)
            SELECT team_id, as_of_date, elo_rating FROM _elo_pending
            ON CONFLICT (team_id, as_of_date) DO NOTHING
        """)
        after = con.execute("SELECT COUNT(*) FROM feature_elo").fetchone()[0]
    finally:
        con.unregister("_elo_pending")

    return after - before


def get(team_id: str, as_of_date: date, con: duckdb.DuckDBPyConnection) -> float:
    """Return ELO for team strictly before as_of_date.

    Falls back to the configured initial rating if no history exists.
    """
    _, initial = _elo_params()
    row = con.execute(
        """SELECT elo_rating FROM feature_elo
           WHERE team_id = ? AND as_of_date < ?
           ORDER BY as_of_date DESC LIMIT 1""",
        [team_id, as_of_date],
    ).fetchone()
    return float(row[0]) if row else initial
