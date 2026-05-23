"""Head-to-head (H2H) feature.

Computes historical matchup statistics between two specific teams,
using only matches strictly before as_of_date.

All values are from home_team_id's perspective:
  - h2h_win_rate   fraction of prior H2H matches home team won
  - h2h_goals_for  average goals home team scored in H2H matches
  - h2h_goals_against average goals home team conceded in H2H matches

Returns None for all fields when no prior H2H exists.
"""

from __future__ import annotations

from datetime import date

import duckdb


def get(
    home_team_id: str,
    away_team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> dict[str, float | None]:
    """Return H2H stats from home_team_id's perspective, before as_of_date."""
    row = con.execute(
        """SELECT
               COUNT(*)                            AS n,
               AVG(CASE
                     WHEN home_team_id = ? AND home_score > away_score THEN 1.0
                     WHEN away_team_id = ? AND away_score > home_score THEN 1.0
                     ELSE 0.0 END)                AS win_rate,
               AVG(CASE
                     WHEN home_team_id = ? THEN home_score
                     ELSE away_score END)          AS goals_for,
               AVG(CASE
                     WHEN home_team_id = ? THEN away_score
                     ELSE home_score END)          AS goals_against
           FROM silver_matches
           WHERE match_date < ?
             AND ((home_team_id = ? AND away_team_id = ?)
                  OR (home_team_id = ? AND away_team_id = ?))
             AND home_score IS NOT NULL""",
        [
            home_team_id, home_team_id,
            home_team_id,
            home_team_id,
            as_of_date,
            home_team_id, away_team_id,
            away_team_id, home_team_id,
        ],
    ).fetchone()

    n = row[0] if row else 0
    if not n:
        return {"h2h_win_rate": None, "h2h_goals_for": None, "h2h_goals_against": None}

    return {
        "h2h_win_rate": float(row[1]) if row[1] is not None else None,
        "h2h_goals_for": float(row[2]) if row[2] is not None else None,
        "h2h_goals_against": float(row[3]) if row[3] is not None else None,
    }
