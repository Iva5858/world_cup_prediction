"""Recent form and fatigue features.

For each (team_id, match_date) pair in silver_matches, computes:
  - points_rate_10   weighted average points/match over last N matches (3/1/0)
  - goals_scored_10  weighted average goals scored/match over last N
  - goals_conceded_10 weighted average goals conceded/match over last N

Recency weighting: exponential decay.  The most recent match gets weight 1,
the one before gets weight decay^1, etc.  Weights are normalised to sum to 1.

days_since_last_match is computed on-demand (not cached) since it depends on
the actual prediction date, not just on match history.

N and decay come from config.yaml (features.form.*).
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


def _form_params() -> tuple[int, float]:
    cfg = _cfg()
    p = cfg.get("features", {}).get("form", {})
    return int(p.get("n_matches", 10)), float(p.get("decay", 0.9))


def build_timeline(con: duckdb.DuckDBPyConnection) -> int:
    """Compute form features for all teams at all historical match dates.

    For each team and each match they played, records the form computed from
    their last N matches BEFORE that date.  The stored as_of_date = the date
    of that match; the values reflect all matches strictly before it.

    Returns number of rows inserted.
    """
    n, decay = _form_params()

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

    # Expand to one row per team per match
    home = matches[["match_date", "match_id", "home_team_id",
                    "home_score", "away_score"]].copy()
    home.columns = ["match_date", "match_id", "team_id", "gf", "ga"]
    home["pts"] = np.where(home.gf > home.ga, 3, np.where(home.gf == home.ga, 1, 0))

    away = matches[["match_date", "match_id", "away_team_id",
                    "away_score", "home_score"]].copy()
    away.columns = ["match_date", "match_id", "team_id", "gf", "ga"]
    away["pts"] = np.where(away.gf > away.ga, 3, np.where(away.gf == away.ga, 1, 0))

    team_matches = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["team_id", "match_date", "match_id"])
        .reset_index(drop=True)
    )

    all_records: list[dict] = []

    for team_id, tdf in team_matches.groupby("team_id", sort=True):
        tdf = tdf.reset_index(drop=True)
        pts_arr = tdf["pts"].to_numpy(dtype=float)
        gf_arr = tdf["gf"].to_numpy(dtype=float)
        ga_arr = tdf["ga"].to_numpy(dtype=float)

        for i in range(len(tdf)):
            start = max(0, i - n)
            window_len = i - start          # number of prior matches available

            if window_len == 0:
                pr, gs, gc = None, None, None
            else:
                # weights: most recent has highest weight
                raw_w = np.array([decay ** (window_len - 1 - j)
                                  for j in range(window_len)])
                w = raw_w / raw_w.sum()
                pr = float(np.dot(pts_arr[start:i], w))
                gs = float(np.dot(gf_arr[start:i], w))
                gc = float(np.dot(ga_arr[start:i], w))

            all_records.append({
                "team_id": team_id,
                "as_of_date": tdf.at[i, "match_date"],
                "points_rate_10": pr,
                "goals_scored_10": gs,
                "goals_conceded_10": gc,
            })

    if not all_records:
        return 0

    df = pd.DataFrame(all_records)
    con.register("_form_pending", df)
    try:
        before = con.execute("SELECT COUNT(*) FROM feature_form").fetchone()[0]
        con.execute("""
            INSERT INTO feature_form
                (team_id, as_of_date, points_rate_10, goals_scored_10, goals_conceded_10)
            SELECT team_id, as_of_date, points_rate_10, goals_scored_10, goals_conceded_10
            FROM _form_pending
            ON CONFLICT (team_id, as_of_date) DO NOTHING
        """)
        after = con.execute("SELECT COUNT(*) FROM feature_form").fetchone()[0]
    finally:
        con.unregister("_form_pending")

    return after - before


def get(
    team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> dict[str, float | None]:
    """Return form features for team strictly before as_of_date."""
    row = con.execute(
        """SELECT points_rate_10, goals_scored_10, goals_conceded_10
           FROM feature_form
           WHERE team_id = ? AND as_of_date < ?
           ORDER BY as_of_date DESC LIMIT 1""",
        [team_id, as_of_date],
    ).fetchone()
    if row:
        return {
            "points_rate_10": float(row[0]) if row[0] is not None else None,
            "goals_scored_10": float(row[1]) if row[1] is not None else None,
            "goals_conceded_10": float(row[2]) if row[2] is not None else None,
        }
    return {"points_rate_10": None, "goals_scored_10": None, "goals_conceded_10": None}


def get_days_since_last_match(
    team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> float | None:
    """Return days between team's last match and as_of_date.

    Computed on-demand from silver_matches (not cached) because the value
    depends on the specific prediction date, not just on match history.
    """
    row = con.execute(
        """SELECT DATEDIFF('day', MAX(match_date), ?)
           FROM silver_matches
           WHERE (home_team_id = ? OR away_team_id = ?)
             AND match_date < ?""",
        [as_of_date, team_id, team_id, as_of_date],
    ).fetchone()
    val = row[0] if row else None
    return float(val) if val is not None else None
