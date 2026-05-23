"""Rolling expected-goals (xG) feature.

Reads per-match xG totals from match_xg (populated by
wcp.pipelines.ingestion.statsbomb_events) and computes per-team rolling
averages over the last N matches, following the same exponential-decay
weighting used by wcp.features.form.

Only StatsBomb-sourced matches have xG data; martj42 matches are absent
from match_xg, so most teams will have NULL xg features for their
pre-StatsBomb-era matches.  NULL values are handled by SimpleImputer
in each model.

Tables:
    match_xg   (input)  — one row per statsbomb match with home_xg, away_xg
    feature_xg (output) — (team_id, as_of_date, xg_scored_10, xg_conceded_10)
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


def _xg_params() -> tuple[int, float]:
    with open(_CONFIG_PATH) as fh:
        cfg = yaml.safe_load(fh)
    p = cfg.get("features", {}).get("form", {})
    return int(p.get("n_matches", 10)), float(p.get("decay", 0.9))


def build_timeline(con: duckdb.DuckDBPyConnection) -> int:
    """Compute rolling xG averages for all teams with match_xg data.

    For each team's i-th match (chronologically), stores the rolling average
    over matches 0..i-1 (strictly before) as as_of_date = match_date of match i.

    Returns number of rows inserted into feature_xg.
    """
    n, decay = _xg_params()

    df = con.execute("""
        SELECT m.match_date::DATE AS match_date,
               m.match_id,
               m.home_team_id,
               m.away_team_id,
               x.home_xg,
               x.away_xg
        FROM match_xg x
        JOIN silver_matches m ON m.match_id = x.match_id
        ORDER BY m.match_date, m.match_id
    """).df()

    if df.empty:
        return 0

    home = df[["match_date", "match_id", "home_team_id", "home_xg", "away_xg"]].copy()
    home.columns = ["match_date", "match_id", "team_id", "xg_scored", "xg_conceded"]

    away = df[["match_date", "match_id", "away_team_id", "away_xg", "home_xg"]].copy()
    away.columns = ["match_date", "match_id", "team_id", "xg_scored", "xg_conceded"]

    team_matches = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["team_id", "match_date", "match_id"])
        .reset_index(drop=True)
    )

    all_records: list[dict] = []

    for team_id, tdf in team_matches.groupby("team_id", sort=True):
        tdf = tdf.reset_index(drop=True)
        xgs_arr = tdf["xg_scored"].to_numpy(dtype=float)
        xgc_arr = tdf["xg_conceded"].to_numpy(dtype=float)

        for i in range(len(tdf)):
            start = max(0, i - n)
            window_len = i - start

            if window_len == 0:
                xs, xc = None, None
            else:
                raw_w = np.array(
                    [decay ** (window_len - 1 - j) for j in range(window_len)]
                )
                w = raw_w / raw_w.sum()
                xs = float(np.dot(xgs_arr[start:i], w))
                xc = float(np.dot(xgc_arr[start:i], w))

            all_records.append({
                "team_id":       team_id,
                "as_of_date":    tdf.at[i, "match_date"],
                "xg_scored_10":  xs,
                "xg_conceded_10": xc,
            })

    if not all_records:
        return 0

    df_out = pd.DataFrame(all_records)
    con.register("_xg_pending", df_out)
    try:
        before = con.execute("SELECT COUNT(*) FROM feature_xg").fetchone()[0]
        con.execute("""
            INSERT INTO feature_xg (team_id, as_of_date, xg_scored_10, xg_conceded_10)
            SELECT team_id, as_of_date, xg_scored_10, xg_conceded_10
            FROM _xg_pending
            ON CONFLICT (team_id, as_of_date) DO NOTHING
        """)
        after = con.execute("SELECT COUNT(*) FROM feature_xg").fetchone()[0]
    finally:
        con.unregister("_xg_pending")

    return after - before


def get(
    team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> dict[str, float | None]:
    """Return xG features for team strictly before as_of_date."""
    row = con.execute(
        """SELECT xg_scored_10, xg_conceded_10
           FROM feature_xg
           WHERE team_id = ? AND as_of_date < ?
           ORDER BY as_of_date DESC LIMIT 1""",
        [team_id, as_of_date],
    ).fetchone()
    if row:
        return {
            "xg_scored_10":  float(row[0]) if row[0] is not None else None,
            "xg_conceded_10": float(row[1]) if row[1] is not None else None,
        }
    return {"xg_scored_10": None, "xg_conceded_10": None}
