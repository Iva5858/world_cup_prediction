"""Unified feature API for the feature store.

Entry points:
  build_all(con)               — run all timeline builders (ELO, form, xG)
  get_match_features(...)      — assemble all features for one matchup
"""

from __future__ import annotations

from datetime import date

import duckdb

from wcp.features import elo as elo_mod
from wcp.features import form as form_mod
from wcp.features import hth as hth_mod
from wcp.features import xg as xg_mod


def build_all(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Run all timeline builders.  Returns dict of feature -> rows inserted."""
    return {
        "elo":  elo_mod.build_timeline(con),
        "form": form_mod.build_timeline(con),
        "xg":   xg_mod.build_timeline(con),
    }


def get_match_features(
    home_team_id: str,
    away_team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
    *,
    neutral_venue: bool = False,
) -> dict[str, float | None]:
    """Return all features for a match from home team's perspective.

    Keys returned:
      home_elo, away_elo, elo_diff
      home_points_rate_10, home_goals_scored_10, home_goals_conceded_10
      away_points_rate_10, away_goals_scored_10, away_goals_conceded_10
      h2h_win_rate, h2h_goals_for, h2h_goals_against
      home_days_since_last_match, away_days_since_last_match
      neutral_venue
      home_xg_scored_10, home_xg_conceded_10
      away_xg_scored_10, away_xg_conceded_10
    """
    home_elo = elo_mod.get(home_team_id, as_of_date, con)
    away_elo = elo_mod.get(away_team_id, as_of_date, con)

    home_form = form_mod.get(home_team_id, as_of_date, con)
    away_form = form_mod.get(away_team_id, as_of_date, con)

    home_days = form_mod.get_days_since_last_match(home_team_id, as_of_date, con)
    away_days = form_mod.get_days_since_last_match(away_team_id, as_of_date, con)

    h2h = hth_mod.get(home_team_id, away_team_id, as_of_date, con)

    home_xg = xg_mod.get(home_team_id, as_of_date, con)
    away_xg = xg_mod.get(away_team_id, as_of_date, con)

    return {
        "home_elo":  home_elo,
        "away_elo":  away_elo,
        "elo_diff":  home_elo - away_elo,
        "home_points_rate_10":    home_form["points_rate_10"],
        "home_goals_scored_10":   home_form["goals_scored_10"],
        "home_goals_conceded_10": home_form["goals_conceded_10"],
        "away_points_rate_10":    away_form["points_rate_10"],
        "away_goals_scored_10":   away_form["goals_scored_10"],
        "away_goals_conceded_10": away_form["goals_conceded_10"],
        "h2h_win_rate":    h2h["h2h_win_rate"],
        "h2h_goals_for":   h2h["h2h_goals_for"],
        "h2h_goals_against": h2h["h2h_goals_against"],
        "home_days_since_last_match": home_days,
        "away_days_since_last_match": away_days,
        "neutral_venue":   1.0 if neutral_venue else 0.0,
        "home_xg_scored_10":   home_xg["xg_scored_10"],
        "home_xg_conceded_10": home_xg["xg_conceded_10"],
        "away_xg_scored_10":   away_xg["xg_scored_10"],
        "away_xg_conceded_10": away_xg["xg_conceded_10"],
    }
