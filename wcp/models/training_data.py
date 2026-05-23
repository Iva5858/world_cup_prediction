"""Build a training DataFrame from silver_matches and the feature store.

Uses DuckDB correlated subqueries to join each match with the most recent
feature snapshot strictly before that match's date — the same semantics as
the as-of-date queries used in production inference.  Much faster than
calling store.get_match_features() row-by-row from Python.

Feature groups included:
  ELO            home_elo, away_elo, elo_diff
  Form           home/away points_rate_10, goals_scored_10, goals_conceded_10
  Head-to-head   h2h_win_rate, h2h_goals_for, h2h_goals_against
  Fatigue        home/away days_since_last_match
  Match context  neutral_venue (0/1)
  xG rolling     home/away xg_scored_10, xg_conceded_10  (NULL for non-StatsBomb)
"""

from __future__ import annotations

import duckdb
import pandas as pd

_ELO_DEFAULT = 1500.0


def build(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return a training DataFrame for every completed match in silver_matches."""
    df = con.execute(f"""
        SELECT
            m.match_id,
            m.match_date,
            m.home_team_id,
            m.away_team_id,
            m.home_score,
            m.away_score,
            CASE
                WHEN m.home_score > m.away_score THEN 0
                WHEN m.home_score = m.away_score THEN 1
                ELSE 2
            END::INTEGER AS outcome,

            -- ── ELO ─────────────────────────────────────────────────────────
            COALESCE(
                (SELECT elo_rating FROM feature_elo
                 WHERE team_id = m.home_team_id AND as_of_date < m.match_date
                 ORDER BY as_of_date DESC LIMIT 1),
                {_ELO_DEFAULT}
            ) AS home_elo,

            COALESCE(
                (SELECT elo_rating FROM feature_elo
                 WHERE team_id = m.away_team_id AND as_of_date < m.match_date
                 ORDER BY as_of_date DESC LIMIT 1),
                {_ELO_DEFAULT}
            ) AS away_elo,

            -- ── Recent form ──────────────────────────────────────────────────
            (SELECT points_rate_10 FROM feature_form
             WHERE team_id = m.home_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS home_points_rate_10,

            (SELECT goals_scored_10 FROM feature_form
             WHERE team_id = m.home_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS home_goals_scored_10,

            (SELECT goals_conceded_10 FROM feature_form
             WHERE team_id = m.home_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS home_goals_conceded_10,

            (SELECT points_rate_10 FROM feature_form
             WHERE team_id = m.away_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS away_points_rate_10,

            (SELECT goals_scored_10 FROM feature_form
             WHERE team_id = m.away_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS away_goals_scored_10,

            (SELECT goals_conceded_10 FROM feature_form
             WHERE team_id = m.away_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS away_goals_conceded_10,

            -- ── Head-to-head (home team's perspective) ──────────────────────
            (SELECT AVG(CASE
                          WHEN h.home_team_id = m.home_team_id
                               AND h.home_score > h.away_score THEN 1.0
                          WHEN h.away_team_id = m.home_team_id
                               AND h.away_score > h.home_score THEN 1.0
                          ELSE 0.0 END)
             FROM silver_matches h
             WHERE h.match_date < m.match_date
               AND h.home_score IS NOT NULL
               AND ((h.home_team_id = m.home_team_id AND h.away_team_id = m.away_team_id)
                 OR (h.home_team_id = m.away_team_id AND h.away_team_id = m.home_team_id))
            ) AS h2h_win_rate,

            (SELECT AVG(CASE
                          WHEN h.home_team_id = m.home_team_id THEN h.home_score
                          ELSE h.away_score END)
             FROM silver_matches h
             WHERE h.match_date < m.match_date
               AND h.home_score IS NOT NULL
               AND ((h.home_team_id = m.home_team_id AND h.away_team_id = m.away_team_id)
                 OR (h.home_team_id = m.away_team_id AND h.away_team_id = m.home_team_id))
            ) AS h2h_goals_for,

            (SELECT AVG(CASE
                          WHEN h.home_team_id = m.home_team_id THEN h.away_score
                          ELSE h.home_score END)
             FROM silver_matches h
             WHERE h.match_date < m.match_date
               AND h.home_score IS NOT NULL
               AND ((h.home_team_id = m.home_team_id AND h.away_team_id = m.away_team_id)
                 OR (h.home_team_id = m.away_team_id AND h.away_team_id = m.home_team_id))
            ) AS h2h_goals_against,

            -- ── Fatigue — days since last match ──────────────────────────────
            DATEDIFF('day',
                (SELECT MAX(p.match_date) FROM silver_matches p
                 WHERE p.match_date < m.match_date
                   AND (p.home_team_id = m.home_team_id
                        OR p.away_team_id = m.home_team_id)),
                m.match_date
            ) AS home_days_since_last_match,

            DATEDIFF('day',
                (SELECT MAX(p.match_date) FROM silver_matches p
                 WHERE p.match_date < m.match_date
                   AND (p.home_team_id = m.away_team_id
                        OR p.away_team_id = m.away_team_id)),
                m.match_date
            ) AS away_days_since_last_match,

            -- ── Match context ────────────────────────────────────────────────
            CAST(m.neutral_venue AS INTEGER) * 1.0 AS neutral_venue,

            -- ── xG rolling averages (StatsBomb only; NULL for martj42) ───────
            (SELECT xg_scored_10 FROM feature_xg
             WHERE team_id = m.home_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS home_xg_scored_10,

            (SELECT xg_conceded_10 FROM feature_xg
             WHERE team_id = m.home_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS home_xg_conceded_10,

            (SELECT xg_scored_10 FROM feature_xg
             WHERE team_id = m.away_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS away_xg_scored_10,

            (SELECT xg_conceded_10 FROM feature_xg
             WHERE team_id = m.away_team_id AND as_of_date < m.match_date
             ORDER BY as_of_date DESC LIMIT 1) AS away_xg_conceded_10

        FROM silver_matches m
        WHERE m.home_score IS NOT NULL AND m.away_score IS NOT NULL
        ORDER BY m.match_date, m.match_id
    """).df()

    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    return df


FEATURE_COLS = [
    # ELO
    "home_elo", "away_elo", "elo_diff",
    # Recent form
    "home_points_rate_10", "home_goals_scored_10", "home_goals_conceded_10",
    "away_points_rate_10", "away_goals_scored_10", "away_goals_conceded_10",
    # Head-to-head
    "h2h_win_rate", "h2h_goals_for", "h2h_goals_against",
    # Fatigue
    "home_days_since_last_match", "away_days_since_last_match",
    # Match context
    "neutral_venue",
    # xG rolling averages
    "home_xg_scored_10", "home_xg_conceded_10",
    "away_xg_scored_10", "away_xg_conceded_10",
]

TARGET_COLS = ["home_score", "away_score", "outcome"]

META_COLS = ["match_id", "match_date", "home_team_id", "away_team_id"]
