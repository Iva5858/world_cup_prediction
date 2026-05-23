# wcp.dev_utils — development convenience helpers.
# Importable by notebooks and wcp.dashboard only.
# Must never be imported by wcp.models, wcp.features, wcp.pipelines,
# wcp.simulator, or wcp.backtest.

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

import wcp.db as _db


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection. Defaults to read-only for notebook safety."""
    return _db.connect(read_only=read_only)


def query(sql: str, **params) -> pd.DataFrame:
    """Run a SQL query and return a DataFrame. Convenience for notebooks."""
    con = _db.connect(read_only=True)
    try:
        if params:
            return con.execute(sql, list(params.values())).df()
        return con.execute(sql).df()
    finally:
        con.close()


def silver_matches(source: str | None = None) -> pd.DataFrame:
    """Return silver_matches as a DataFrame, optionally filtered by source."""
    if source:
        return query("SELECT * FROM silver_matches WHERE source = ?", source=source)
    return query("SELECT * FROM silver_matches")


def silver_teams(source: str | None = None) -> pd.DataFrame:
    """Return silver_teams as a DataFrame, optionally filtered by source."""
    if source:
        return query("SELECT * FROM silver_teams WHERE source = ?", source=source)
    return query("SELECT * FROM silver_teams")


def get_match_features(
    home_team_id: str,
    away_team_id: str,
    as_of_date: date,
) -> dict:
    """Return all features for a matchup. Convenience wrapper for notebooks."""
    from wcp.features.store import get_match_features as _get
    con = _db.connect(read_only=True)
    try:
        return _get(home_team_id, away_team_id, as_of_date, con)
    finally:
        con.close()


def feature_elo(team_id: str | None = None) -> pd.DataFrame:
    """Return feature_elo rows as a DataFrame, optionally filtered by team."""
    if team_id:
        return query("SELECT * FROM feature_elo WHERE team_id = ? ORDER BY as_of_date", team_id=team_id)
    return query("SELECT * FROM feature_elo ORDER BY team_id, as_of_date")


def feature_form(team_id: str | None = None) -> pd.DataFrame:
    """Return feature_form rows as a DataFrame, optionally filtered by team."""
    if team_id:
        return query("SELECT * FROM feature_form WHERE team_id = ? ORDER BY as_of_date", team_id=team_id)
    return query("SELECT * FROM feature_form ORDER BY team_id, as_of_date")


def validation_summary() -> pd.DataFrame:
    """Return the latest validation status per layer and source."""
    return query("""
        SELECT layer, source, check_name, status, details, ts
        FROM validation_log
        ORDER BY ts DESC
        LIMIT 200
    """)


def backtest_summary() -> pd.DataFrame:
    """Return all backtest runs with their summary metrics."""
    return query("""
        SELECT run_id, start_date, end_date, model_names,
               n_predictions, metrics_json, started_at, finished_at
        FROM backtest_runs
        ORDER BY started_at DESC
    """)


def tournament_fixtures(stage: str | None = None) -> pd.DataFrame:
    """Return tournament fixtures with resolved team names, optionally filtered by stage."""
    where = f"AND f.stage = '{stage}'" if stage else ""
    return query(f"""
        SELECT f.fixture_id, f.stage, f.match_date,
               COALESCE(ht.team_name, f.home_source, '?') AS home_team,
               COALESCE(awt.team_name, f.away_source, '?') AS away_team,
               f.status,
               r.home_score, r.away_score, r.home_score_pen, r.away_score_pen,
               r.result_source
        FROM tournament_fixtures f
        LEFT JOIN tournament_teams ht  ON f.home_team_id = ht.team_id
        LEFT JOIN tournament_teams awt ON f.away_team_id = awt.team_id
        LEFT JOIN tournament_results r  ON f.fixture_id  = r.fixture_id
        WHERE 1=1 {where}
        ORDER BY f.stage, f.fixture_id
    """)


def tournament_standings(group_id: str | None = None) -> pd.DataFrame:
    """Return current group standings (all groups, or a specific one)."""
    from wcp.simulator import bracket as _bracket
    con = _db.connect(read_only=True)
    try:
        return _bracket.get_group_standings(con, group_id)
    finally:
        con.close()


def backtest_predictions(
    backtest_run_id: str | None = None,
    model_name: str | None = None,
    deduplicated: bool = True,
) -> pd.DataFrame:
    """Return backtest predictions, optionally filtered and deduplicated.

    With deduplicated=True (default), returns one prediction per
    (model_name, match_id) using the latest available training cutoff.
    """
    filters = []
    if backtest_run_id:
        filters.append(f"backtest_run_id = '{backtest_run_id}'")
    if model_name:
        filters.append(f"model_name = '{model_name}'")
    where = f"WHERE {' AND '.join(filters)}" if filters else ""

    if deduplicated:
        sql = f"""
            SELECT DISTINCT ON (model_name, match_id) *
            FROM backtest_predictions
            {where}
            ORDER BY model_name, match_id, train_cutoff DESC
        """
    else:
        sql = f"SELECT * FROM backtest_predictions {where} ORDER BY match_date"

    return query(sql)
