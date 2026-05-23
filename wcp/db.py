"""Shared DuckDB connection and schema initialization.

All layers that need database access import from here. This module owns
the schema definition — changes here are the canonical migration path.
"""

from __future__ import annotations

import duckdb
import yaml
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def check_available() -> str | None:
    """Return None if the DB is readable, or an error message string if locked/unavailable."""
    try:
        con = connect(read_only=True)
        con.close()
        return None
    except Exception as exc:
        return str(exc)


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection to the configured database file."""
    cfg = _cfg()
    db_path = _PROJECT_ROOT / cfg["data"]["duckdb_path"]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path), read_only=read_only)


def init_schema() -> None:
    """Create all tables if absent. Safe to call multiple times (idempotent)."""
    con = connect()
    try:
        _create_tables(con)
    finally:
        con.close()


def _create_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS bronze_ingestion_log (
            ingestion_id  VARCHAR PRIMARY KEY,
            source        VARCHAR NOT NULL,
            source_id     VARCHAR NOT NULL,
            ingestion_ts  TIMESTAMP NOT NULL,
            raw_path      VARCHAR NOT NULL,
            status        VARCHAR NOT NULL
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS silver_teams (
            team_id        VARCHAR PRIMARY KEY,
            team_name      VARCHAR NOT NULL,
            country_code   VARCHAR,
            source         VARCHAR NOT NULL,
            source_team_id VARCHAR NOT NULL,
            created_at     TIMESTAMP NOT NULL
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS silver_matches (
            match_id            VARCHAR PRIMARY KEY,
            match_date          DATE NOT NULL,
            home_team_id        VARCHAR NOT NULL,
            away_team_id        VARCHAR NOT NULL,
            home_score          INTEGER,
            away_score          INTEGER,
            competition         VARCHAR NOT NULL,
            season              VARCHAR NOT NULL,
            stage               VARCHAR,
            neutral_venue       BOOLEAN NOT NULL DEFAULT false,
            source              VARCHAR NOT NULL,
            source_match_id     VARCHAR NOT NULL,
            bronze_ingestion_id VARCHAR NOT NULL,
            created_at          TIMESTAMP NOT NULL
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS validation_log (
            log_id     VARCHAR PRIMARY KEY,
            layer      VARCHAR NOT NULL,
            source     VARCHAR NOT NULL,
            check_name VARCHAR NOT NULL,
            status     VARCHAR NOT NULL,
            details    VARCHAR,
            ts         TIMESTAMP NOT NULL
        )
    """)

    # Feature store — one table per feature group.
    # as_of_date semantics: the row's values were computed from all matches
    # with match_date <= as_of_date.  To query "as of prediction date D":
    #   WHERE as_of_date < D  ORDER BY as_of_date DESC  LIMIT 1
    con.execute("""
        CREATE TABLE IF NOT EXISTS feature_elo (
            team_id     VARCHAR NOT NULL,
            as_of_date  DATE    NOT NULL,
            elo_rating  DOUBLE  NOT NULL,
            PRIMARY KEY (team_id, as_of_date)
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS feature_form (
            team_id           VARCHAR NOT NULL,
            as_of_date        DATE    NOT NULL,
            points_rate_10    DOUBLE,
            goals_scored_10   DOUBLE,
            goals_conceded_10 DOUBLE,
            PRIMARY KEY (team_id, as_of_date)
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS model_runs (
            run_id        VARCHAR PRIMARY KEY,
            model_name    VARCHAR NOT NULL,
            mlflow_run_id VARCHAR,
            trained_at    TIMESTAMPTZ NOT NULL,
            n_samples     INTEGER,
            features_json VARCHAR,
            metrics_json  VARCHAR
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS backtest_runs (
            run_id       VARCHAR PRIMARY KEY,
            start_date   DATE    NOT NULL,
            end_date     DATE    NOT NULL,
            model_names  VARCHAR NOT NULL,
            n_windows    INTEGER,
            n_predictions INTEGER,
            metrics_json VARCHAR,
            started_at   TIMESTAMPTZ NOT NULL,
            finished_at  TIMESTAMPTZ
        )
    """)

    # One row per (model, match, training-cutoff).  Overlapping evaluation
    # windows mean a match can appear multiple times with different train_cutoffs.
    # Use train_cutoff to select the "latest available model" per match for metrics.
    con.execute("""
        CREATE TABLE IF NOT EXISTS backtest_predictions (
            pred_id           VARCHAR PRIMARY KEY,
            backtest_run_id   VARCHAR NOT NULL,
            match_id          VARCHAR NOT NULL,
            match_date        DATE    NOT NULL,
            home_team_id      VARCHAR NOT NULL,
            away_team_id      VARCHAR NOT NULL,
            model_name        VARCHAR NOT NULL,
            train_cutoff      DATE    NOT NULL,
            p_home_win        DOUBLE  NOT NULL,
            p_draw            DOUBLE  NOT NULL,
            p_away_win        DOUBLE  NOT NULL,
            home_xg           DOUBLE,
            away_xg           DOUBLE,
            actual_outcome    INTEGER NOT NULL,
            actual_home_score INTEGER NOT NULL,
            actual_away_score INTEGER NOT NULL,
            features_json     VARCHAR NOT NULL,
            logged_at         TIMESTAMPTZ NOT NULL
        )
    """)

    # -------------------------------------------------------------------------
    # Tournament state machine (Milestone 5)
    # -------------------------------------------------------------------------

    # One row per qualified team.  team_id references silver_teams where
    # available; some small nations may not have historical match data.
    con.execute("""
        CREATE TABLE IF NOT EXISTS tournament_teams (
            team_id       VARCHAR PRIMARY KEY,
            team_name     VARCHAR NOT NULL,
            group_id      VARCHAR NOT NULL,
            confederation VARCHAR NOT NULL,
            is_host       BOOLEAN NOT NULL DEFAULT false
        )
    """)

    # All tournament fixtures: 72 group-stage + 32 knockout = 104 total.
    # home_team_id / away_team_id are NULL for unresolved knockout slots;
    # home_source / away_source hold slot descriptors that advance_bracket()
    # resolves: '1A' (winner of group A), '2B' (runner-up B),
    # '3best_1' (best 3rd-placed team ranked 1st), 'W_R32_01' (winner of R32_01),
    # 'L_SF_01' (loser of SF_01 — used only for the 3rd-place match).
    con.execute("""
        CREATE TABLE IF NOT EXISTS tournament_fixtures (
            fixture_id    VARCHAR PRIMARY KEY,
            stage         VARCHAR NOT NULL,
            round_slot    VARCHAR NOT NULL,
            home_team_id  VARCHAR,
            away_team_id  VARCHAR,
            home_source   VARCHAR,
            away_source   VARCHAR,
            match_date    DATE,
            venue         VARCHAR,
            status        VARCHAR NOT NULL DEFAULT 'scheduled'
        )
    """)

    # Actual scores; one row per completed fixture.
    # home_score_pen / away_score_pen are non-null only for knockout matches
    # decided by penalty shootout (the 90+ET score is stored in home/away_score).
    con.execute("""
        CREATE TABLE IF NOT EXISTS tournament_results (
            fixture_id     VARCHAR PRIMARY KEY,
            home_score     INTEGER NOT NULL,
            away_score     INTEGER NOT NULL,
            home_score_pen INTEGER,
            away_score_pen INTEGER,
            result_source  VARCHAR NOT NULL DEFAULT 'manual',
            recorded_at    TIMESTAMPTZ NOT NULL
        )
    """)

    # Single-row control table.  pending_resimulation is set to true whenever a
    # new result is recorded; the live-update loop (Milestone 6) clears it after
    # each Monte Carlo pass.
    con.execute("""
        CREATE TABLE IF NOT EXISTS simulation_control (
            id                   INTEGER PRIMARY KEY,
            pending_resimulation BOOLEAN NOT NULL DEFAULT false,
            last_result_at       TIMESTAMPTZ,
            last_sim_at          TIMESTAMPTZ
        )
    """)
    con.execute("""
        INSERT INTO simulation_control (id, pending_resimulation)
        VALUES (1, false)
        ON CONFLICT (id) DO NOTHING
    """)

    # Monte Carlo output — one row per (sim_run, team, round).
    # probability = count_reached / n_iterations.
    # round values: group_exit, r32, r16, qf, sf, 3rd_place, final, winner.
    con.execute("""
        CREATE TABLE IF NOT EXISTS simulation_results (
            sim_run_id   VARCHAR NOT NULL,
            team_id      VARCHAR NOT NULL,
            round        VARCHAR NOT NULL,
            probability  DOUBLE  NOT NULL,
            n_iterations INTEGER NOT NULL,
            model_name   VARCHAR NOT NULL,
            simulated_at TIMESTAMPTZ NOT NULL,
            PRIMARY KEY (sim_run_id, team_id, round)
        )
    """)

    # -------------------------------------------------------------------------
    # xG feature store (Milestone 9 — feature expansion)
    # -------------------------------------------------------------------------

    # Per-match expected goals aggregated from StatsBomb event data.
    # Populated by wcp.pipelines.ingestion.statsbomb_events.ingest_match_xg().
    # Only covers matches where source = 'statsbomb'; martj42 matches have no xG.
    con.execute("""
        CREATE TABLE IF NOT EXISTS match_xg (
            match_id  VARCHAR PRIMARY KEY,
            home_xg   DOUBLE NOT NULL,
            away_xg   DOUBLE NOT NULL
        )
    """)

    # Rolling xG averages per team per date, computed from match_xg.
    # Same as-of-date semantics as feature_elo / feature_form.
    con.execute("""
        CREATE TABLE IF NOT EXISTS feature_xg (
            team_id        VARCHAR NOT NULL,
            as_of_date     DATE    NOT NULL,
            xg_scored_10   DOUBLE,
            xg_conceded_10 DOUBLE,
            PRIMARY KEY (team_id, as_of_date)
        )
    """)
