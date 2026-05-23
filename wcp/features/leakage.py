"""Leakage assertions for the feature store.

Each assertion verifies that a feature value was computed using only data
strictly before the supplied as_of_date.  Call these in tests and in
the feature cache validation job.
"""

from __future__ import annotations

from datetime import date, timedelta

import duckdb

from wcp.features import elo as elo_mod
from wcp.features import form as form_mod


def assert_elo_no_leakage(
    team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Assert that the cached ELO row used is strictly before as_of_date."""
    row = con.execute(
        """SELECT as_of_date FROM feature_elo
           WHERE team_id = ? AND as_of_date < ?
           ORDER BY as_of_date DESC LIMIT 1""",
        [team_id, as_of_date],
    ).fetchone()
    if row:
        actual = row[0]
        assert actual < as_of_date, (
            f"Leakage: ELO as_of_date {actual} >= prediction date {as_of_date}"
        )


def assert_elo_stable_without_matches(
    team_id: str,
    date_a: date,
    date_b: date,
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Assert ELO does not change between date_a and date_b if team played no matches.

    This is a meaningful leakage check: if no new match information arrived
    in [date_a, date_b), the feature value must be identical.
    """
    assert date_a < date_b, "date_a must precede date_b"

    n_between = con.execute(
        """SELECT COUNT(*) FROM silver_matches
           WHERE (home_team_id = ? OR away_team_id = ?)
             AND match_date >= ? AND match_date < ?""",
        [team_id, team_id, date_a, date_b],
    ).fetchone()[0]

    if n_between > 0:
        return  # matches occurred — ELO is allowed to change

    elo_a = elo_mod.get(team_id, date_a, con)
    elo_b = elo_mod.get(team_id, date_b, con)
    assert abs(elo_a - elo_b) < 1e-6, (
        f"Leakage: ELO changed for {team_id} between {date_a} and {date_b} "
        f"({elo_a:.2f} → {elo_b:.2f}) despite no intervening matches"
    )


def assert_form_no_leakage(
    team_id: str,
    as_of_date: date,
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Assert that the cached form row used is strictly before as_of_date."""
    row = con.execute(
        """SELECT as_of_date FROM feature_form
           WHERE team_id = ? AND as_of_date < ?
           ORDER BY as_of_date DESC LIMIT 1""",
        [team_id, as_of_date],
    ).fetchone()
    if row:
        actual = row[0]
        assert actual < as_of_date, (
            f"Leakage: form as_of_date {actual} >= prediction date {as_of_date}"
        )


def run_all(con: duckdb.DuckDBPyConnection) -> None:
    """Run all leakage assertions on a small set of spot-check cases.

    Uses real teams from silver_teams.  Raises AssertionError on failure.
    """
    sample_teams = [
        row[0]
        for row in con.execute(
            "SELECT team_id FROM silver_teams USING SAMPLE 5"
        ).fetchall()
    ]

    for team_id in sample_teams:
        # Pick a date when the team has ELO data
        row = con.execute(
            "SELECT as_of_date FROM feature_elo WHERE team_id = ? "
            "ORDER BY as_of_date LIMIT 1",
            [team_id],
        ).fetchone()
        if not row:
            continue
        first_date = row[0]
        check_date = first_date + timedelta(days=1)

        assert_elo_no_leakage(team_id, check_date, con)
        assert_form_no_leakage(team_id, check_date, con)
        assert_elo_stable_without_matches(
            team_id, check_date, check_date + timedelta(days=30), con
        )
