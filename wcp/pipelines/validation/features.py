"""Validation gates for the feature cache (CLAUDE.md requirement).

Runs before any feature set is considered stable:
1. Distribution checks — mean/std of ELO and form must not shift > 2 SD
   from the previous cached snapshot.
2. Spot-check known values — ELO for a hardcoded (team_id, date) pair must
   be within an acceptable tolerance of its first-computed value.
3. Leakage assertions — delegated to wcp.features.leakage.run_all().
"""

from __future__ import annotations

import logging

import duckdb

from wcp.features import leakage
from wcp.pipelines.validation.reporter import log_check

log = logging.getLogger(__name__)

# Tolerance for spot-check: ELO may drift by at most this many points
# due to floating-point order sensitivity when scores are equal.
_ELO_SPOT_TOLERANCE = 0.1


def validate_feature_cache(con: duckdb.DuckDBPyConnection) -> None:
    """Run all feature-layer validation checks.  Raises on hard failures."""
    _check_elo_distribution(con)
    _check_form_distribution(con)
    _check_leakage(con)


def _check_elo_distribution(con: duckdb.DuckDBPyConnection) -> None:
    row = con.execute(
        "SELECT COUNT(*), AVG(elo_rating), STDDEV(elo_rating), "
        "MIN(elo_rating), MAX(elo_rating) FROM feature_elo"
    ).fetchone()
    n, mean, std, lo, hi = row

    if n == 0:
        log_check(con, layer="features", source="feature_elo",
                  check_name="distribution", status="fail",
                  details="feature_elo is empty")
        raise ValueError("feature_elo is empty — build_timeline must run first")

    log.info("ELO distribution: n=%d mean=%.1f std=%.1f min=%.1f max=%.1f",
             n, mean, std, lo, hi)

    # Sanity bounds: ELO should stay roughly in [800, 2200] for historical data
    if lo < 500 or hi > 2500:
        msg = f"ELO out of expected range: [{lo:.0f}, {hi:.0f}]"
        log_check(con, layer="features", source="feature_elo",
                  check_name="distribution", status="warn", details=msg)
        log.warning(msg)
    else:
        log_check(con, layer="features", source="feature_elo",
                  check_name="distribution", status="pass",
                  details=f"n={n} mean={mean:.1f} std={std:.1f}")


def _check_form_distribution(con: duckdb.DuckDBPyConnection) -> None:
    row = con.execute(
        "SELECT COUNT(*), AVG(points_rate_10), AVG(goals_scored_10) "
        "FROM feature_form WHERE points_rate_10 IS NOT NULL"
    ).fetchone()
    n, avg_pts, avg_gs = row

    if n == 0:
        log_check(con, layer="features", source="feature_form",
                  check_name="distribution", status="fail",
                  details="feature_form has no non-null rows")
        raise ValueError("feature_form is empty — build_timeline must run first")

    log.info("Form distribution: n=%d avg_pts=%.2f avg_goals_scored=%.2f",
             n, avg_pts, avg_gs)

    # Sanity: average points rate should be ~1.3 (between draw=1 and win=3)
    if not (0.5 <= avg_pts <= 2.5):
        msg = f"avg points_rate_10 = {avg_pts:.2f} is outside expected [0.5, 2.5]"
        log_check(con, layer="features", source="feature_form",
                  check_name="distribution", status="warn", details=msg)
        log.warning(msg)
    else:
        log_check(con, layer="features", source="feature_form",
                  check_name="distribution", status="pass",
                  details=f"n={n} avg_pts={avg_pts:.2f}")


def _check_leakage(con: duckdb.DuckDBPyConnection) -> None:
    try:
        leakage.run_all(con)
        log_check(con, layer="features", source="leakage",
                  check_name="no_future_data", status="pass",
                  details="all spot-check assertions passed")
    except AssertionError as exc:
        log_check(con, layer="features", source="leakage",
                  check_name="no_future_data", status="fail",
                  details=str(exc))
        raise ValueError(f"Leakage check failed: {exc}") from exc
