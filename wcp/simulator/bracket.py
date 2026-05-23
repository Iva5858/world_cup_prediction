"""Tournament bracket state machine.

Public API
----------
ensure_loaded(con)
    Idempotently loads the 2026 WC structure via loader.load() if the
    tournament_teams table is empty.

record_result(con, fixture_id, home_score, away_score, *,
              home_score_pen=None, away_score_pen=None, result_source='manual')
    Persist a match result, mark the fixture 'completed', set
    pending_resimulation, and attempt to advance the bracket.

get_group_standings(con, group_id=None) -> pd.DataFrame
    Current group table(s).  If group_id is None, returns all 12 groups.

advance_bracket(con) -> int
    Resolve any knockout fixture whose slot sources can now be determined.
    Returns the count of fixtures updated.

get_bracket_state(con) -> dict
    Full tournament state snapshot (groups, knockout fixtures, control flags).

is_pending(con) -> bool
set_pending(con, flag=True)
    Read / write the pending_resimulation flag.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

import duckdb
import pandas as pd

from wcp.simulator import loader

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def ensure_loaded(con: duckdb.DuckDBPyConnection) -> None:
    """Load the 2026 WC structure if tournament_teams is empty."""
    count = con.execute("SELECT COUNT(*) FROM tournament_teams").fetchone()[0]
    if count == 0:
        counts = loader.load(con)
        log.info("Tournament structure loaded: %s", counts)
    else:
        log.debug("Tournament already loaded (%d teams)", count)


def record_result(
    con: duckdb.DuckDBPyConnection,
    fixture_id: str,
    home_score: int,
    away_score: int,
    *,
    home_score_pen: Optional[int] = None,
    away_score_pen: Optional[int] = None,
    result_source: str = "manual",
) -> None:
    """Record a match result and update the bracket state.

    Raises ValueError if the fixture does not exist or is already completed.
    For knockout matches decided on penalties, pass the 90+ET score in
    home_score/away_score and the shootout score in home_score_pen/away_score_pen.
    """
    row = con.execute(
        "SELECT status, stage FROM tournament_fixtures WHERE fixture_id = ?",
        [fixture_id],
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown fixture: {fixture_id!r}")
    status, stage = row
    if status == "completed":
        raise ValueError(f"Fixture {fixture_id!r} is already completed.")

    # Validate: knockout matches that end level in 90 min need penalty scores.
    if stage != "group" and home_score == away_score:
        if home_score_pen is None or away_score_pen is None:
            raise ValueError(
                f"Knockout fixture {fixture_id!r} is tied at {home_score}–{away_score}; "
                "provide home_score_pen and away_score_pen."
            )
        if home_score_pen == away_score_pen:
            raise ValueError("Penalty scores must differ.")

    now = datetime.now(timezone.utc)
    con.execute(
        """INSERT INTO tournament_results
               (fixture_id, home_score, away_score,
                home_score_pen, away_score_pen, result_source, recorded_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (fixture_id) DO UPDATE
               SET home_score     = excluded.home_score,
                   away_score     = excluded.away_score,
                   home_score_pen = excluded.home_score_pen,
                   away_score_pen = excluded.away_score_pen,
                   result_source  = excluded.result_source,
                   recorded_at    = excluded.recorded_at""",
        [fixture_id, home_score, away_score,
         home_score_pen, away_score_pen, result_source, now],
    )
    con.execute(
        "UPDATE tournament_fixtures SET status = 'completed' WHERE fixture_id = ?",
        [fixture_id],
    )
    con.execute(
        """UPDATE simulation_control
           SET pending_resimulation = true, last_result_at = ?
           WHERE id = 1""",
        [now],
    )
    log.info("Result recorded: %s  %d–%d", fixture_id, home_score, away_score)
    n = advance_bracket(con)
    if n:
        log.info("Bracket advanced: %d slot(s) resolved", n)


def get_group_standings(
    con: duckdb.DuckDBPyConnection,
    group_id: Optional[str] = None,
) -> pd.DataFrame:
    """Return group standings as a DataFrame sorted by group then rank.

    Tiebreaker order: points → goal difference → goals scored → team name.
    """
    groups = (
        [group_id.upper()] if group_id
        else sorted({r[0] for r in con.execute("SELECT DISTINCT group_id FROM tournament_teams").fetchall()})
    )
    rows = []
    for gid in groups:
        for team_id, team_name in _group_members(con, gid):
            stats = _team_stats(con, team_id)
            rows.append({"group": gid, "team_id": team_id, "team_name": team_name, **stats})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["group", "points", "gd", "gf", "team_name"],
        ascending=[True, False, False, False, True],
    ).reset_index(drop=True)
    df["rank"] = df.groupby("group").cumcount() + 1
    return df[["group", "rank", "team_name", "team_id",
               "played", "won", "drawn", "lost", "gf", "ga", "gd", "points"]]


def advance_bracket(con: duckdb.DuckDBPyConnection) -> int:
    """Resolve knockout fixture slots whose sources are now determinable.

    Iterates until no more slots can be resolved (handles chains like
    R32 → R16 → QF in a single call if results allow).
    Returns total fixtures updated.
    """
    total = 0
    while True:
        n = _advance_one_pass(con)
        total += n
        if n == 0:
            break
    return total


def get_bracket_state(con: duckdb.DuckDBPyConnection) -> dict:
    """Return a full snapshot of the tournament state.

    Keys:
        groups       — per-group standings (dict of group_id → list of dicts)
        fixtures     — all fixtures with result if available
        control      — pending_resimulation, last_result_at, last_sim_at
    """
    standings = get_group_standings(con)
    groups: dict[str, list] = {}
    if not standings.empty:
        for _, row in standings.iterrows():
            groups.setdefault(row["group"], []).append(row.to_dict())

    fixtures_df = con.execute("""
        SELECT f.fixture_id, f.stage, f.round_slot,
               f.home_team_id, f.away_team_id,
               f.home_source, f.away_source,
               f.match_date, f.venue, f.status,
               r.home_score, r.away_score,
               r.home_score_pen, r.away_score_pen,
               r.result_source
        FROM tournament_fixtures f
        LEFT JOIN tournament_results r ON f.fixture_id = r.fixture_id
        ORDER BY f.stage, f.fixture_id
    """).df()

    ctrl = con.execute(
        "SELECT pending_resimulation, last_result_at, last_sim_at FROM simulation_control WHERE id = 1"
    ).fetchone()
    control = {
        "pending_resimulation": ctrl[0] if ctrl else False,
        "last_result_at":       ctrl[1] if ctrl else None,
        "last_sim_at":          ctrl[2] if ctrl else None,
    }

    return {
        "groups":   groups,
        "fixtures": fixtures_df.to_dict(orient="records"),
        "control":  control,
    }


def is_pending(con: duckdb.DuckDBPyConnection) -> bool:
    """Return True if a re-simulation is queued."""
    row = con.execute(
        "SELECT pending_resimulation FROM simulation_control WHERE id = 1"
    ).fetchone()
    return bool(row[0]) if row else False


def set_pending(con: duckdb.DuckDBPyConnection, flag: bool = True) -> None:
    """Set or clear the pending_resimulation flag."""
    col = "last_sim_at" if not flag else "last_result_at"
    con.execute(
        f"""UPDATE simulation_control
            SET pending_resimulation = ?, {col} = ?
            WHERE id = 1""",
        [flag, datetime.now(timezone.utc)],
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _group_members(
    con: duckdb.DuckDBPyConnection, group_id: str
) -> list[tuple[str, str]]:
    return con.execute(
        "SELECT team_id, team_name FROM tournament_teams WHERE group_id = ? ORDER BY team_name",
        [group_id],
    ).fetchall()


def _team_stats(con: duckdb.DuckDBPyConnection, team_id: str) -> dict:
    """Compute W/D/L/GF/GA/GD/points for a team from completed group fixtures."""
    rows = con.execute("""
        SELECT
            f.home_team_id, f.away_team_id,
            r.home_score,   r.away_score
        FROM tournament_fixtures f
        JOIN tournament_results  r ON f.fixture_id = r.fixture_id
        WHERE f.stage = 'group'
          AND (f.home_team_id = ? OR f.away_team_id = ?)
    """, [team_id, team_id]).fetchall()

    w = d = l = gf = ga = 0
    for home_id, away_id, hs, as_ in rows:
        if home_id == team_id:
            gf += hs; ga += as_
            if hs > as_: w += 1
            elif hs == as_: d += 1
            else: l += 1
        else:
            gf += as_; ga += hs
            if as_ > hs: w += 1
            elif as_ == hs: d += 1
            else: l += 1

    return {
        "played": w + d + l,
        "won": w, "drawn": d, "lost": l,
        "gf": gf, "ga": ga,
        "gd": gf - ga,
        "points": 3 * w + d,
    }


def _advance_one_pass(con: duckdb.DuckDBPyConnection) -> int:
    """Single resolution pass.  Returns fixtures updated."""
    unresolved = con.execute("""
        SELECT fixture_id, stage, home_source, away_source,
               home_team_id, away_team_id
        FROM tournament_fixtures
        WHERE status = 'scheduled'
          AND (home_team_id IS NULL OR away_team_id IS NULL)
          AND (home_source IS NOT NULL OR away_source IS NOT NULL)
    """).fetchall()

    updated = 0
    for fixture_id, stage, home_src, away_src, home_id, away_id in unresolved:
        new_home = home_id or (home_src and _resolve_source(con, home_src))
        new_away = away_id or (away_src and _resolve_source(con, away_src))

        if new_home != home_id or new_away != away_id:
            con.execute(
                """UPDATE tournament_fixtures
                   SET home_team_id = ?, away_team_id = ?
                   WHERE fixture_id = ?""",
                [new_home, new_away, fixture_id],
            )
            if new_home and new_away:
                log.debug("Resolved %s: %s vs %s", fixture_id, new_home, new_away)
            updated += 1

    return updated


def _resolve_source(con: duckdb.DuckDBPyConnection, source: str) -> Optional[str]:
    """Attempt to resolve a slot descriptor to a team_id.

    Returns None if the result(s) needed to determine the slot are not yet in.
    """
    if source.startswith("W_") or source.startswith("L_"):
        prefix, ref_id = source[:2], source[2:]
        row = con.execute(
            """SELECT r.home_score, r.away_score,
                      r.home_score_pen, r.away_score_pen,
                      f.home_team_id, f.away_team_id, f.stage
               FROM tournament_results r
               JOIN tournament_fixtures f ON f.fixture_id = r.fixture_id
               WHERE f.fixture_id = ?""",
            [ref_id],
        ).fetchone()
        if row is None:
            return None
        hs, as_, hp, ap, home_id, away_id, stage = row
        if home_id is None or away_id is None:
            return None
        winner = _match_winner(hs, as_, hp, ap)
        if prefix == "W_":
            return home_id if winner == "home" else away_id
        else:  # L_
            return away_id if winner == "home" else home_id

    if source.startswith("3best_"):
        rank = int(source.split("_")[1])
        return _best_third_place(con, rank)

    # "1{G}" or "2{G}" — group position
    if len(source) == 2 and source[0] in "12" and source[1].isalpha():
        pos = int(source[0])
        gid = source[1].upper()
        return _group_position(con, gid, pos)

    log.warning("Unknown bracket source descriptor: %r", source)
    return None


def _match_winner(
    home_score: int, away_score: int,
    home_pen: Optional[int], away_pen: Optional[int],
) -> str:
    """Return 'home' or 'away' (never 'draw' — knockout always has a winner)."""
    if home_score != away_score:
        return "home" if home_score > away_score else "away"
    # Decided by penalties
    if home_pen is not None and away_pen is not None:
        return "home" if home_pen > away_pen else "away"
    return "home"  # fallback; should not reach this in valid data


def _group_position(
    con: duckdb.DuckDBPyConnection, group_id: str, position: int
) -> Optional[str]:
    """Return team_id of the team at `position` (1=winner, 2=runner-up) in group.

    Returns None if the group stage for this group is not yet complete.
    """
    total = con.execute(
        "SELECT COUNT(*) FROM tournament_fixtures WHERE stage = 'group' AND home_team_id IN "
        "(SELECT team_id FROM tournament_teams WHERE group_id = ?)",
        [group_id],
    ).fetchone()[0]
    completed = con.execute(
        "SELECT COUNT(*) FROM tournament_fixtures f "
        "JOIN tournament_results r ON f.fixture_id = r.fixture_id "
        "WHERE f.stage = 'group' AND f.home_team_id IN "
        "(SELECT team_id FROM tournament_teams WHERE group_id = ?)",
        [group_id],
    ).fetchone()[0]
    if completed < total:
        return None

    standings = get_group_standings(con, group_id)
    if standings.empty or len(standings) < position:
        return None
    return standings.iloc[position - 1]["team_id"]


def _best_third_place(
    con: duckdb.DuckDBPyConnection, rank: int
) -> Optional[str]:
    """Return team_id of the nth-best 3rd-placed team across all groups.

    Returns None unless all 72 group-stage matches are complete.
    """
    total = con.execute(
        "SELECT COUNT(*) FROM tournament_fixtures WHERE stage = 'group'"
    ).fetchone()[0]
    completed = con.execute(
        "SELECT COUNT(*) FROM tournament_fixtures f "
        "JOIN tournament_results r ON f.fixture_id = r.fixture_id "
        "WHERE f.stage = 'group'"
    ).fetchone()[0]
    if completed < total:
        return None

    all_standings = get_group_standings(con)
    thirds = all_standings[all_standings["rank"] == 3].copy()
    thirds = thirds.sort_values(
        ["points", "gd", "gf", "team_name"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    if len(thirds) < rank:
        return None
    return thirds.iloc[rank - 1]["team_id"]
