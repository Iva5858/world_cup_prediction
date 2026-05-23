"""Tournament bracket CLI.

Usage
-----
# Load the 2026 WC structure into the DB (idempotent):
    python -m wcp.simulator.run --load

# Show current bracket status:
    python -m wcp.simulator.run --status

# Show group standings:
    python -m wcp.simulator.run --standings [GROUP]

# List all fixtures for a stage (group, r32, r16, qf, sf, 3po, final):
    python -m wcp.simulator.run --fixtures [STAGE]

# Record a result manually:
    python -m wcp.simulator.run --record FIXTURE_ID HOME_SCORE AWAY_SCORE
    python -m wcp.simulator.run --record FIXTURE_ID HOME_SCORE AWAY_SCORE HOME_PEN AWAY_PEN

# Advance bracket slots (normally called automatically by --record):
    python -m wcp.simulator.run --advance
"""

from __future__ import annotations

import argparse
import logging
import sys

from wcp import db
from wcp.simulator import bracket

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_STAGE_ORDER = ["group", "r32", "r16", "qf", "sf", "3po", "final"]


def _cmd_load(con) -> None:
    bracket.ensure_loaded(con)
    teams = con.execute("SELECT COUNT(*) FROM tournament_teams").fetchone()[0]
    fixtures = con.execute("SELECT COUNT(*) FROM tournament_fixtures").fetchone()[0]
    print(f"Tournament loaded: {teams} teams, {fixtures} fixtures.")


def _cmd_status(con) -> None:
    state = bracket.get_bracket_state(con)
    ctrl = state["control"]
    print(f"Pending re-simulation : {ctrl['pending_resimulation']}")
    print(f"Last result recorded  : {ctrl['last_result_at'] or '—'}")
    print(f"Last simulation run   : {ctrl['last_sim_at'] or '—'}")
    print()

    fixtures = state["fixtures"]
    total = len(fixtures)
    completed = sum(1 for f in fixtures if f["status"] == "completed")
    print(f"Fixtures: {completed}/{total} completed")
    print()

    # Compact breakdown by stage
    for stage in _STAGE_ORDER:
        stage_fs = [f for f in fixtures if f["stage"] == stage]
        if not stage_fs:
            continue
        done = sum(1 for f in stage_fs if f["status"] == "completed")
        label = stage.upper().replace("3PO", "3rd-Place")
        print(f"  {label:<12} {done}/{len(stage_fs)}")


def _cmd_standings(con, group_id: str | None) -> None:
    df = bracket.get_group_standings(con, group_id)
    if df.empty:
        print("No group results recorded yet.")
        return
    # Print each group as a mini-table
    for gid in sorted(df["group"].unique()):
        sub = df[df["group"] == gid]
        print(f"\nGroup {gid}")
        print(f"  {'Team':<25} {'P':>2} {'W':>2} {'D':>2} {'L':>2} {'GF':>3} {'GA':>3} {'GD':>4} {'Pts':>4}")
        print("  " + "-" * 55)
        for _, row in sub.iterrows():
            print(
                f"  {row['team_name']:<25} {row['played']:>2} {row['won']:>2} "
                f"{row['drawn']:>2} {row['lost']:>2} {row['gf']:>3} {row['ga']:>3} "
                f"{row['gd']:>4} {row['points']:>4}"
            )


def _cmd_fixtures(con, stage: str | None) -> None:
    where = f"AND f.stage = '{stage.lower()}'" if stage else ""
    rows = con.execute(f"""
        SELECT f.fixture_id, f.stage, f.match_date,
               COALESCE(ht.team_name, f.home_source, '?') AS home,
               COALESCE(awt.team_name, f.away_source, '?') AS away,
               f.status,
               r.home_score, r.away_score,
               r.home_score_pen, r.away_score_pen
        FROM tournament_fixtures f
        LEFT JOIN tournament_teams ht  ON f.home_team_id = ht.team_id
        LEFT JOIN tournament_teams awt ON f.away_team_id = awt.team_id
        LEFT JOIN tournament_results r ON f.fixture_id = r.fixture_id
        WHERE 1=1 {where}
        ORDER BY f.stage, f.fixture_id
    """).fetchall()

    if not rows:
        print("No fixtures found.")
        return

    current_stage = None
    for fid, stg, dt, home, away, status, hs, as_, hp, ap in rows:
        if stg != current_stage:
            current_stage = stg
            print(f"\n--- {stg.upper()} ---")
        date_str = str(dt) if dt else "TBD"
        if status == "completed":
            score = f"{hs}–{as_}"
            if hp is not None:
                score += f"  (pen {hp}–{ap})"
        else:
            score = "vs"
        print(f"  [{fid}]  {date_str}  {home} {score} {away}  [{status}]")


def _cmd_record(con, args) -> None:
    if len(args) not in (3, 5):
        print(
            "Usage: --record FIXTURE_ID HOME_SCORE AWAY_SCORE [HOME_PEN AWAY_PEN]",
            file=sys.stderr,
        )
        sys.exit(1)
    fixture_id = args[0]
    home_score = int(args[1])
    away_score = int(args[2])
    home_pen = int(args[3]) if len(args) == 5 else None
    away_pen = int(args[4]) if len(args) == 5 else None
    try:
        bracket.record_result(
            con, fixture_id, home_score, away_score,
            home_score_pen=home_pen, away_score_pen=away_pen,
        )
        print(f"Recorded: {fixture_id}  {home_score}–{away_score}")
        if home_pen is not None:
            print(f"  (penalty: {home_pen}–{away_pen})")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _cmd_advance(con) -> None:
    n = bracket.advance_bracket(con)
    print(f"Bracket advanced: {n} slot(s) resolved.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2026 FIFA World Cup bracket manager",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--load",      action="store_true", help="Load tournament structure")
    parser.add_argument("--status",    action="store_true", help="Show bracket status")
    parser.add_argument("--standings", nargs="?", const="", metavar="GROUP",
                        help="Show group standings (all groups if GROUP omitted)")
    parser.add_argument("--fixtures",  nargs="?", const="", metavar="STAGE",
                        help="List fixtures (all stages if STAGE omitted)")
    parser.add_argument("--record",    nargs="+", metavar="ARG",
                        help="Record a result: FIXTURE_ID HOME AWAY [HOME_PEN AWAY_PEN]")
    parser.add_argument("--advance",   action="store_true", help="Advance bracket slots")

    args = parser.parse_args()

    if not any([args.load, args.status, args.standings is not None,
                args.fixtures is not None, args.record, args.advance]):
        parser.print_help()
        sys.exit(0)

    db.init_schema()
    con = db.connect()
    try:
        if args.load:
            _cmd_load(con)
        if args.status:
            _cmd_status(con)
        if args.standings is not None:
            _cmd_standings(con, args.standings or None)
        if args.fixtures is not None:
            _cmd_fixtures(con, args.fixtures or None)
        if args.record:
            _cmd_record(con, args.record)
        if args.advance:
            _cmd_advance(con)
    finally:
        con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Simulator error: %s", exc)
        sys.exit(1)
