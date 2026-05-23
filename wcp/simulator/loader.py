"""2026 FIFA World Cup structure — hard-coded from the December 2025 draw.

Provides:
    load(con)  — idempotent; inserts teams, group-stage fixtures, and the
                 knockout bracket template into the tournament_* tables.

Sources: FIFA draw results (December 5, 2025, Kennedy Center, Washington D.C.)
VERIFY: cross-check group assignments and bracket seeding against
        https://www.fifa.com/en/tournaments/mens/worldcup/canadamexicousa2026
"""

from __future__ import annotations

from datetime import datetime, timezone

import duckdb

# ---------------------------------------------------------------------------
# 2026 World Cup groups (A–L, 4 teams each = 48 teams total)
# Format: group_id → [(team_id, team_name, confederation, is_host), ...]
# ---------------------------------------------------------------------------
# VERIFY: confirm against official FIFA draw results.
_GROUPS: dict[str, list[tuple[str, str, str, bool]]] = {
    "A": [
        ("martj42_mexico",       "Mexico",       "CONCACAF", True),
        ("martj42_south_africa", "South Africa", "CAF",      False),
        ("martj42_south_korea",  "South Korea",  "AFC",      False),
        ("martj42_czech_republic","Czech Republic","UEFA",   False),
    ],
    "B": [
        ("martj42_canada",                  "Canada",               "CONCACAF", True),
        ("martj42_switzerland",             "Switzerland",           "UEFA",     False),
        ("martj42_qatar",                   "Qatar",                 "AFC",      False),
        ("martj42_bosnia_and_herzegovina",  "Bosnia and Herzegovina","UEFA",     False),
    ],
    "C": [
        ("martj42_brazil",   "Brazil",   "CONMEBOL", False),
        ("martj42_morocco",  "Morocco",  "CAF",      False),
        ("martj42_scotland", "Scotland", "UEFA",     False),
        ("martj42_haiti",    "Haiti",    "CONCACAF", False),
    ],
    "D": [
        ("martj42_united_states", "United States", "CONCACAF", True),
        ("martj42_paraguay",      "Paraguay",      "CONMEBOL", False),
        ("martj42_australia",     "Australia",     "AFC",      False),
        ("martj42_turkey",        "Turkey",        "UEFA",     False),
    ],
    "E": [
        ("martj42_germany",     "Germany",    "UEFA",     False),
        ("martj42_curacao",     "Curaçao",    "CONCACAF", False),
        ("martj42_costa_rica",  "Costa Rica", "CONCACAF", False),
        ("martj42_ecuador",     "Ecuador",    "CONMEBOL", False),
    ],
    "F": [
        ("martj42_netherlands", "Netherlands", "UEFA", False),
        ("martj42_japan",       "Japan",       "AFC",  False),
        ("martj42_tunisia",     "Tunisia",     "CAF",  False),
        ("martj42_sweden",      "Sweden",      "UEFA", False),
    ],
    "G": [
        ("martj42_belgium",     "Belgium",      "UEFA", False),
        ("martj42_egypt",       "Egypt",        "CAF",  False),
        ("martj42_iran",        "Iran",         "AFC",  False),
        ("martj42_new_zealand", "New Zealand",  "OFC",  False),
    ],
    "H": [
        ("martj42_spain",        "Spain",        "UEFA",     False),
        ("martj42_cape_verde",   "Cape Verde",   "CAF",      False),
        ("martj42_saudi_arabia", "Saudi Arabia", "AFC",      False),
        ("martj42_uruguay",      "Uruguay",      "CONMEBOL", False),
    ],
    "I": [
        ("martj42_france",   "France",       "UEFA", False),
        ("martj42_senegal",  "Senegal",      "CAF",  False),
        ("martj42_norway",   "Norway",       "UEFA", False),
        ("martj42_iraq",     "Iraq",         "AFC",  False),
    ],
    "J": [
        ("martj42_argentina", "Argentina", "CONMEBOL", False),
        ("martj42_algeria",   "Algeria",   "CAF",      False),
        ("martj42_austria",   "Austria",   "UEFA",     False),
        ("martj42_jordan",    "Jordan",    "AFC",      False),
    ],
    "K": [
        ("martj42_portugal",   "Portugal",   "UEFA",     False),
        ("martj42_colombia",   "Colombia",   "CONMEBOL", False),
        ("martj42_uzbekistan", "Uzbekistan", "AFC",      False),
        ("martj42_dr_congo",   "DR Congo",   "CAF",      False),
    ],
    "L": [
        ("martj42_england", "England", "UEFA",     False),
        ("martj42_croatia", "Croatia", "UEFA",     False),
        ("martj42_ghana",   "Ghana",   "CAF",      False),
        ("martj42_panama",  "Panama",  "CONCACAF", False),
    ],
}

# Standard round-robin pairings for a 4-team group (by index 0–3):
# MD1: (0v1), (2v3)  MD2: (0v2), (1v3)  MD3: (0v3), (1v2)
_GS_PAIRINGS = [
    (0, 1, 1), (2, 3, 1),
    (0, 2, 2), (1, 3, 2),
    (0, 3, 3), (1, 2, 3),
]

# ---------------------------------------------------------------------------
# Knockout bracket — 32 matches total.
# home_source / away_source are slot descriptor strings resolved by
# bracket.advance_bracket() once the relevant group/match results are in.
#
# Slot descriptor grammar:
#   "1{G}"      → winner (1st place) of group G
#   "2{G}"      → runner-up (2nd place) of group G
#   "3best_{n}" → nth-best 3rd-placed team (n = 1…8, ranked across all 12 groups)
#   "W_{id}"    → winner of fixture fixture_id
#   "L_{id}"    → loser  of fixture fixture_id  (3rd-place match only)
#
# VERIFY: the official R32 bracket seeding (which group positions map to which
# R32 slots) should be confirmed against the official FIFA bracket once published.
# The structure below uses a balanced cross-group pairing approximation.
# ---------------------------------------------------------------------------
_KNOCKOUT_BRACKET: list[tuple[str, str, str, str]] = [
    # (fixture_id, stage, home_source, away_source)
    # --- Round of 32 ---
    ("R32_01", "r32", "1A", "2B"),
    ("R32_02", "r32", "1B", "2A"),
    ("R32_03", "r32", "1C", "2D"),
    ("R32_04", "r32", "1D", "2C"),
    ("R32_05", "r32", "1E", "2F"),
    ("R32_06", "r32", "1F", "2E"),
    ("R32_07", "r32", "1G", "2H"),
    ("R32_08", "r32", "1H", "2G"),
    ("R32_09", "r32", "1I", "2J"),
    ("R32_10", "r32", "1J", "2I"),
    ("R32_11", "r32", "1K", "2L"),
    ("R32_12", "r32", "1L", "2K"),
    ("R32_13", "r32", "3best_1", "3best_2"),
    ("R32_14", "r32", "3best_3", "3best_4"),
    ("R32_15", "r32", "3best_5", "3best_6"),
    ("R32_16", "r32", "3best_7", "3best_8"),
    # --- Round of 16 ---
    ("R16_01", "r16", "W_R32_01", "W_R32_02"),
    ("R16_02", "r16", "W_R32_03", "W_R32_04"),
    ("R16_03", "r16", "W_R32_05", "W_R32_06"),
    ("R16_04", "r16", "W_R32_07", "W_R32_08"),
    ("R16_05", "r16", "W_R32_09", "W_R32_10"),
    ("R16_06", "r16", "W_R32_11", "W_R32_12"),
    ("R16_07", "r16", "W_R32_13", "W_R32_14"),
    ("R16_08", "r16", "W_R32_15", "W_R32_16"),
    # --- Quarterfinals ---
    ("QF_01", "qf", "W_R16_01", "W_R16_02"),
    ("QF_02", "qf", "W_R16_03", "W_R16_04"),
    ("QF_03", "qf", "W_R16_05", "W_R16_06"),
    ("QF_04", "qf", "W_R16_07", "W_R16_08"),
    # --- Semifinals ---
    ("SF_01", "sf", "W_QF_01", "W_QF_02"),
    ("SF_02", "sf", "W_QF_03", "W_QF_04"),
    # --- 3rd-place match ---
    ("3PO_01", "3po", "L_SF_01", "L_SF_02"),
    # --- Final ---
    ("F_01", "final", "W_SF_01", "W_SF_02"),
]


def load(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Insert 2026 WC structure into tournament_* tables (idempotent).

    Returns a dict with counts of rows inserted per table.
    """
    teams_inserted    = _load_teams(con)
    fixtures_inserted = _load_fixtures(con)
    return {"teams": teams_inserted, "fixtures": fixtures_inserted}


def _load_teams(con: duckdb.DuckDBPyConnection) -> int:
    before = con.execute("SELECT COUNT(*) FROM tournament_teams").fetchone()[0]
    for group_id, members in _GROUPS.items():
        for team_id, team_name, confederation, is_host in members:
            con.execute(
                """INSERT INTO tournament_teams
                       (team_id, team_name, group_id, confederation, is_host)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (team_id) DO NOTHING""",
                [team_id, team_name, group_id, confederation, is_host],
            )
    after = con.execute("SELECT COUNT(*) FROM tournament_teams").fetchone()[0]
    return after - before


def _load_fixtures(con: duckdb.DuckDBPyConnection) -> int:
    before = con.execute("SELECT COUNT(*) FROM tournament_fixtures").fetchone()[0]

    # Group-stage fixtures
    for group_id, members in _GROUPS.items():
        team_ids = [m[0] for m in members]
        for match_num, (i, j, matchday) in enumerate(_GS_PAIRINGS, start=1):
            fixture_id = f"GS_{group_id}_{match_num:02d}"
            con.execute(
                """INSERT INTO tournament_fixtures
                       (fixture_id, stage, round_slot,
                        home_team_id, away_team_id,
                        home_source, away_source,
                        match_date, venue, status)
                   VALUES (?, 'group', ?,
                           ?, ?,
                           NULL, NULL,
                           NULL, NULL, 'scheduled')
                   ON CONFLICT (fixture_id) DO NOTHING""",
                [fixture_id, fixture_id, team_ids[i], team_ids[j]],
            )

    # Knockout fixtures (team IDs unknown until group stage resolves)
    for fixture_id, stage, home_source, away_source in _KNOCKOUT_BRACKET:
        con.execute(
            """INSERT INTO tournament_fixtures
                   (fixture_id, stage, round_slot,
                    home_team_id, away_team_id,
                    home_source, away_source,
                    match_date, venue, status)
               VALUES (?, ?, ?,
                       NULL, NULL,
                       ?, ?,
                       NULL, NULL, 'scheduled')
               ON CONFLICT (fixture_id) DO NOTHING""",
            [fixture_id, stage, fixture_id, home_source, away_source],
        )

    after = con.execute("SELECT COUNT(*) FROM tournament_fixtures").fetchone()[0]
    return after - before
