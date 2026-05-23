"""API-Football live result ingestion bridge.

Polls the API-Football v3 endpoint for completed 2026 World Cup fixtures and
writes confirmed results to the tournament via bracket.record_result().

API key is read from the environment — never from config or source code:
    export WCP_API_FOOTBALL_KEY="your_key"

Bronze-log pattern: every raw API response is written to data/bronze/
api_football/ before any processing.  Processing failures never affect the
bronze record.

Public API
----------
ingest_latest(con) -> int
    Fetch the most recent completed fixtures and record any that are not yet
    in tournament_results.  Returns the count of newly recorded results.
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

import duckdb

from wcp.simulator import bracket

log = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"
_BRONZE_DIR = _PROJECT_ROOT / "data" / "bronze" / "api_football"

# ---------------------------------------------------------------------------
# API-Football team ID → martj42_* mapping.
#
# DEBT: _TEAM_ID_MAP is empty — no results will be ingested until it is
# populated.  Once WCP_API_FOOTBALL_KEY is available, query
# GET /teams?league={WC_LEAGUE_ID}&season=2026 to retrieve API-Football team
# IDs and map each one to the corresponding martj42_* team_id.
#
# Format: {api_football_team_id: martj42_team_id}
# ---------------------------------------------------------------------------
_TEAM_ID_MAP: dict[int, str] = {
    # DEBT: populate with real API-Football → martj42_* IDs before go-live.
    # Example (verify against live API):
    # 6:   "martj42_brazil",
    # 9:   "martj42_france",
    # 10:  "martj42_england",
    # 11:  "martj42_germany",
}

# API-Football league ID for FIFA World Cup 2026.
# DEBT: confirm the correct league ID once the 2026 season is published.
_WC_LEAGUE_ID = 1  # placeholder — update before go-live


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def ingest_latest(con: duckdb.DuckDBPyConnection) -> int:
    """Poll API-Football for completed WC 2026 results and record new ones.

    Returns the count of newly recorded results (0 if nothing new or no key).
    """
    api_key = os.environ.get("WCP_API_FOOTBALL_KEY")
    if not api_key:
        log.warning("WCP_API_FOOTBALL_KEY not set — skipping API-Football ingestion")
        return 0

    cfg = _cfg()
    try:
        raw = _fetch_fixtures(api_key, cfg)
    except Exception:
        log.exception("API-Football fetch failed")
        return 0

    ingestion_id = _write_bronze(raw)

    n_recorded = 0
    for match in raw.get("response", []):
        fixture_status = match.get("fixture", {}).get("status", {}).get("short", "")
        if fixture_status not in {"FT", "AET", "PEN"}:
            continue  # not completed

        fixture_id = _map_to_tournament_fixture(con, match)
        if fixture_id is None:
            continue

        home_score = match.get("goals", {}).get("home")
        away_score = match.get("goals", {}).get("away")
        if home_score is None or away_score is None:
            log.warning("Missing score for API fixture %s — skipping",
                        match.get("fixture", {}).get("id"))
            continue

        home_pen = away_pen = None
        if fixture_status == "PEN":
            pen = match.get("score", {}).get("penalty", {})
            home_pen = pen.get("home")
            away_pen = pen.get("away")

        try:
            bracket.record_result(
                con,
                fixture_id,
                int(home_score),
                int(away_score),
                home_score_pen=int(home_pen) if home_pen is not None else None,
                away_score_pen=int(away_pen) if away_pen is not None else None,
                result_source="api_football",
            )
            log.info(
                "Recorded %s: %d–%d (api_football, ingestion_id=%s)",
                fixture_id, home_score, away_score, ingestion_id,
            )
            n_recorded += 1
        except ValueError as exc:
            # Already recorded or unknown fixture — not an error.
            log.debug("Skipped %s: %s", fixture_id, exc)

    return n_recorded


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_fixtures(api_key: str, cfg: dict) -> dict:
    """Call the API-Football /fixtures endpoint for WC 2026 fixtures."""
    base_url = cfg.get("ingestion", {}).get("api_football", {}).get(
        "base_url", "https://v3.football.api-sports.io"
    )
    url = f"{base_url}/fixtures"
    params = {
        "league": _WC_LEAGUE_ID,
        "season": 2026,
    }
    headers = {
        "x-rapidapi-key": api_key,
        "x-rapidapi-host": "v3.football.api-sports.io",
    }
    resp = httpx.get(url, params=params, headers=headers, timeout=30.0)
    resp.raise_for_status()
    return resp.json()


def _write_bronze(raw: dict) -> str:
    """Write the raw API response to the bronze layer. Returns a unique ingestion_id."""
    _BRONZE_DIR.mkdir(parents=True, exist_ok=True)
    ingestion_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = _BRONZE_DIR / f"{ts}_{ingestion_id}.json"
    path.write_text(json.dumps(raw, ensure_ascii=False, indent=2))
    log.debug("Bronze written: %s", path)
    return ingestion_id


def _map_to_tournament_fixture(
    con: duckdb.DuckDBPyConnection,
    api_match: dict,
) -> str | None:
    """Resolve an API-Football match record to a tournament fixture_id.

    Strategy:
    1. Map home/away API-Football team IDs via _TEAM_ID_MAP.
    2. Look up the matching group-stage or knockout fixture in tournament_fixtures
       by comparing home_team_id and away_team_id.

    Returns None if the match cannot be mapped.
    """
    teams = api_match.get("teams", {})
    api_home_id = teams.get("home", {}).get("id")
    api_away_id = teams.get("away", {}).get("id")

    home_wcp_id = _TEAM_ID_MAP.get(api_home_id)
    away_wcp_id = _TEAM_ID_MAP.get(api_away_id)

    if not home_wcp_id or not away_wcp_id:
        log.debug(
            "No mapping for API team IDs (%s, %s) — skipping", api_home_id, api_away_id
        )
        return None

    row = con.execute(
        """SELECT fixture_id FROM tournament_fixtures
           WHERE home_team_id = ? AND away_team_id = ?
             AND status != 'completed'
           LIMIT 1""",
        [home_wcp_id, away_wcp_id],
    ).fetchone()

    if row is None:
        log.debug(
            "No matching tournament fixture for %s vs %s", home_wcp_id, away_wcp_id
        )
        return None

    return row[0]
