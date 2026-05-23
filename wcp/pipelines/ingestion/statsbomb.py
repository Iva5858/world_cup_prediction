"""Bronze ingestion for StatsBomb Open Data.

Downloads competition and match metadata from statsbombpy and writes raw JSON
envelopes to the bronze layer. Event-level data (for xG features) is a
separate ingestion job not included in Milestone 1.

Ref: https://github.com/statsbomb/open-data
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

from wcp.pipelines.validation.bronze import is_duplicate
from wcp.pipelines.validation.reporter import log_check

log = logging.getLogger(__name__)

_SOURCE = "statsbomb"
_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def _bronze_root(cfg: dict) -> Path:
    return Path(cfg["data"]["bronze_dir"]) / _SOURCE


def ingest_all_matches(con) -> list[str]:
    """Ingest match-level records for all available StatsBomb open competitions.

    Returns list of ingestion_ids for successfully written records.
    """
    try:
        from statsbombpy import sb
    except ImportError:
        raise RuntimeError(
            "statsbombpy not installed. Run: pip install statsbombpy"
        )

    cfg = _cfg()
    bronze_root = _bronze_root(cfg)
    competitions = sb.competitions()
    ingestion_ids: list[str] = []

    for _, row in competitions.iterrows():
        competition_id = int(row["competition_id"])
        season_id = int(row["season_id"])
        source_id = f"matches__{competition_id}__{season_id}"

        if is_duplicate(con, _SOURCE, source_id):
            log.debug("Skipping already-ingested %s", source_id)
            continue

        try:
            matches_df = sb.matches(competition_id=competition_id, season_id=season_id)
        except Exception as exc:
            log.warning("Failed to fetch matches comp=%s season=%s: %s",
                        competition_id, season_id, exc)
            _log_bronze(con, source_id, status="failed", raw_path="")
            continue

        if matches_df is None or matches_df.empty:
            log.warning("Empty response comp=%s season=%s", competition_id, season_id)
            log_check(con, layer="bronze", source=_SOURCE, check_name="response_shape",
                      status="fail", details=f"{source_id}: empty")
            _log_bronze(con, source_id, status="failed", raw_path="")
            continue

        ingestion_ts = datetime.now(timezone.utc)
        out_dir = bronze_root / ingestion_ts.strftime("%Y%m%d")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{source_id}.json"

        envelope = {
            "source": _SOURCE,
            "source_id": source_id,
            "competition_id": competition_id,
            "season_id": season_id,
            "ingestion_ts": ingestion_ts.isoformat(),
            "records": matches_df.to_dict(orient="records"),
        }
        out_path.write_text(json.dumps(envelope, default=str), encoding="utf-8")

        ingestion_id = _log_bronze(con, source_id, status="success",
                                   raw_path=str(out_path), ingestion_ts=ingestion_ts)
        ingestion_ids.append(ingestion_id)
        log.info("Ingested %d matches comp=%s season=%s → %s",
                 len(matches_df), competition_id, season_id, out_path.name)

    return ingestion_ids


def _log_bronze(
    con,
    source_id: str,
    status: str,
    raw_path: str,
    ingestion_ts: datetime | None = None,
) -> str:
    ingestion_id = str(uuid.uuid4())
    ts = ingestion_ts or datetime.now(timezone.utc)
    con.execute(
        """INSERT INTO bronze_ingestion_log
           (ingestion_id, source, source_id, ingestion_ts, raw_path, status)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [ingestion_id, _SOURCE, source_id, ts, raw_path, status],
    )
    return ingestion_id
