"""Bronze ingestion for martj42/international_results.

This dataset provides all international football results from 1872 to the
present as a single CSV. It covers the PRD's "Kaggle football datasets" source.
The raw CSV is downloaded and stored as-is in the bronze layer.

Ref: https://github.com/martj42/international_results
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

from wcp.pipelines.validation.bronze import is_duplicate
from wcp.pipelines.validation.reporter import log_check

log = logging.getLogger(__name__)

_SOURCE = "martj42"
_CSV_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
_EXPECTED_COLUMNS = {
    "date", "home_team", "away_team", "home_score",
    "away_score", "tournament", "city", "country", "neutral",
}
_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def _bronze_root(cfg: dict) -> Path:
    return Path(cfg["data"]["bronze_dir"]) / _SOURCE


def ingest(con) -> str | None:
    """Download results.csv and write to bronze.

    Returns the ingestion_id on success, None if skipped or failed.
    """
    source_id = "results_csv"

    if is_duplicate(con, _SOURCE, source_id):
        log.info("Skipping already-ingested %s/%s", _SOURCE, source_id)
        return None

    try:
        response = httpx.get(_CSV_URL, timeout=60, follow_redirects=True)
    except httpx.RequestError as exc:
        log.error("Network error fetching %s: %s", _CSV_URL, exc)
        _log_bronze(con, source_id, status="failed", raw_path="")
        return None

    if response.status_code != 200:
        log.error("HTTP %d fetching %s", response.status_code, _CSV_URL)
        _log_bronze(con, source_id, status="failed", raw_path="")
        return None

    text = response.text
    header = text.split("\n", 1)[0].strip()
    actual_cols = set(header.split(","))
    if not _EXPECTED_COLUMNS.issubset(actual_cols):
        msg = f"Unexpected columns: {actual_cols - _EXPECTED_COLUMNS} missing"
        log.error(msg)
        log_check(con, layer="bronze", source=_SOURCE, check_name="response_shape",
                  status="fail", details=msg)
        _log_bronze(con, source_id, status="failed", raw_path="")
        return None

    row_count = text.count("\n") - 1
    if row_count < 1000:
        msg = f"Suspiciously few rows: {row_count}"
        log.error(msg)
        log_check(con, layer="bronze", source=_SOURCE, check_name="response_shape",
                  status="fail", details=msg)
        _log_bronze(con, source_id, status="failed", raw_path="")
        return None

    ingestion_ts = datetime.now(timezone.utc)
    cfg = _cfg()
    out_dir = _bronze_root(cfg) / ingestion_ts.strftime("%Y%m%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "results.csv"
    raw_path.write_text(text, encoding="utf-8")

    ingestion_id = _log_bronze(con, source_id, status="success",
                               raw_path=str(raw_path), ingestion_ts=ingestion_ts)
    log_check(con, layer="bronze", source=_SOURCE, check_name="response_shape",
              status="pass", details=f"{row_count} rows")
    log.info("Ingested %d rows → %s", row_count, raw_path)
    return ingestion_id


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
