"""Write validation check results to the validation_log table."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Literal

import duckdb

Status = Literal["pass", "fail", "warn"]


def log_check(
    con: duckdb.DuckDBPyConnection,
    *,
    layer: str,
    source: str,
    check_name: str,
    status: Status,
    details: str = "",
) -> None:
    con.execute(
        """INSERT INTO validation_log
           (log_id, layer, source, check_name, status, details, ts)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [str(uuid.uuid4()), layer, source, check_name, status, details,
         datetime.now(timezone.utc)],
    )
