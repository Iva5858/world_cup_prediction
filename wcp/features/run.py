"""Feature store build entry point.

Usage:
    python -m wcp.features.run

Idempotent: safe to run multiple times; ON CONFLICT DO NOTHING prevents
duplicate rows in feature_elo and feature_form.
"""

from __future__ import annotations

import logging
import sys

from wcp import db
from wcp.features.store import build_all
from wcp.pipelines.validation.features import validate_feature_cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def main() -> None:
    log.info("Initialising schema …")
    db.init_schema()

    con = db.connect()
    try:
        log.info("Building feature timelines …")
        counts = build_all(con)
        for feature, n in counts.items():
            log.info("  %-6s  %d rows inserted", feature, n)

        log.info("Running feature cache validation …")
        validate_feature_cache(con)
        log.info("All feature validation checks passed.")
    finally:
        con.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log.error("Feature build failed: %s", exc)
        sys.exit(1)
