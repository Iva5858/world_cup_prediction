"""Pandera schemas for silver layer tables, version 1.

Schema changes must produce silver_v2.py — never overwrite this file.
Old experiment results must remain reproducible.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series


class SilverMatchSchemaV1(pa.DataFrameModel):
    match_id: Series[str]
    match_date: Series[pa.DateTime]
    home_team_id: Series[str]
    away_team_id: Series[str]
    home_score: Series[pd.Int64Dtype()] = pa.Field(nullable=True)
    away_score: Series[pd.Int64Dtype()] = pa.Field(nullable=True)
    competition: Series[str]
    season: Series[str]
    stage: Series[str] = pa.Field(nullable=True)
    neutral_venue: Series[bool]
    source: Series[str]
    source_match_id: Series[str]
    bronze_ingestion_id: Series[str]

    class Config:
        name = "SilverMatchSchemaV1"
        coerce = True

    # Score range (0–20) is checked as a warning in silver.py, not here.
    # Extreme-but-legitimate results exist (e.g. Australia 31–0 American Samoa)
    # and must pass to silver while being flagged for manual review.


class SilverTeamSchemaV1(pa.DataFrameModel):
    team_id: Series[str]
    team_name: Series[str]
    country_code: Series[str] = pa.Field(nullable=True)
    source: Series[str]
    source_team_id: Series[str]

    class Config:
        name = "SilverTeamSchemaV1"
        coerce = True
