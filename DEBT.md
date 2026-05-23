# DEBT.md

Technical debt is logged here. Every entry must also have a `# DEBT:` inline marker at the relevant source location.

| Date | File | Description |
|------|------|-------------|
| 2026-05-23 | [wcp/pipelines/transformation/statsbomb.py](wcp/pipelines/transformation/statsbomb.py) | StatsBomb transform re-reads and re-processes all bronze files on every run; a promotion log would skip already-processed files. |
| 2026-05-23 | [wcp/pipelines/ingestion/](wcp/pipelines/ingestion/) | openfootball worldcup data (1930–2022 in sportdb .txt format) not ingested. martj42 covers the same results; openfootball would add fixture data (kickoff times, venues) not in martj42. |
| 2026-05-23 | [wcp/models/run.py](wcp/models/run.py) | ~~Trained model objects are not persisted after `wcp.models.run`.~~ **Resolved in M6** — models are now pickled to `data/models/{name}.pkl`; `registry.get_tournament_model()` loads from disk. |
| 2026-05-23 | [wcp/models/ordered_logistic.py](wcp/models/ordered_logistic.py) | ~~statsmodels `HessianInversionWarning` fires on ~15% of retrain windows when features are collinear (elo_diff is a linear combination of home_elo + away_elo).~~ **Resolved in M8** — `elo_diff` dropped from `OrderedLogisticModel.required_features`. Tree models (XGBoost, LightGBM) retain `elo_diff` as it aids their non-linear feature splits. |
| 2026-05-23 | [wcp/features/store.py](wcp/features/store.py) | No home/neutral venue indicator in the feature set. Poisson model shows +3.3% home-win over-prediction and −1.5% draw under-prediction vs actual base rates. Add `neutral_venue` boolean feature before Milestone 8. |
| 2026-05-23 | [wcp/models/run.py](wcp/models/run.py) | **Resolved M6** — model objects are now pickled to `data/models/{name}.pkl` after training; `registry.get_tournament_model()` loads from disk. |
| 2026-05-23 | [wcp/pipelines/ingestion/api_football.py](wcp/pipelines/ingestion/api_football.py) | `_TEAM_ID_MAP` is empty — no live results will be ingested until it is populated with real API-Football team ID → `martj42_*` mappings. Query `GET /teams?league={WC_LEAGUE_ID}&season=2026` once `WCP_API_FOOTBALL_KEY` is available. Also confirm `_WC_LEAGUE_ID` for the 2026 WC season. |
