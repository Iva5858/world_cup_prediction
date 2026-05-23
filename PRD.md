# Football Match Prediction & Tournament Simulator — PRD

## Overview

A modular, scalable Python platform for predicting football match outcomes and simulating full tournaments (starting with the 2026 FIFA World Cup). The system ingests data from multiple sources, engineers features, trains and compares multiple ML models, and exposes a live-updating dashboard where the user can run individual match experiments or simulate the entire tournament bracket in real time.

---

## Goals

- Predict the outcome (win/draw/loss and scoreline) of any football match using multiple interchangeable models
- Simulate a full tournament bracket via Monte Carlo, updating automatically as real results come in
- Support rigorous backtesting so model performance can be honestly measured and compared
- Be extensible: new data sources, features, and models should slot in without touching existing code
- Use as much historical data as possible — not just World Cup data but domestic leagues, friendlies, and qualifiers

---

## Non-Goals

- This is not a commercial product or betting tool
- No user authentication or multi-user support
- No real-time alerting or push notifications (polling is sufficient)

---

## Project Structure

```
/wcp                        # Installable Python package — pip install -e . makes wcp.* importable
  /models                   # wcp.models — one file per model; auto-discovered by the registry
  /features                 # wcp.features — feature computation (pure as-of-date functions)
  /pipelines                # wcp.pipelines — ingestion and transformation jobs
    /ingestion              # wcp.pipelines.ingestion
    /transformation         # wcp.pipelines.transformation
    /validation             # wcp.pipelines.validation — validation gates between layers
    /schemas                # wcp.pipelines.schemas — versioned pandera schema definitions
  /simulator                # wcp.simulator — Monte Carlo engine + bracket state machine
  /dashboard                # wcp.dashboard — Streamlit UI
  /backtest                 # wcp.backtest — walk-forward validation engine
  dev_utils.py              # wcp.dev_utils — DB connections, feature loading, display helpers
                            # Importable by notebooks and dashboard ONLY.
                            # wcp.models, wcp.features, wcp.pipelines, wcp.simulator,
                            # and wcp.backtest must never import from wcp.dev_utils.

/data
  /bronze                   # Raw API responses, immutable, append-only
  /silver                   # Cleaned, normalised records ready for feature engineering
  /features                 # Versioned feature cache (parquet, feature_set/version/date)

/notebooks
  /exploration              # One-off EDA and data quality checks
  /features                 # Prototyping new feature ideas before promoting to wcp.features
  /models                   # Experimenting with new model architectures
  /backtest                 # Ad-hoc backtesting runs

config.yaml                 # Poll intervals, active models, simulation settings — no secrets
pyproject.toml              # pip install -e . — one editable install makes all wcp.* importable
```

---

## Data Sources

### Historical (training)
| Source | What it provides | Access |
|---|---|---|
| StatsBomb Open Data | Event-level match data, xG, 360° tracking, World Cups + leagues | Free, GitHub |
| openfootball/worldcup.json | World Cup fixtures and results 1930–2026 | Free, GitHub |
| Kaggle football datasets | Aggregated match results, FIFA rankings history | Free |
| Transfermarkt (scrape) | Squad market values, player ages | Scraping |

### Live / Recent (inference + live tournament mode)
| Source | What it provides | Access |
|---|---|---|
| API-Football (api-sports.io) | Fixtures, live scores, standings, lineups, stats | Free tier + paid |
| Sportmonks | xG, Pressure Index, odds, live events | Paid |

### Data Layer Architecture
- **Bronze layer**: raw API JSON responses stored with ingestion timestamp; never modified
- **Silver layer**: cleaned, schema-validated records; transformation jobs promote from bronze
- **Feature cache**: parquet files keyed by `(feature_set, version, as_of_date)`; features are pure functions `(team_id, as_of_date) -> value` to prevent data leakage in backtesting
- Storage: **DuckDB** for analytical queries; file-based so no infrastructure required early on

---

## Feature Engineering

All features are computed as of a specific date to support honest walk-forward backtesting. Core feature groups:

- **ELO / FIFA ranking** at time of match
- **Recent form** — results over last N matches, weighted by recency and opposition strength
- **Head-to-head record** — historical matchup outcomes
- **xG averages** — attack and defence strength
- **Squad strength** — aggregate market value, average age
- **Tournament stage** — group stage vs. knockout pressure
- **Home/neutral venue** indicator
- **Days since last match** — fatigue proxy

New features are prototyped in `/notebooks/features` and promoted to the feature store once validated.

---

## Model Registry

Each model lives in `/models` as a single Python file and is auto-discovered at startup. Every model must implement a common interface:

```python
class BaseModel:
    required_features: list[str]   # declared upfront; registry validates availability
    hyperparameters: dict

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None: ...
    def predict_proba(self, X: pd.DataFrame) -> dict:
        # Returns {"home_win": p1, "draw": p2, "away_win": p3}
        ...
    def expected_score(self, X: pd.DataFrame) -> tuple[float, float]:
        # Returns (home_xG, away_xG) if model supports it
        ...
```

Planned baseline models (in order of complexity):
1. Poisson regression on goals scored/conceded
2. Ordered logistic regression (win/draw/loss directly)
3. XGBoost / LightGBM
4. Neural network (longer term)

MLflow is used for experiment tracking from the start, even if lightly — this avoids painful retro-fitting later.

---

## Experiment Runner

The core unit of the platform. Given two teams, a date, and a model, it:
1. Resolves features as of the given date from the feature cache
2. Calls `model.predict_proba()` and `model.expected_score()`
3. Returns a structured result including probabilities, expected score, and the features used

The dashboard exposes this as an interactive single-match experiment panel where the user can swap teams and models freely.

---

## Tournament Simulator

### Bracket State Machine
- Holds the full tournament state: completed results, live scores, and the remaining fixture tree
- Persisted to DuckDB so restarts are seamless
- A `pending_resimulation` flag in the DB acts as a lightweight event queue — any new result sets this flag, triggering the simulator

### Live Update Loop
- A scheduler polls the live data API at a configurable interval (e.g. every 60 seconds during active match windows)
- New results are written to the bracket state machine
- Any state change triggers a full re-simulation of all downstream fixtures
- Simulations run in a **process pool** so the UI stays responsive

### Monte Carlo Engine
- Runs N simulations (configurable, default 10,000) of the remaining tournament
- Each simulation samples match outcomes from the model's predicted probability distributions
- Aggregates to produce: probability of each team reaching each round, expected goals in each fixture, and an overall winner probability distribution
- Results are cached and surfaced in the dashboard

### Full Prediction Mode
The dashboard has a dedicated "Tournament" tab that:
- Shows the live bracket with completed results and in-progress simulations
- Auto-refreshes when the bracket state changes (Streamlit `st.rerun()` with polling, or WebSocket if Panel is used)
- Displays win-probability distributions as the tournament progresses without requiring any manual input from the user

---

## Backtesting Engine

Walk-forward validation to produce honest accuracy metrics:
1. Train model on data up to date T
2. Predict all matches in a held-out window starting at T
3. Advance T by one window and repeat
4. Score with log-loss, Brier score, and calibration curves

Every prediction is stored with its timestamp, features used, and model version — full audit trail for debugging model decisions.

---

## Dashboard

Built with **Streamlit** (initial) or **Panel** (if WebSocket-based live updates are needed). Two primary views:

**Match Experiment View**
- Team A vs Team B selector
- Date selector (for historical backtesting or future prediction)
- Model selector (all registered models shown)
- Output: win/draw/loss probabilities, expected score, SHAP feature importance

**Tournament View**
- Full bracket visualisation
- Live-updating win probability bars per team
- Historical results vs. model predictions side-by-side
- Simulation settings (N iterations, model to use)

---

## Notebooks Convention

Notebooks are **scratchpads only** — no production logic lives there. Once something proves useful, it is promoted to the appropriate module. Notebooks can import any `wcp.*` submodule cleanly via the local pip install (`pyproject.toml`). Common helpers (DB connections, feature loading shortcuts, display utilities) live in `wcp.dev_utils` — import that instead of copy-pasting across notebooks.

---

## Configuration

`config.yaml` at the project root controls:
- API keys and endpoints
- Poll intervals per data source
- Active model list (subset of auto-discovered models)
- Monte Carlo simulation count
- Feature set version to use
- Dashboard refresh rate

---

## Tech Stack Summary

| Layer | Choice | Rationale |
|---|---|---|
| Data store | DuckDB | Fast analytical queries, file-based, no infra |
| Scheduling | APScheduler (simple) / Prefect (scale) | Start simple, migrate if needed |
| ML tracking | MLflow | Experiment versioning from day one |
| Feature cache | Parquet via DuckDB | Fast, versionable, portable |
| Dashboard | Streamlit → Panel | Fast to start, upgrade path exists |
| Process pool | Python `concurrent.futures` | Keeps UI responsive during simulation |
| Dependency management | `pyproject.toml` + pip editable install | Clean imports in notebooks and modules |

---

## Milestones

1. **Data foundation** — bronze/silver pipeline working, historical data loaded, DuckDB schema locked
2. **Feature store v1** — core feature set implemented, as-of-date logic verified, leakage tests passing
3. **Model registry + baseline models** — Poisson and logistic regression plugged in, MLflow tracking on
4. **Backtesting engine** — walk-forward validation working, baseline model scores established
5. **Bracket state machine** — tournament structure loaded, manual result entry working
6. **Live update loop** — API polling, automatic re-simulation on new results
7. **Dashboard v1** — match experiment view and tournament view both functional
8. **Advanced models** — XGBoost / LightGBM, SHAP explanations, model comparison

---

## Future Work

A `PRDv2.md` will be written once v1 milestones are complete. It will cover the evolution of this project into a public-facing portfolio piece, including integration with a personal website, showcasing of modern data science and ML tooling, and a productionised deployment model.