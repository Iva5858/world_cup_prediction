# 2026 FIFA World Cup Predictor

A modular Python platform for predicting football match outcomes and simulating the 2026 FIFA World Cup bracket in real time. Built with DuckDB, scikit-learn, statsmodels, and Streamlit.

---

## Milestone status

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Data foundation — bronze/silver pipeline, historical data loaded | ✅ Complete |
| 2 | Feature store v1 — ELO ratings, recent form, leakage-proof as-of-date API | ✅ Complete |
| 3 | Model registry + baseline models — Poisson regression, ordered logistic | ✅ Complete |
| 4 | Backtesting engine — walk-forward validation, full predictions audit trail | ✅ Complete |
| 5 | Bracket state machine — tournament structure, manual result entry | ✅ Complete |
| 6 | Live update loop — API polling, automatic re-simulation | ✅ Complete |
| 7 | Dashboard v1 — match experiment view + tournament bracket view | ✅ Complete |
| 8 | Advanced models — XGBoost/LightGBM, SHAP, model comparison | ✅ Complete |

---

## Project layout

```
wcp/
  models/           # one file per model; auto-discovered by the registry
    base.py         # BaseModel ABC
    poisson_regression.py
    ordered_logistic.py
    registry.py     # runtime discovery + instantiation
    training_data.py
    run.py          # python -m wcp.models.run
  features/         # as-of-date feature computation (no data leakage)
    elo.py          # ELO rating timeline
    form.py         # rolling form (last-N weighted)
    store.py        # unified get_match_features() API
    run.py          # python -m wcp.features.run
  simulator/        # bracket state machine + Monte Carlo (M6)
    loader.py       # hard-coded 2026 WC draw (Dec 2025)
    bracket.py      # record results, advance slots, standings
    run.py          # python -m wcp.simulator.run
  backtest/         # walk-forward validation engine
    engine.py
    metrics.py
    run.py          # python -m wcp.backtest.run
  pipelines/        # ingestion + transformation + validation
    ingestion/      # martj42 (historical) + statsbomb (event data)
    transformation/
    validation/     # pandera schemas, layer-transition gates
    schemas/
  dashboard/        # Streamlit UI (M7)
  db.py             # DuckDB schema + connection
  dev_utils.py      # notebook/dashboard helpers only

data/
  bronze/           # raw API responses — append-only, never modified
  silver/           # cleaned, schema-validated records
  wcp.duckdb        # single DuckDB file (all analytical queries)

config.yaml         # all configurable settings — no secrets
pyproject.toml      # pip install -e .
```

---

## Quick start

```bash
# 1. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv && source .venv/bin/activate

# 2. Install the package (editable) + all optional groups
pip install -e ".[dev,ml]"

# 3. Ingest historical data (martj42 + StatsBomb open data)
python -m wcp.pipelines.run

# 4. Build feature store (ELO timeline + rolling form)
python -m wcp.features.run

# 5. Train baseline models and log to MLflow
python -m wcp.models.run

# 6. Run walk-forward backtest (~3–5 min)
python -m wcp.backtest.run

# 7. Load 2026 WC tournament structure
python -m wcp.simulator.run --load

# 8. Launch the dashboard
streamlit run wcp/dashboard/app.py

# (Optional) Start the live update loop — polls API-Football and re-simulates on new results
python -m wcp.simulator.live
```

---

## Data

| Source | Records | Date range |
|--------|---------|------------|
| martj42 (international results) | 49,328 matches | 1872 – 2026 |
| StatsBomb open data | 3,464 matches | 1999 – 2023 |
| **Total** | **52,792 matches** | **1872 – 2026** |

Feature store: 4.5 M ELO rating snapshots + 105 K rolling-form snapshots, all queryable with a single as-of-date key that prevents data leakage.

---

## Models

Both models are auto-discovered at runtime by scanning `wcp/models/*.py`.

### Poisson regression
Two independent GLMs (home goals, away goals) with L2 regularisation. Joint Poisson distribution → win/draw/loss probabilities via vectorised meshgrid. Also produces expected goals (`home_xg`, `away_xg`).

### Ordered logistic regression
`statsmodels.OrderedModel` with logit link. Treats win/draw/loss as ordinal outcomes on a latent performance axis. sklearn Pipeline handles mean imputation and standardisation before the statsmodels fit.

### Backtest results (walk-forward, 2000–2026)

| Model | Log-loss | Brier score | Accuracy | N predictions |
|-------|----------|-------------|----------|---------------|
| ordered_logistic | **0.909** | **0.179** | **57.6%** | 28,625 |
| poisson_regression | 0.921 | 0.181 | 56.9% | 28,625 |

Evaluation protocol: train on all data before date T, predict all matches in the following 30-day window, advance T by 7 days. Models retrained every 90 days.

---

## Tournament simulator

### Loading the bracket

```bash
python -m wcp.simulator.run --load
# → Tournament loaded: 48 teams, 104 fixtures.
```

The 2026 WC structure (December 2025 draw) is hard-coded in `wcp/simulator/loader.py`: 12 groups of 4 teams, 72 group-stage fixtures, and a 32-match knockout bracket template with slot descriptors (`"1A"`, `"W_R32_01"`, `"3best_2"`, etc.) that resolve automatically as results come in.

### Manual result entry

```bash
# Record a group-stage result
python -m wcp.simulator.run --record GS_A_01 2 0

# Record a knockout result decided by penalties (90+ET score, then pen score)
python -m wcp.simulator.run --record R32_01 1 1 5 4

# View standings after results
python -m wcp.simulator.run --standings A

# View bracket
python -m wcp.simulator.run --fixtures r32
python -m wcp.simulator.run --status
```

### Bracket slot resolution

Recording a result automatically calls `bracket.advance_bracket()`, which iterates until stable — resolving group winners/runners-up → R32 slots → R16 slots → QF → SF → Final in a single chain. The `pending_resimulation` flag in `simulation_control` is set on every new result, which the live update loop (M6) will watch to trigger Monte Carlo re-simulation.

### Python API

```python
from wcp import db
from wcp.simulator import bracket

con = db.connect()
bracket.ensure_loaded(con)                              # idempotent load
bracket.record_result(con, "GS_C_01", 3, 0)            # Brazil 3–0 Morocco
df = bracket.get_group_standings(con, "C")             # Group C table
state = bracket.get_bracket_state(con)                 # full snapshot
print(bracket.is_pending(con))                         # True → re-sim needed
```

### Notebook helpers (dev_utils)

```python
import wcp.dev_utils as wu
wu.tournament_standings("C")    # group C table as DataFrame
wu.tournament_fixtures("r32")   # R32 fixtures with team names
wu.backtest_summary()           # all backtest runs
wu.backtest_predictions(model_name="poisson_regression", deduplicated=True)
```

---

## Configuration

All settings live in `config.yaml`. Secrets (API keys) must never appear there — load from environment variables:

```bash
export WCP_API_FOOTBALL_KEY="your_key"
export WCP_SPORTMONKS_KEY="your_key"
```

Key config sections:

```yaml
simulation:
  monte_carlo_iterations: 10000   # simulations per tournament run

tournament:
  active_model: poisson_regression  # model used for Monte Carlo simulations

backtest:
  start_date: "2000-01-01"         # pre-2000 data used for ELO warm-up only
  window_size_days: 30
  step_size_days: 7
  retrain_interval_days: 90
```

---

## Technical debt

Tracked in [`DEBT.md`](DEBT.md). Key items before M6/M7:

| Item | Impact |
|------|--------|
| Trained models not persisted to disk | Blocks M6 live loop (must re-train on each restart) |
| `elo_diff` collinear with `home_elo`/`away_elo` in ordered logistic | Suppressed `HessianInversionWarning` on ~15% of retrain windows |
| No home/neutral venue feature | Poisson over-predicts home wins by +3.3% |
| StatsBomb transform re-reads all bronze files on every run | Slow incremental updates |

---

## Architecture decisions

**DuckDB** — file-based analytical database. No infrastructure, fast columnar queries, native Parquet support. All layers (bronze log, silver, feature cache, model runs, backtest audit, tournament state) live in a single `wcp.duckdb` file.

**As-of-date feature semantics** — every feature is computed from data with `match_date < prediction_date`. The `WHERE as_of_date < D ORDER BY as_of_date DESC LIMIT 1` pattern is enforced at the feature store layer so leakage is structurally impossible at inference time.

**Auto-discovery** — models are discovered at startup by scanning `wcp/models/*.py` and finding `BaseModel` subclasses. Adding a new model file is sufficient; no central registry to update.

**Layer boundaries** — `wcp.dev_utils` is importable only by notebooks and `wcp.dashboard`. Core layers (`wcp.models`, `wcp.features`, `wcp.pipelines`, `wcp.simulator`, `wcp.backtest`) are free of notebook-era helpers and independently testable.
