# 2026 FIFA World Cup Predictor

A modular Python platform for predicting football match outcomes and simulating the 2026 FIFA World Cup bracket. Built with DuckDB, scikit-learn, XGBoost, LightGBM, statsmodels, and Streamlit.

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
| 7 | Dashboard v1 — match experiment, tournament bracket, data health views | ✅ Complete |
| 8 | Advanced models — XGBoost, LightGBM, SHAP, model comparison dashboard | ✅ Complete |
| 9 | Feature expansion — H2H, fatigue, neutral venue, xG rolling averages (19 features) | ✅ Complete |

---

## Project layout

```
wcp/
  models/                    # one file per model; auto-discovered by the registry
    base.py                  # BaseModel ABC
    poisson_regression.py
    ordered_logistic.py
    xgboost_model.py
    lightgbm_model.py
    registry.py              # runtime discovery + instantiation
    training_data.py         # 19-feature SQL builder + FEATURE_COLS / TARGET_COLS
    run.py                   # python -m wcp.models.run

  features/                  # as-of-date feature computation (no data leakage)
    elo.py                   # ELO rating timeline
    form.py                  # rolling form + days-since-last-match
    hth.py                   # head-to-head win rate, goals for/against
    xg.py                    # rolling xG scored/conceded (StatsBomb only)
    store.py                 # unified get_match_features() / build_all() API
    run.py                   # python -m wcp.features.run

  simulator/                 # bracket state machine + Monte Carlo
    loader.py                # hard-coded 2026 WC draw (Dec 2025)
    bracket.py               # record results, advance slots, standings
    monte_carlo.py           # parallel/sequential simulation; 19-feature batch predict
    run.py                   # python -m wcp.simulator.run

  backtest/                  # walk-forward validation engine
    engine.py
    metrics.py
    run.py                   # python -m wcp.backtest.run

  pipelines/                 # ingestion + transformation + validation
    ingestion/
      martj42.py             # 49 K international results (1872–2026)
      statsbomb.py           # 3 464 StatsBomb open-data matches
      statsbomb_events.py    # shot-event xG aggregation → match_xg
    transformation/
    validation/              # pandera schemas, layer-transition gates
    schemas/
    run.py                   # full pipeline entry point

  dashboard/                 # Streamlit UI
    app.py                   # home page — DB stats, model metrics, nav
    pages/
      1_Match_Experiment.py  # predict any matchup + SHAP attribution
      2_Tournament.py        # bracket visual, group standings, Monte Carlo charts
      3_Data_Health.py       # validation log, feature snapshots, bronze inspector
      4_Model_Comparison.py  # log-loss/Brier/calibration across all models

  db.py                      # DuckDB schema + connection + check_available()
  dev_utils.py               # notebook/dashboard helpers only

data/
  bronze/           # raw API responses — append-only, never modified
  models/           # serialised model .pkl files
  wcp.duckdb        # single DuckDB file (all analytical queries)

config.yaml         # all configurable settings — no secrets
pyproject.toml      # pip install -e .
DEBT.md             # tracked technical debt
```

---

## Quick start

```bash
# 1. Create and activate a Python 3.11 virtual environment
python3.11 -m venv .venv && source .venv/bin/activate

# 2. Install the package (editable) + all optional groups
pip install -e ".[dev,ml]"

# 3. Ingest historical data + StatsBomb xG events (~45 min first run)
python -m wcp.pipelines.run

# 4. Build feature store (ELO + form + xG timelines)
python -m wcp.features.run

# 5. Train all models and log to MLflow
python -m wcp.models.run

# 6. Run walk-forward backtest (~3–5 min)
python -m wcp.backtest.run

# 7. Load 2026 WC tournament structure
python -m wcp.simulator.run --load

# 8. Launch the dashboard
.venv/bin/streamlit run wcp/dashboard/app.py

# (Optional) Start the live update loop
python -m wcp.simulator.live
```

> **Note:** `python -m wcp.pipelines.run` fetches StatsBomb shot events for all 3,464 matches
> to populate the xG feature. This is a one-time cost (~45 min); subsequent runs skip
> already-processed matches via `ON CONFLICT DO NOTHING`.

---

## Data

| Source | Records | Date range |
|--------|---------|------------|
| martj42 (international results) | 49,328 matches | 1872 – 2026 |
| StatsBomb open data | 3,464 matches | 1999 – 2023 |
| **Total** | **52,792 matches** | **1872 – 2026** |

**Feature store:**
- 4.5 M ELO rating snapshots
- 105 K rolling-form snapshots
- 6,928 xG rolling-average snapshots (StatsBomb-covered teams only)

All features are queryable with a single `(team_id, as_of_date)` key that structurally prevents data leakage.

---

## Features

19 features are computed for every match prediction. All obey strict `as_of_date < match_date` semantics.

| Group | Features |
|-------|----------|
| ELO | `home_elo`, `away_elo`, `elo_diff` |
| Recent form (last 10) | `home/away_points_rate_10`, `home/away_goals_scored_10`, `home/away_goals_conceded_10` |
| Head-to-head | `h2h_win_rate`, `h2h_goals_for`, `h2h_goals_against` |
| Fatigue | `home/away_days_since_last_match` |
| Context | `neutral_venue` |
| xG rolling (last 10) | `home/away_xg_scored_10`, `home/away_xg_conceded_10` *(NULL for non-StatsBomb matches; imputed at train time)* |

> `elo_diff` is excluded from the ordered-logistic model (collinear with `home_elo` + `away_elo`).

---

## Models

All models are auto-discovered at runtime by scanning `wcp/models/*.py` for `BaseModel` subclasses.

### Poisson regression
Two independent GLMs (home goals, away goals) with L2 regularisation. Joint Poisson distribution → win/draw/loss probabilities via vectorised meshgrid. Also produces expected goals (`home_xg`, `away_xg`). SHAP attribution via `shap.Explainer` on each pipeline.

### Ordered logistic regression
`statsmodels.OrderedModel` with logit link treats win/draw/loss as an ordinal outcome on a latent home-team performance axis. sklearn Pipeline handles mean imputation and standardisation.

### XGBoost
`xgb.XGBClassifier` with `multi:softprob` objective; mean-imputed features. SHAP via `shap.TreeExplainer` returning per-class attributions.

### LightGBM
`lgb.LGBMClassifier` with `multiclass` objective. Imputed arrays are wrapped back into a DataFrame to preserve feature names. SHAP via `shap.TreeExplainer`.

### Hold-out test metrics (last 20% of matches by date, 10,544 rows)

| Model | Log-loss ↓ | Brier ↓ | Accuracy ↑ |
|-------|-----------|---------|-----------|
| **xgboost** | **0.8839** | **0.5201** | **59.3%** |
| ordered_logistic | 0.8856 | 0.5205 | 59.3% |
| lightgbm | 0.8920 | 0.5250 | 58.8% |
| poisson_regression | 0.8986 | 0.5287 | 58.6% |

---

## Dashboard

Launch with `.venv/bin/streamlit run wcp/dashboard/app.py`. All pages show a friendly warning instead of crashing when a pipeline is holding the database write lock.

| Page | Description |
|------|-------------|
| **Home** | DB row counts, latest model metrics, tournament status |
| **Match Experiment** | Select any two teams + model → win/draw/loss probabilities, expected goals, SHAP bar charts (Poisson dual-xG or tree multiclass) |
| **Tournament** | Predicted bracket visualization (mirrored bracket with blue/green match boxes), fate breakdown stacked bar, probability heatmap, group standings, Monte Carlo run controls |
| **Data Health** | Validation log (pass/fail/warn per layer), feature snapshot for any (team, date) pair, bronze-layer file inspector |
| **Model Comparison** | Side-by-side log-loss/Brier/accuracy, per-matchup probability comparison across all models, reliability calibration curves |

### Bracket visualization

The Tournament → Knockout Bracket tab renders a full 32-team mirrored bracket:
- **Blue boxes** — predicted winner of that match (model probability shown)
- **Green boxes** — confirmed actual result
- Unresolved slots are filled from group standings and Monte Carlo simulation probabilities
- Model selector lets you switch between all four trained models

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

# View standings
python -m wcp.simulator.run --standings A

# View bracket
python -m wcp.simulator.run --fixtures r32
```

### Python API

```python
from wcp import db
from wcp.simulator import bracket

con = db.connect()
bracket.ensure_loaded(con)
bracket.record_result(con, "GS_C_01", 3, 0)
df = bracket.get_group_standings(con, "C")
state = bracket.get_bracket_state(con)
```

---

## Monte Carlo simulator

`wcp.simulator.monte_carlo.run(con, model, n_iterations, n_workers)` batch-predicts all 32×31 ordered team pairs in one model call, then distributes simulation iterations across worker processes (with a sequential fallback for macOS + Streamlit spawn issues).

Feature lookup for tournament teams includes all 19 features:
- ELO, form, xG from the feature store
- H2H computed from historical matches among tournament teams
- `neutral_venue=1.0` for all WC fixtures
- Days-since-last-match from silver_matches

---

## Configuration

All settings live in `config.yaml`. Secrets must never appear there — load from environment variables:

```bash
export WCP_API_FOOTBALL_KEY="your_key"
```

Key config sections:

```yaml
simulation:
  monte_carlo_iterations: 10000

tournament:
  active_model: xgboost

models:
  xgboost:
    n_estimators: 300
    max_depth: 4
    learning_rate: 0.05
  lightgbm:
    n_estimators: 300
    num_leaves: 31
```

---

## Architecture decisions

**DuckDB** — file-based analytical database; no infrastructure. All layers (bronze log, silver, feature cache, model runs, backtest audit trail, tournament state, xG store) live in a single `wcp.duckdb` file. `db.check_available()` lets the dashboard detect a concurrent pipeline write lock and show a clean warning instead of crashing.

**As-of-date feature semantics** — every feature is computed from data with `match_date < prediction_date`. The `WHERE as_of_date < D ORDER BY as_of_date DESC LIMIT 1` pattern is enforced at the feature store layer so leakage is structurally impossible at inference time.

**19-feature training SQL** — `training_data.build()` uses a single DuckDB query with correlated subqueries to join each match with its most-recent feature snapshot in one pass — the same as-of-date semantics used at inference time, and far faster than row-by-row Python.

**Auto-discovery** — models are discovered at startup by scanning `wcp/models/*.py`. Adding a new model file is sufficient; no central registry to update.

**Layer boundaries** — `wcp.dev_utils` is importable only by notebooks and `wcp.dashboard`. Core layers (`wcp.models`, `wcp.features`, `wcp.pipelines`, `wcp.simulator`, `wcp.backtest`) are free of notebook-era helpers and independently testable.
