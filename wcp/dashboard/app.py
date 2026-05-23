"""2026 World Cup Predictor — Dashboard home page.

Entry point:
    streamlit run wcp/dashboard/app.py
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path when Streamlit is launched without
# the virtualenv activated (e.g. bare `streamlit run` instead of
# `.venv/bin/streamlit run`).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

import wcp.db as _db

st.set_page_config(
    page_title="2026 World Cup Predictor",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ 2026 FIFA World Cup Predictor")
st.caption("ELO + form-based match prediction · Monte Carlo tournament simulation · Walk-forward backtesting")

st.divider()

# --- Quick stats from the DB ---
@st.cache_data(ttl=300)
def _load_stats() -> dict:
    con = _db.connect(read_only=True)
    try:
        n_matches = con.execute("SELECT COUNT(*) FROM silver_matches").fetchone()[0]
        n_teams   = con.execute("SELECT COUNT(*) FROM silver_teams").fetchone()[0]
        n_bt      = con.execute("SELECT COUNT(*) FROM backtest_predictions").fetchone()[0]
        n_elo     = con.execute("SELECT COUNT(*) FROM feature_elo").fetchone()[0]

        models_q = con.execute(
            "SELECT model_name, metrics_json FROM model_runs ORDER BY trained_at DESC LIMIT 10"
        ).fetchall()

        last_sim = con.execute(
            "SELECT simulated_at, n_iterations, model_name FROM simulation_results ORDER BY simulated_at DESC LIMIT 1"
        ).fetchone()

        n_results = con.execute(
            "SELECT COUNT(*) FROM tournament_results"
        ).fetchone()[0]
    finally:
        con.close()

    import json
    model_metrics: dict[str, dict] = {}
    seen: set[str] = set()
    for name, mj in models_q:
        if name not in seen:
            model_metrics[name] = json.loads(mj) if mj else {}
            seen.add(name)

    return {
        "n_matches": n_matches,
        "n_teams":   n_teams,
        "n_bt":      n_bt,
        "n_elo":     n_elo,
        "model_metrics": model_metrics,
        "last_sim":  last_sim,
        "n_results": n_results,
    }


try:
    stats = _load_stats()
except Exception as exc:
    if "lock" in str(exc).lower() or "conflicting" in str(exc).lower():
        st.warning(
            "Database is locked by a running pipeline. "
            "Wait for it to finish, then refresh this page.",
            icon="⏳",
        )
    else:
        st.error(f"Could not load stats: {exc}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Historical matches", f"{stats['n_matches']:,}")
col2.metric("Teams in DB",        f"{stats['n_teams']:,}")
col3.metric("ELO snapshots",      f"{stats['n_elo']:,}")
col4.metric("Backtest predictions", f"{stats['n_bt']:,}")

st.divider()

# --- Model performance ---
st.subheader("Model performance (hold-out test set, latest training run)")
if stats["model_metrics"]:
    import pandas as pd
    rows = []
    for name, m in stats["model_metrics"].items():
        row: dict = {
            "Model":    name,
            "Log-loss": round(m.get("log_loss", float("nan")), 4),
            "Accuracy": f"{m.get('accuracy', 0)*100:.1f}%",
        }
        if "brier_score" in m:
            row["Brier"] = round(m["brier_score"], 4)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)
else:
    st.info("No model runs recorded yet — run `python -m wcp.models.run`.")

st.divider()

# --- Tournament status ---
st.subheader("Tournament status")
c1, c2, c3 = st.columns(3)
c1.metric("Results recorded", stats["n_results"])
if stats["last_sim"]:
    import pandas as pd
    sim_at, n_iter, model_name = stats["last_sim"]
    c2.metric("Last simulation",   str(pd.Timestamp(sim_at).strftime("%Y-%m-%d %H:%M UTC")) if sim_at else "—")
    c3.metric("Simulation model",  f"{model_name}  ({n_iter:,} iters)")
else:
    c2.metric("Last simulation", "—")
    c3.metric("Simulation model",  "—")

st.divider()

st.subheader("Navigation")
st.markdown("""
| Page | What it does |
|---|---|
| **Match Experiment** | Select any two teams, pick a model, get win/draw/loss probabilities, expected goals, and SHAP feature attribution. |
| **Tournament** | View group standings, the knockout bracket, and Monte Carlo win-probability distributions. Run a new simulation on demand. |
| **Data Health** | Inspect validation log, feature snapshots, and recent bronze-layer records. |
| **Model Comparison** | Side-by-side log-loss / Brier / accuracy for all trained models, per-matchup probability comparison, and calibration curves. |
""")
