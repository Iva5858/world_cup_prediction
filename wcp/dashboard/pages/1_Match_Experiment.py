"""Match Experiment — predict any matchup with any registered model."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import json
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

import wcp.db as _db
import wcp.dev_utils as wu
from wcp.features.store import get_match_features
from wcp.models import registry
from wcp.models.training_data import FEATURE_COLS

st.set_page_config(page_title="Match Experiment", page_icon="🔬", layout="wide")

_db_err = _db.check_available()
if _db_err:
    if "lock" in _db_err.lower() or "conflicting" in _db_err.lower():
        st.warning("Database is locked by a running pipeline. Wait for it to finish, then refresh.", icon="⏳")
    else:
        st.error(f"Cannot connect to database: {_db_err}")
    st.stop()

st.title("🔬 Match Experiment")
st.caption("Pick two teams, a date, and a model — get probabilities, expected goals, and SHAP attribution.")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def _all_teams() -> pd.DataFrame:
    """All teams from silver_teams, alphabetical."""
    return wu.silver_teams().sort_values("team_name").reset_index(drop=True)


@st.cache_data(ttl=3600)
def _tournament_teams() -> pd.DataFrame:
    con = _db.connect(read_only=True)
    try:
        return con.execute(
            "SELECT team_id, team_name, group_id FROM tournament_teams ORDER BY team_name"
        ).df()
    finally:
        con.close()


@st.cache_resource
def _trained_models() -> dict[str, object]:
    return registry.get_all_trained()


@st.cache_data(ttl=86400)
def _shap_background(n: int = 300) -> pd.DataFrame:
    """Sample feature vectors from backtest_predictions for SHAP background."""
    con = _db.connect(read_only=True)
    try:
        rows = con.execute(
            f"SELECT features_json FROM backtest_predictions ORDER BY RANDOM() LIMIT {n}"
        ).fetchall()
    finally:
        con.close()
    records = [json.loads(r[0]) for r in rows]
    df = pd.DataFrame(records)[FEATURE_COLS]
    return df.dropna()


@st.cache_resource
def _shap_explainers(model_name: str):
    """Build and cache SHAP explainers.

    Returns (kind, exp1, exp2):
      "poisson"   → (home_pipe_explainer, away_pipe_explainer)
      "tree"      → (TreeExplainer, None)
      None        → SHAP unavailable for this model
    """
    models = _trained_models()
    if model_name not in models:
        return None, None, None
    model = models[model_name]

    if model_name == "poisson_regression":
        if not hasattr(model, "_home_pipe") or model._home_pipe is None:
            return None, None, None
        bg = _shap_background()
        home_exp = shap.Explainer(model._home_pipe.predict, bg)
        away_exp = shap.Explainer(model._away_pipe.predict, bg)
        return "poisson", home_exp, away_exp

    if model_name in {"xgboost", "lightgbm"}:
        if not hasattr(model, "_clf") or model._clf is None:
            return None, None, None
        return "tree", shap.TreeExplainer(model._clf), None

    return None, None, None


# ---------------------------------------------------------------------------
# Sidebar — controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Match Setup")

    team_source = st.radio(
        "Team pool", ["2026 WC teams", "All historical teams"], index=0
    )

    if team_source == "2026 WC teams":
        teams_df = _tournament_teams()
        team_names = teams_df["team_name"].tolist()
        def _team_id(name: str) -> str:
            return teams_df.loc[teams_df["team_name"] == name, "team_id"].iloc[0]
    else:
        teams_df = _all_teams()
        team_names = teams_df["team_name"].tolist()
        def _team_id(name: str) -> str:
            return teams_df.loc[teams_df["team_name"] == name, "team_id"].iloc[0]

    home_name = st.selectbox("Home team", team_names, index=0)
    away_name = st.selectbox(
        "Away team",
        [t for t in team_names if t != home_name],
        index=min(1, len(team_names) - 2),
    )
    as_of = st.date_input("As of date", value=date.today(), max_value=date.today())

    trained = _trained_models()
    if not trained:
        st.error("No trained models found. Run `python -m wcp.models.run` first.")
        st.stop()

    model_name = st.selectbox("Model", list(trained.keys()))
    predict_btn = st.button("Predict", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

if not predict_btn:
    st.info("Configure the match in the sidebar and click **Predict**.")
    st.stop()

home_id = _team_id(home_name)
away_id = _team_id(away_name)

with st.spinner("Loading features and running model…"):
    con = _db.connect(read_only=True)
    try:
        raw_features = get_match_features(home_id, away_id, as_of, con)
    finally:
        con.close()

    model = trained[model_name]
    X = pd.DataFrame([{k: raw_features.get(k) for k in FEATURE_COLS}])
    proba_df = model.predict_proba(X)
    p_home = float(proba_df["home_win"].iloc[0])
    p_draw = float(proba_df["draw"].iloc[0])
    p_away = float(proba_df["away_win"].iloc[0])

    try:
        xg_df  = model.expected_score(X)
        home_xg = float(xg_df["home_xg"].iloc[0])
        away_xg = float(xg_df["away_xg"].iloc[0])
        has_xg  = True
    except NotImplementedError:
        has_xg = False

# ---------------------------------------------------------------------------
# Results — header
# ---------------------------------------------------------------------------

st.subheader(f"{home_name}  vs  {away_name}")
st.caption(f"Model: **{model_name}** · As of {as_of}")

st.divider()

# Probability gauges
pcol1, pcol2, pcol3 = st.columns(3)
pcol1.metric(f"🏠 {home_name} win", f"{p_home*100:.1f}%")
pcol2.metric("🤝 Draw",             f"{p_draw*100:.1f}%")
pcol3.metric(f"✈ {away_name} win",  f"{p_away*100:.1f}%")

# Probability bar
prob_df = pd.DataFrame({
    "Outcome":     [f"{home_name} win", "Draw", f"{away_name} win"],
    "Probability": [p_home, p_draw, p_away],
})
st.bar_chart(prob_df.set_index("Outcome"), use_container_width=True, height=200)

if has_xg:
    st.divider()
    xg1, xg2 = st.columns(2)
    xg1.metric(f"⚽ {home_name} xG", f"{home_xg:.2f}")
    xg2.metric(f"⚽ {away_name} xG", f"{away_xg:.2f}")

# ---------------------------------------------------------------------------
# Feature table
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Feature values")

feat_rows = []
label_map = {
    "home_elo":                   f"{home_name} ELO",
    "away_elo":                   f"{away_name} ELO",
    "elo_diff":                   "ELO difference (home − away)",
    "home_points_rate_10":        f"{home_name} points/game (last 10)",
    "home_goals_scored_10":       f"{home_name} goals scored/game (last 10)",
    "home_goals_conceded_10":     f"{home_name} goals conceded/game (last 10)",
    "away_points_rate_10":        f"{away_name} points/game (last 10)",
    "away_goals_scored_10":       f"{away_name} goals scored/game (last 10)",
    "away_goals_conceded_10":     f"{away_name} goals conceded/game (last 10)",
    "h2h_win_rate":               f"{home_name} H2H win rate",
    "h2h_goals_for":              f"{home_name} H2H avg goals scored",
    "h2h_goals_against":          f"{home_name} H2H avg goals conceded",
    "home_days_since_last_match": f"{home_name} days since last match",
    "away_days_since_last_match": f"{away_name} days since last match",
    "neutral_venue":              "Neutral venue",
    "home_xg_scored_10":          f"{home_name} xG scored/game (last 10)",
    "home_xg_conceded_10":        f"{home_name} xG conceded/game (last 10)",
    "away_xg_scored_10":          f"{away_name} xG scored/game (last 10)",
    "away_xg_conceded_10":        f"{away_name} xG conceded/game (last 10)",
}
for col in FEATURE_COLS:
    val = raw_features.get(col)
    feat_rows.append({"Feature": label_map.get(col, col), "Value": round(val, 3) if val is not None else "N/A"})

st.dataframe(pd.DataFrame(feat_rows).set_index("Feature"), use_container_width=True)

# ---------------------------------------------------------------------------
# SHAP — Poisson (dual xG) and tree models (multiclass)
# ---------------------------------------------------------------------------

_SHAP_MODELS = {"poisson_regression", "xgboost", "lightgbm"}

if model_name in _SHAP_MODELS:
    st.divider()
    st.subheader("SHAP feature attribution")

    with st.spinner("Computing SHAP values…"):
        shap_kind, exp1, exp2 = _shap_explainers(model_name)

    short_labels = [
        "Home ELO", "Away ELO", "ELO diff",
        "Home pts/g10", "Home gf/g10", "Home ga/g10",
        "Away pts/g10", "Away gf/g10", "Away ga/g10",
        "H2H win%", "H2H gf", "H2H ga",
        "Home days rest", "Away days rest", "Neutral",
        "Home xGf/10", "Home xGa/10",
        "Away xGf/10", "Away xGa/10",
    ]

    def _bar_chart(ax, vals, xlabel):
        colours = ["#e05c5c" if v < 0 else "#4a8fd4" for v in vals]
        ax.barh(short_labels, vals, color=colours)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.tick_params(labelsize=8)

    if shap_kind == "poisson" and has_xg:
        st.caption(
            "SHAP values show each feature's contribution to the Poisson xG prediction. "
            "Positive → increases xG; negative → decreases xG."
        )
        X_s = X[FEATURE_COLS].copy()
        home_shap = exp1(X_s)
        away_shap = exp2(X_s)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown(f"**{home_name} expected goals**")
            fig1, ax1 = plt.subplots(figsize=(5, 3))
            _bar_chart(ax1, home_shap.values[0], "SHAP → home xG")
            fig1.tight_layout(); st.pyplot(fig1); plt.close(fig1)
        with sc2:
            st.markdown(f"**{away_name} expected goals**")
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            _bar_chart(ax2, away_shap.values[0], "SHAP → away xG")
            fig2.tight_layout(); st.pyplot(fig2); plt.close(fig2)

    elif shap_kind == "tree":
        st.caption(
            "SHAP values show each feature's contribution to the predicted outcome "
            "probability.  Positive → increases that outcome's probability."
        )
        X_s = X[FEATURE_COLS].copy()
        raw = exp1.shap_values(X_s)
        # XGBoost returns (n_samples, n_features, n_classes); LightGBM returns list[n_classes]
        if isinstance(raw, list):
            hw_vals = np.array(raw[0][0])
            aw_vals = np.array(raw[2][0])
        else:
            hw_vals = raw[0, :, 0]
            aw_vals = raw[0, :, 2]

        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown(f"**{home_name} win probability**")
            fig1, ax1 = plt.subplots(figsize=(5, 3))
            _bar_chart(ax1, hw_vals, "SHAP → P(home win)")
            fig1.tight_layout(); st.pyplot(fig1); plt.close(fig1)
        with sc2:
            st.markdown(f"**{away_name} win probability**")
            fig2, ax2 = plt.subplots(figsize=(5, 3))
            _bar_chart(ax2, aw_vals, "SHAP → P(away win)")
            fig2.tight_layout(); st.pyplot(fig2); plt.close(fig2)

    else:
        st.info("SHAP explainer not available for this model.")
