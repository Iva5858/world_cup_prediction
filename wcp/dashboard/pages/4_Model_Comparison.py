"""Model Comparison — side-by-side metrics and per-matchup probability comparison."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import json
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import wcp.db as _db
from wcp.models import registry
from wcp.models.training_data import FEATURE_COLS
from wcp.features.store import get_match_features

st.set_page_config(page_title="Model Comparison", page_icon="📊", layout="wide")

_db_err = _db.check_available()
if _db_err:
    if "lock" in _db_err.lower() or "conflicting" in _db_err.lower():
        st.warning("Database is locked by a running pipeline. Wait for it to finish, then refresh.", icon="⏳")
    else:
        st.error(f"Cannot connect to database: {_db_err}")
    st.stop()

st.title("📊 Model Comparison")
st.caption("Head-to-head metrics, probability comparisons, and calibration across all trained models.")


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource
def _trained_models() -> dict[str, object]:
    return registry.get_all_trained()


@st.cache_data(ttl=300)
def _model_metrics() -> pd.DataFrame:
    """Latest run metrics per model from model_runs."""
    con = _db.connect(read_only=True)
    try:
        rows = con.execute("""
            SELECT model_name, metrics_json, trained_at, n_samples
            FROM model_runs
            ORDER BY trained_at DESC
        """).fetchall()
    finally:
        con.close()

    seen: set[str] = set()
    records = []
    for name, mj, trained_at, n_samples in rows:
        if name not in seen:
            m = json.loads(mj) if mj else {}
            records.append({
                "Model":      name,
                "Log-loss":   round(m.get("log_loss", float("nan")), 4),
                "Brier":      round(m.get("brier_score", float("nan")), 4),
                "Accuracy":   f"{m.get('accuracy', 0)*100:.1f}%",
                "Train rows": f"{n_samples:,}",
                "Trained at": str(pd.Timestamp(trained_at).strftime("%Y-%m-%d %H:%M UTC")) if trained_at else "—",
            })
            seen.add(name)
    return pd.DataFrame(records)


@st.cache_data(ttl=3600)
def _tournament_teams() -> pd.DataFrame:
    con = _db.connect(read_only=True)
    try:
        return con.execute(
            "SELECT team_id, team_name FROM tournament_teams ORDER BY team_name"
        ).df()
    finally:
        con.close()


@st.cache_data(ttl=86400)
def _calibration_data() -> pd.DataFrame:
    """Sample backtest predictions for calibration curves."""
    con = _db.connect(read_only=True)
    try:
        df = con.execute("""
            SELECT model_name, p_home_win, p_draw, p_away_win, actual_outcome
            FROM backtest_predictions
            ORDER BY RANDOM()
            LIMIT 5000
        """).df()
    finally:
        con.close()
    return df


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_metrics, tab_matchup, tab_calib = st.tabs(
    ["Performance Metrics", "Matchup Comparison", "Calibration"]
)


# ── Tab 1: Performance Metrics ───────────────────────────────────────────────
with tab_metrics:
    metrics_df = _model_metrics()

    if metrics_df.empty:
        st.info("No model runs recorded yet — run `python -m wcp.models.run` first.")
    else:
        st.dataframe(metrics_df.set_index("Model"), use_container_width=True)

        st.divider()
        st.markdown(
            "**Lower** Log-loss and Brier score = better calibrated. "
            "**Higher** Accuracy = more often correct on the top outcome. "
            "All metrics computed on a chronological hold-out (last 20% of matches by date)."
        )

        # Bar chart comparing log-loss
        numeric = metrics_df.copy()
        numeric["Log-loss"] = pd.to_numeric(numeric["Log-loss"], errors="coerce")
        fig, ax = plt.subplots(figsize=(7, 3))
        bars = ax.bar(numeric["Model"], numeric["Log-loss"], color="#4a8fd4")
        ax.set_ylabel("Log-loss (lower = better)")
        ax.set_title("Hold-out log-loss by model")
        for bar, val in zip(bars, numeric["Log-loss"]):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ── Tab 2: Matchup Comparison ────────────────────────────────────────────────
with tab_matchup:
    st.markdown(
        "Select a matchup and see how each trained model rates the probabilities."
    )

    teams_df = _tournament_teams()
    t_names = teams_df["team_name"].tolist()
    tid_map = dict(zip(teams_df["team_name"], teams_df["team_id"]))

    mc1, mc2, mc3 = st.columns(3)
    cmp_home = mc1.selectbox("Home team", t_names, key="cmp_home")
    cmp_away = mc2.selectbox("Away team",
                             [t for t in t_names if t != cmp_home],
                             key="cmp_away")
    cmp_date = mc3.date_input("As of date", value=date.today(),
                              max_value=date.today(), key="cmp_date")

    if st.button("Compare models", type="primary"):
        home_id = tid_map[cmp_home]
        away_id = tid_map[cmp_away]

        con = _db.connect(read_only=True)
        try:
            feats = get_match_features(home_id, away_id, cmp_date, con)
        finally:
            con.close()

        X = pd.DataFrame([{k: feats.get(k) for k in FEATURE_COLS}])

        trained = _trained_models()
        if not trained:
            st.error("No trained models found.")
            st.stop()

        rows = []
        for mname, model in sorted(trained.items()):
            try:
                pdf = model.predict_proba(X)
                rows.append({
                    "Model":    mname,
                    "Home win": round(float(pdf["home_win"].iloc[0]), 4),
                    "Draw":     round(float(pdf["draw"].iloc[0]), 4),
                    "Away win": round(float(pdf["away_win"].iloc[0]), 4),
                })
            except Exception as exc:
                rows.append({
                    "Model": mname,
                    "Home win": float("nan"),
                    "Draw":     float("nan"),
                    "Away win": float("nan"),
                })

        cmp_df = pd.DataFrame(rows)

        st.subheader(f"{cmp_home}  vs  {cmp_away}  (as of {cmp_date})")
        st.dataframe(
            cmp_df.set_index("Model").style.format("{:.1%}"),
            use_container_width=True,
        )

        # Grouped bar chart
        outcomes = ["Home win", "Draw", "Away win"]
        x = np.arange(len(cmp_df))
        width = 0.25
        colours = ["#4a8fd4", "#aaaaaa", "#e05c5c"]

        fig, ax = plt.subplots(figsize=(max(6, len(cmp_df) * 1.8), 4))
        for i, (outcome, colour) in enumerate(zip(outcomes, colours)):
            vals = cmp_df[outcome].values
            rects = ax.bar(x + (i - 1) * width, vals, width, label=outcome, color=colour)
            for rect, val in zip(rects, vals):
                if not np.isnan(val):
                    ax.text(rect.get_x() + rect.get_width() / 2,
                            rect.get_height() + 0.005,
                            f"{val:.0%}", ha="center", va="bottom", fontsize=7)

        ax.set_xticks(x)
        ax.set_xticklabels(cmp_df["Model"], rotation=15, ha="right")
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.legend()
        ax.set_title(f"{cmp_home} vs {cmp_away} — model comparison")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ── Tab 3: Calibration ───────────────────────────────────────────────────────
with tab_calib:
    st.markdown(
        "A well-calibrated model's predicted probabilities match observed frequencies. "
        "The diagonal dashed line is perfect calibration."
    )

    cal_df = _calibration_data()

    if cal_df.empty:
        st.info("No backtest predictions found — run `python -m wcp.backtest.run` first.")
    else:
        model_names = sorted(cal_df["model_name"].unique())
        n_bins = st.slider("Calibration bins", min_value=5, max_value=20, value=10)

        def _calibration_curve(probs: np.ndarray, labels_match: np.ndarray, n_bins: int):
            bins = np.linspace(0, 1, n_bins + 1)
            mean_pred, frac_pos = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (probs >= lo) & (probs < hi)
                if mask.sum() > 0:
                    mean_pred.append(probs[mask].mean())
                    frac_pos.append(labels_match[mask].mean())
            return np.array(mean_pred), np.array(frac_pos)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        outcome_cols = [
            ("p_home_win", 0, "Home win"),
            ("p_draw",     1, "Draw"),
            ("p_away_win", 2, "Away win"),
        ]
        colours_cycle = ["#4a8fd4", "#e07c3c", "#5cb85c", "#9b59b6", "#e05c5c"]

        for ax, (pred_col, outcome_val, title) in zip(axes, outcome_cols):
            ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Perfect")
            for mname, colour in zip(model_names, colours_cycle):
                sub = cal_df[cal_df["model_name"] == mname]
                if sub.empty or pred_col not in sub.columns:
                    continue
                probs = sub[pred_col].values.astype(float)
                actual = (sub["actual_outcome"].values == outcome_val).astype(float)
                mp, fp = _calibration_curve(probs, actual, n_bins)
                if len(mp) > 0:
                    ax.plot(mp, fp, "o-", label=mname, color=colour, markersize=4)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed frequency" if ax is axes[0] else "")
            ax.set_title(title)
            ax.legend(fontsize=7)

        fig.suptitle("Reliability diagrams (from backtest predictions)", fontsize=11)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
