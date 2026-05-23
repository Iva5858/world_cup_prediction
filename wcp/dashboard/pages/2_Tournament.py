"""Tournament — group standings, knockout bracket, and Monte Carlo win probabilities."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import date as _date

import wcp.db as _db
import wcp.dev_utils as wu
from wcp.models import registry
from wcp.simulator import bracket, monte_carlo
from wcp.models.training_data import FEATURE_COLS

st.set_page_config(page_title="Tournament", page_icon="🏆", layout="wide")

_db_err = _db.check_available()
if _db_err:
    if "lock" in _db_err.lower() or "conflicting" in _db_err.lower():
        st.warning("Database is locked by a running pipeline. Wait for it to finish, then refresh.", icon="⏳")
    else:
        st.error(f"Cannot connect to database: {_db_err}")
    st.stop()

st.title("🏆 Tournament — 2026 FIFA World Cup")


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data(ttl=30)
def _standings() -> pd.DataFrame:
    con = _db.connect(read_only=True)
    try:
        bracket.ensure_loaded(con)
        return bracket.get_group_standings(con)
    finally:
        con.close()


@st.cache_data(ttl=30)
def _fixtures(stage: str | None = None) -> pd.DataFrame:
    return wu.tournament_fixtures(stage)


@st.cache_data(ttl=30)
def _latest_sim_results() -> pd.DataFrame:
    con = _db.connect(read_only=True)
    try:
        # Get results from the most recent simulation run.
        row = con.execute(
            "SELECT sim_run_id FROM simulation_results ORDER BY simulated_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return pd.DataFrame()
        sim_run_id = row[0]
        df = con.execute("""
            SELECT sr.team_id, tt.team_name, tt.group_id, sr.round,
                   sr.probability, sr.n_iterations, sr.model_name, sr.simulated_at
            FROM simulation_results sr
            JOIN tournament_teams tt ON tt.team_id = sr.team_id
            WHERE sr.sim_run_id = ?
        """, [sim_run_id]).df()
    finally:
        con.close()
    return df


@st.cache_data(ttl=30)
def _pending() -> bool:
    con = _db.connect(read_only=True)
    try:
        return bracket.is_pending(con)
    finally:
        con.close()


@st.cache_data(ttl=120, show_spinner=False)
def _predicted_bracket(model_name: str) -> dict:
    """Resolve all knockout slots via standings/simulation, predict every match.

    Returns {fixture_id: match_info_dict}.
    """
    from wcp.features.store import get_match_features

    con = _db.connect(read_only=True)
    try:
        bracket.ensure_loaded(con)

        fx_df = con.execute("""
            SELECT tf.fixture_id, tf.stage, tf.round_slot,
                   tf.home_team_id, tf.away_team_id,
                   tf.home_source,  tf.away_source, tf.status,
                   tr.home_score,   tr.away_score
            FROM tournament_fixtures tf
            LEFT JOIN tournament_results tr ON tr.fixture_id = tf.fixture_id
            WHERE tf.stage != 'group'
            ORDER BY tf.stage, tf.round_slot
        """).df()

        teams_df = con.execute("SELECT team_id, team_name FROM tournament_teams").df()
        tid_to_name: dict[str, str] = dict(zip(teams_df.team_id, teams_df.team_name))

        # Slot → team from group standings (1A, 2B, …)
        standings = bracket.get_group_standings(con)
        slot_to_tid: dict[str, str] = {}
        slot_to_name: dict[str, str] = {}
        if not standings.empty:
            for _, row in standings.iterrows():
                key = f"{int(row['rank'])}{row['group']}"
                slot_to_tid[key]  = row["team_id"]
                slot_to_name[key] = row["team_name"]

        # 3rd-place slots → resolve from latest simulation
        sim_row = con.execute(
            "SELECT sim_run_id FROM simulation_results ORDER BY simulated_at DESC LIMIT 1"
        ).fetchone()
        if sim_row:
            sim_sub = con.execute(
                "SELECT team_id, round, probability FROM simulation_results WHERE sim_run_id = ?",
                [sim_row[0]],
            ).df()
            ge = sim_sub[sim_sub["round"] == "group_exit"].set_index("team_id")["probability"]
            assigned = set(slot_to_tid.values())
            thirds = [
                (tid, 1.0 - float(ge.loc[tid]) if tid in ge.index else 0.0)
                for tid in sim_sub["team_id"].unique()
                if tid not in assigned
            ]
            thirds.sort(key=lambda x: -x[1])
            for i, (tid, _) in enumerate(thirds[:8]):
                slot_to_tid[f"3best_{i+1}"]  = tid
                slot_to_name[f"3best_{i+1}"] = tid_to_name.get(tid, tid)

        trained = registry.get_all_trained()
        model   = trained.get(model_name)

        w_slot: dict[str, str] = {}
        l_slot: dict[str, str] = {}

        def resolve(tid_val, src_val):
            if pd.notna(tid_val) and tid_val:
                t = str(tid_val)
                return t, tid_to_name.get(t, t)
            src = src_val or ""
            for lkp in (slot_to_tid, w_slot, l_slot):
                if src in lkp:
                    t = lkp[src]
                    return t, tid_to_name.get(t, t)
            return None, (src or "TBD")

        results: dict[str, dict] = {}
        for stage in ("r32", "r16", "qf", "sf", "3po", "final"):
            for _, fx in fx_df[fx_df["stage"] == stage].sort_values("round_slot").iterrows():
                fid = fx["fixture_id"]
                home_tid, home_name = resolve(fx.get("home_team_id"), fx.get("home_source"))
                away_tid, away_name = resolve(fx.get("away_team_id"), fx.get("away_source"))

                rs      = str(fx.get("round_slot", ""))
                digits  = "".join(filter(str.isdigit, rs))
                slot_num = int(digits) if digits else 0

                actual = False
                if fx.get("status") == "completed" and pd.notna(fx.get("home_score")):
                    hs, aws = int(fx["home_score"]), int(fx["away_score"])
                    winner_tid = home_tid if hs >= aws else away_tid
                    loser_tid  = away_tid if hs >= aws else home_tid
                    home_p, away_p = (1.0, 0.0) if hs > aws else (0.0, 1.0) if aws > hs else (0.5, 0.5)
                    actual = True
                elif home_tid and away_tid and model:
                    try:
                        feats = get_match_features(home_tid, away_tid, _date.today(), con, neutral_venue=True)
                        X = pd.DataFrame([{k: feats.get(k) for k in FEATURE_COLS}])
                        pr = model.predict_proba(X)
                        hw, d, aw = float(pr["home_win"].iloc[0]), float(pr["draw"].iloc[0]), float(pr["away_win"].iloc[0])
                        home_p = hw + 0.5 * d
                        away_p = aw + 0.5 * d
                        home_p /= (home_p + away_p); away_p = 1.0 - home_p
                        winner_tid = home_tid if home_p >= away_p else away_tid
                        loser_tid  = away_tid if home_p >= away_p else home_tid
                    except Exception:
                        home_p, away_p = 0.5, 0.5
                        winner_tid, loser_tid = home_tid, away_tid
                else:
                    home_p, away_p = 0.5, 0.5
                    winner_tid, loser_tid = home_tid, away_tid

                winner_name = tid_to_name.get(winner_tid, winner_tid or "?") if winner_tid else "?"
                if winner_tid: w_slot[f"W_{fid}"] = winner_tid
                if loser_tid:  l_slot[f"L_{fid}"] = loser_tid

                results[fid] = dict(
                    stage=stage, round_slot=rs, slot_num=slot_num,
                    home_tid=home_tid, away_tid=away_tid,
                    home_name=home_name, away_name=away_name,
                    home_p=home_p, away_p=away_p,
                    winner_tid=winner_tid, winner_name=winner_name,
                    actual=actual,
                )
    finally:
        con.close()

    return results


def _draw_bracket_figure(match_data: dict) -> go.Figure:
    """Render a mirrored tournament bracket as a plotly figure.

    Left half:  R32 (far-left) → R16 → QF → SF → Final (centre)
    Right half: R32 (far-right) → R16 → QF → SF → Final (centre)
    """
    # ── Layout constants ──────────────────────────────────────────────────────
    BW = 1.25    # box half-width  (full box = 2.5 x-units)
    TH = 0.42    # team row half-height (each team slot = 0.84 y-units)
    SP = 4.0     # y-spacing between R32 match centres
    N  = 8       # R32 matches per bracket half

    # x-centres per round, left side progresses right, right side progresses left
    LX = [1.5, 5.5, 9.5, 13.5]        # R32, R16, QF, SF  (left)
    RX = [31.5, 27.5, 23.5, 19.5]     # R32, R16, QF, SF  (right)
    FINAL_X = 16.5

    # y-centres: top match at highest y, recursively mid-pointed each round
    r32_y = [(N - 1 - i) * SP + SP / 2 for i in range(N)]
    def _mids(ys): return [(ys[2*j] + ys[2*j+1]) / 2 for j in range(len(ys) // 2)]
    r16_y = _mids(r32_y); qf_y = _mids(r16_y); sf_y = _mids(qf_y)
    final_y = sf_y[0]
    level_y = [r32_y, r16_y, qf_y, sf_y]

    # ── Sort matches by stage / slot ──────────────────────────────────────────
    def _by(stage):
        return sorted([(f, m) for f, m in match_data.items() if m["stage"] == stage],
                      key=lambda x: x[1]["slot_num"])

    r32_all = _by("r32"); r16_all = _by("r16")
    qf_all  = _by("qf");  sf_all  = _by("sf")
    fin_all = _by("final"); tpo_all = _by("3po")

    halves = {
        "l": [r32_all[:N], r16_all[:N//2], qf_all[:N//4], sf_all[:1]],
        "r": [r32_all[N:], r16_all[N//2:], qf_all[N//4:], sf_all[1:]],
    }

    fig = go.Figure()

    def _line(x0, y0, x1, y1):
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                      line=dict(color="#b0b0b0", width=1.0))

    def _match_box(xc, yc, m):
        win_is_home = m["winner_name"] == m["home_name"]
        for is_home in (True, False):
            y_lo = yc if is_home else yc - TH * 2
            y_hi = yc + TH * 2 if is_home else yc
            is_win = is_home == win_is_home
            if m["actual"]:
                bg, fg = ("#16a34a", "white") if is_win else ("#e5e7eb", "#374151")
            else:
                bg, fg = ("#2563eb", "white") if is_win else ("#f9fafb", "#4b5563")
            fig.add_shape(type="rect", x0=xc - BW, y0=y_lo, x1=xc + BW, y1=y_hi,
                          fillcolor=bg, line=dict(color="#9ca3af", width=0.5), layer="below")
            raw = m["home_name"] if is_home else m["away_name"]
            prob = m["home_p"] if is_home else m["away_p"]
            label = (raw[:13] + "…") if len(raw) > 14 else raw
            if 0.02 < prob < 0.98:
                label += f" {prob:.0%}"
            fig.add_annotation(x=xc, y=(y_lo + y_hi) / 2, text=label,
                               showarrow=False, font=dict(size=8, color=fg),
                               xanchor="center", yanchor="middle")

    def _conn_left(xc, yc, px_, py):
        xm = (xc + px_) / 2
        _line(xc + BW, yc, xm, yc); _line(xm, yc, xm, py); _line(xm, py, px_ - BW, py)

    def _conn_right(xc, yc, px_, py):
        xm = (xc + px_) / 2
        _line(xc - BW, yc, xm, yc); _line(xm, yc, xm, py); _line(xm, py, px_ + BW, py)

    # ── Draw both halves ──────────────────────────────────────────────────────
    for side, conn_fn, x_seq in (("l", _conn_left, LX), ("r", _conn_right, RX)):
        for lvl, matches in enumerate(halves[side]):
            for i, (_, m) in enumerate(matches):
                if i < len(level_y[lvl]):
                    _match_box(x_seq[lvl], level_y[lvl][i], m)

        for lvl in range(3):            # connectors between rounds
            for i, (_, _m) in enumerate(halves[side][lvl]):
                pi = i // 2
                if i < len(level_y[lvl]) and pi < len(level_y[lvl + 1]) and pi < len(halves[side][lvl + 1]):
                    conn_fn(x_seq[lvl], level_y[lvl][i], x_seq[lvl + 1], level_y[lvl + 1][pi])

        # SF → Final (simple horizontal line, same y)
        if halves[side][3]:
            sf_x = x_seq[3]
            edge = sf_x + BW if side == "l" else sf_x - BW
            fin_edge = FINAL_X - BW if side == "l" else FINAL_X + BW
            _line(edge, final_y, fin_edge, final_y)

    # ── Final & 3rd-place ─────────────────────────────────────────────────────
    if fin_all:
        _match_box(FINAL_X, final_y, fin_all[0][1])

    if tpo_all:
        tpo_y = final_y - SP * 2.5
        _match_box(FINAL_X, tpo_y, tpo_all[0][1])
        fig.add_annotation(x=FINAL_X, y=tpo_y + TH * 2 + 0.15,
                           text="3rd-place match", showarrow=False,
                           font=dict(size=8, color="#6b7280"), xanchor="center")

    # ── Round labels ──────────────────────────────────────────────────────────
    top_y = r32_y[0] + TH * 2 + 0.4
    for label, x in [("R32", LX[0]), ("R16", LX[1]), ("QF", LX[2]), ("SF", LX[3]),
                     ("Final", FINAL_X),
                     ("SF", RX[3]), ("QF", RX[2]), ("R16", RX[1]), ("R32", RX[0])]:
        fig.add_annotation(x=x, y=top_y, text=label, showarrow=False,
                           font=dict(size=9, color="#6b7280"), xanchor="center", yanchor="bottom")

    # ── Legend (invisible scatter traces) ─────────────────────────────────────
    for colour, name in [("#2563eb", "Predicted winner"), ("#16a34a", "Confirmed result")]:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers",
                                 marker=dict(color=colour, size=10, symbol="square"),
                                 name=name))

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.01, yanchor="bottom",
                    font=dict(size=9)),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 33.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[final_y - SP * 3.8, top_y + 0.6]),
        plot_bgcolor="white", paper_bgcolor="white",
        height=820,
        margin=dict(l=5, r=5, t=40, b=5),
    )
    return fig


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_prob, tab_groups, tab_bracket, tab_sim = st.tabs(
    ["Win Probabilities", "Group Standings", "Knockout Bracket", "Run Simulation"]
)

# Shared constants for probability tab
_ROUND_ORDER = ["winner", "final", "3rd_place", "sf", "qf", "r16", "r32", "group_exit"]
_ROUND_LABELS = {
    "winner":     "🥇 Win tournament",
    "final":      "🥈 Final (runner-up)",
    "3rd_place":  "🥉 3rd-place match",
    "sf":         "Semi-final",
    "qf":         "Quarter-final",
    "r16":        "Round of 16",
    "r32":        "Group-stage qualifier",
    "group_exit": "Group exit",
}
# Fate colors from worst (red) to best (gold)
_FATE_COLORS = {
    "group_exit": "#e05c5c",
    "r32":        "#e07c3c",
    "r16":        "#e0a830",
    "qf":         "#c8d440",
    "sf":         "#6cc44a",
    "3rd_place":  "#4ab88c",
    "final":      "#4a8fd4",
    "winner":     "#9b59b6",
}


# ── Tab 1: Win Probabilities ─────────────────────────────────────────────────
with tab_prob:
    sim_df = _latest_sim_results()

    if sim_df.empty:
        st.info("No simulation results yet — run a simulation in the **Run Simulation** tab.")
    else:
        meta = sim_df.iloc[0]
        st.caption(
            f"Simulation: {int(meta['n_iterations']):,} iterations · "
            f"model: {meta['model_name']} · "
            f"run at {pd.Timestamp(meta['simulated_at']).strftime('%Y-%m-%d %H:%M UTC')}"
        )

        rounds_present = [r for r in _ROUND_ORDER if r in sim_df["round"].unique()]

        # ── View 1: Fate Breakdown (stacked bar, all teams) ──────────────────
        st.subheader("Tournament Fate Breakdown")
        st.caption(
            "Each bar shows the full probability distribution for one team. "
            "Teams are sorted by tournament win probability (top = most likely winner). "
            "Segments are mutually exclusive and sum to 100%."
        )

        # Sort teams by win probability descending (best at top of horizontal bar)
        win_sub = sim_df[sim_df["round"] == "winner"][["team_name", "probability"]]
        sorted_teams = (
            win_sub.sort_values("probability", ascending=True)["team_name"].tolist()
            if not win_sub.empty
            else sim_df["team_name"].unique().tolist()
        )

        import plotly.graph_objects as go

        fate_fig = go.Figure()
        # Add segments from worst to best so legend order is natural
        for rnd in reversed(_ROUND_ORDER):
            if rnd not in sim_df["round"].values:
                continue
            sub = sim_df[sim_df["round"] == rnd].set_index("team_name")
            x_vals = [float(sub.loc[t, "probability"]) if t in sub.index else 0.0
                      for t in sorted_teams]
            fate_fig.add_trace(go.Bar(
                name=_ROUND_LABELS.get(rnd, rnd),
                y=sorted_teams,
                x=x_vals,
                orientation="h",
                marker_color=_FATE_COLORS.get(rnd, "#888"),
                hovertemplate="%{y}: %{x:.1%}<extra>" + _ROUND_LABELS.get(rnd, rnd) + "</extra>",
            ))

        fate_fig.update_layout(
            barmode="stack",
            xaxis=dict(tickformat=".0%", range=[0, 1], title="Probability"),
            yaxis=dict(title="", tickfont=dict(size=11)),
            legend=dict(
                orientation="h",
                yanchor="bottom", y=1.01,
                xanchor="left", x=0,
                traceorder="reversed",
            ),
            height=max(520, len(sorted_teams) * 17),
            margin=dict(l=10, r=20, t=60, b=20),
        )
        st.plotly_chart(fate_fig, use_container_width=True)

        st.divider()

        # ── View 2: Per-round bar chart ───────────────────────────────────────
        st.subheader("Probability by Round")

        selected_round = st.selectbox(
            "Show probability of reaching…",
            rounds_present,
            format_func=lambda r: _ROUND_LABELS.get(r, r),
            index=0,
        )

        round_df = (
            sim_df[sim_df["round"] == selected_round]
            .sort_values("probability", ascending=False)
            .reset_index(drop=True)
        )

        fig = px.bar(
            round_df,
            x="team_name",
            y="probability",
            color="group_id",
            labels={"team_name": "Team", "probability": "Probability", "group_id": "Group"},
            title=_ROUND_LABELS.get(selected_round, selected_round),
            text=round_df["probability"].map(lambda p: f"{p*100:.1f}%"),
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            yaxis_tickformat=".0%",
            showlegend=True,
            height=460,
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ── View 3: Probability heatmap ───────────────────────────────────────
        st.subheader("Probability Heatmap")
        st.caption("Colour intensity shows each team's probability of reaching each stage.")

        pivot = sim_df.pivot_table(
            index="team_name",
            columns="round",
            values="probability",
            aggfunc="first",
        )
        # Order columns best→worst, rows by win probability desc
        heat_cols = [c for c in reversed(_ROUND_ORDER) if c in pivot.columns]
        pivot = pivot[heat_cols]
        pivot = pivot.loc[list(reversed(sorted_teams))]  # winner on top

        heat_fig = px.imshow(
            pivot.values,
            x=[_ROUND_LABELS.get(c, c) for c in heat_cols],
            y=pivot.index.tolist(),
            color_continuous_scale="Purples",
            zmin=0, zmax=pivot.values.max(),
            text_auto=".0%",
            aspect="auto",
        )
        heat_fig.update_layout(
            xaxis=dict(side="top", tickangle=-30),
            coloraxis_showscale=False,
            height=max(520, len(sorted_teams) * 17),
            margin=dict(l=10, r=20, t=80, b=10),
        )
        heat_fig.update_traces(textfont_size=9)
        st.plotly_chart(heat_fig, use_container_width=True)

        # Summary table
        with st.expander("Full probability table (raw numbers)"):
            ordered_cols = ["group_id", "team_name"] + [
                c for c in _ROUND_ORDER if c in pivot.columns and c != "group_exit"
            ]
            full_pivot = sim_df.pivot_table(
                index=["group_id", "team_name"],
                columns="round",
                values="probability",
                aggfunc="first",
            ).reset_index()
            full_pivot = full_pivot[[c for c in ordered_cols if c in full_pivot.columns]]
            st.dataframe(
                full_pivot.rename(columns=_ROUND_LABELS).set_index(["group_id", "team_name"]),
                use_container_width=True,
            )


# ── Tab 2: Group Standings ───────────────────────────────────────────────────
with tab_groups:
    standings = _standings()

    if standings.empty:
        st.info("Tournament not loaded yet.")
    else:
        groups = sorted(standings["group"].unique())
        # Lay out groups 3 per row
        for row_start in range(0, len(groups), 3):
            cols = st.columns(3)
            for col_idx, gid in enumerate(groups[row_start:row_start + 3]):
                g_df = (
                    standings[standings["group"] == gid]
                    [["rank", "team_name", "played", "won", "drawn", "lost", "gf", "ga", "gd", "points"]]
                    .rename(columns={"team_name": "Team", "played": "P", "won": "W",
                                     "drawn": "D", "lost": "L", "points": "Pts"})
                    .set_index("rank")
                )
                cols[col_idx].markdown(f"**Group {gid}**")
                cols[col_idx].dataframe(g_df, use_container_width=True, height=190)


# ── Tab 3: Knockout Bracket ──────────────────────────────────────────────────
with tab_bracket:
    # ── Predicted bracket visual ─────────────────────────────────────────────
    trained_for_bracket = registry.get_all_trained()
    if not trained_for_bracket:
        st.info("No trained models found — run `python -m wcp.models.run` first.")
    else:
        import yaml as _yaml
        _cfg_path = Path(__file__).parent.parent.parent.parent / "config.yaml"
        with open(_cfg_path) as _fh:
            _cfg = _yaml.safe_load(_fh)
        _default_model = _cfg.get("tournament", {}).get("active_model", list(trained_for_bracket.keys())[0])
        _bracket_model = st.selectbox(
            "Model for bracket prediction",
            list(trained_for_bracket.keys()),
            index=list(trained_for_bracket.keys()).index(_default_model)
                  if _default_model in trained_for_bracket else 0,
            key="bracket_model_sel",
        )
        st.caption(
            "Blue boxes = predicted winner of that match. "
            "Green boxes = already-confirmed result. "
            "Percentages show knockout win probability."
        )
        with st.spinner("Building predicted bracket…"):
            _bracket_data = _predicted_bracket(_bracket_model)

        if _bracket_data:
            st.plotly_chart(_draw_bracket_figure(_bracket_data), use_container_width=True)
        else:
            st.info("Bracket data not available — make sure the tournament structure is loaded.")

    st.divider()
    st.subheader("Fixture list")

    ko_rounds = {
        "r32":   "Round of 32",
        "r16":   "Round of 16",
        "qf":    "Quarter-finals",
        "sf":    "Semi-finals",
        "3po":   "3rd-place match",
        "final": "Final",
    }

    for stage, label in ko_rounds.items():
        fx = _fixtures(stage)
        if fx.empty:
            continue

        st.markdown(f"### {label}")
        display = fx[[
            "fixture_id", "home_team", "home_score", "away_score", "away_team", "status"
        ]].copy()

        def _score_str(row):
            if row["status"] == "completed":
                hs = int(row["home_score"]) if pd.notna(row["home_score"]) else "?"
                as_ = int(row["away_score"]) if pd.notna(row["away_score"]) else "?"
                return f"{hs} – {as_}"
            return "vs"

        display["Score"] = display.apply(_score_str, axis=1)
        display = display.rename(columns={
            "fixture_id": "ID",
            "home_team":  "Home",
            "away_team":  "Away",
            "status":     "Status",
        })[["ID", "Home", "Score", "Away", "Status"]]
        display["Home"] = display["Home"].fillna("TBD")
        display["Away"] = display["Away"].fillna("TBD")

        st.dataframe(display.set_index("ID"), use_container_width=True)


# ── Tab 4: Run Simulation ────────────────────────────────────────────────────
with tab_sim:
    st.subheader("Monte Carlo re-simulation")

    if _pending():
        st.warning("⏳ A re-simulation is pending (new result recorded since last run).")

    trained_models = registry.get_all_trained()
    if not trained_models:
        st.error("No trained models found — run `python -m wcp.models.run` first.")
    else:
        import yaml
        from pathlib import Path
        cfg_path = Path(__file__).parent.parent.parent.parent / "config.yaml"
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)

        default_iters   = cfg.get("simulation", {}).get("monte_carlo_iterations", 10000)
        default_workers = cfg.get("simulation", {}).get("process_pool_workers", 4)
        default_model   = cfg.get("tournament", {}).get("active_model", list(trained_models.keys())[0])

        sim_model   = st.selectbox("Model", list(trained_models.keys()),
                                   index=list(trained_models.keys()).index(default_model)
                                   if default_model in trained_models else 0)
        n_iter      = st.number_input("Iterations", min_value=100, max_value=100_000,
                                      value=default_iters, step=1000)
        n_workers   = st.number_input("Workers", min_value=1, max_value=16,
                                      value=default_workers, step=1)

        if st.button("▶ Run simulation", type="primary"):
            model = trained_models[sim_model]
            con = _db.connect()
            try:
                with st.spinner(f"Running {int(n_iter):,} simulations across {int(n_workers)} workers…"):
                    sim_run_id = monte_carlo.run(con, model, int(n_iter), int(n_workers))
                    bracket.set_pending(con, False)
            finally:
                con.close()

            st.success(f"Simulation complete — `sim_run_id`: `{sim_run_id}`")
            st.cache_data.clear()
            st.rerun()
