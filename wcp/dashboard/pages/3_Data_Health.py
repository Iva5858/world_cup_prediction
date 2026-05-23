"""Data Health — validation log, feature snapshots, and bronze-layer inspection."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import json
from datetime import date, timedelta

import pandas as pd
import streamlit as st

import wcp.db as _db
import wcp.dev_utils as wu
from wcp.features.store import get_match_features
from wcp.models.training_data import FEATURE_COLS

st.set_page_config(page_title="Data Health", page_icon="🩺", layout="wide")

_db_err = _db.check_available()
if _db_err:
    if "lock" in _db_err.lower() or "conflicting" in _db_err.lower():
        st.warning("Database is locked by a running pipeline. Wait for it to finish, then refresh.", icon="⏳")
    else:
        st.error(f"Cannot connect to database: {_db_err}")
    st.stop()

st.title("🩺 Data Health")
st.caption("Validation log · Feature snapshots · Bronze-layer inspection")

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_val, tab_feat, tab_bronze = st.tabs(["Validation Log", "Feature Snapshot", "Bronze Records"])


# ── Tab 1: Validation Log ───────────────────────────────────────────────────
with tab_val:
    @st.cache_data(ttl=60)
    def _val_log() -> pd.DataFrame:
        return wu.validation_summary()

    df_val = _val_log()

    if df_val.empty:
        st.info("No validation entries found.")
    else:
        # Summary: latest status per (layer, source, check_name)
        latest = (
            df_val.sort_values("ts", ascending=False)
            .drop_duplicates(subset=["layer", "source", "check_name"])
            .reset_index(drop=True)
        )

        # Status badges
        n_pass = (latest["status"] == "pass").sum()
        n_fail = (latest["status"] == "fail").sum()
        n_warn = (latest["status"] == "warn").sum()

        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Passing", int(n_pass))
        c2.metric("❌ Failing", int(n_fail))
        c3.metric("⚠ Warnings", int(n_warn))

        st.divider()

        # Filter controls
        layers  = ["All"] + sorted(latest["layer"].unique().tolist())
        statuses = ["All"] + sorted(latest["status"].unique().tolist())

        fc1, fc2 = st.columns(2)
        sel_layer  = fc1.selectbox("Layer",  layers)
        sel_status = fc2.selectbox("Status", statuses)

        filtered = latest.copy()
        if sel_layer  != "All": filtered = filtered[filtered["layer"]  == sel_layer]
        if sel_status != "All": filtered = filtered[filtered["status"] == sel_status]

        def _colour_status(val: str) -> str:
            return {
                "pass": "background-color: #d4edda; color: #155724",
                "fail": "background-color: #f8d7da; color: #721c24",
                "warn": "background-color: #fff3cd; color: #856404",
            }.get(val, "")

        styled = filtered[["layer", "source", "check_name", "status", "details", "ts"]].style.applymap(
            _colour_status, subset=["status"]
        )
        st.dataframe(styled, use_container_width=True)


# ── Tab 2: Feature Snapshot ─────────────────────────────────────────────────
with tab_feat:
    st.markdown(
        "Select any team pair and date to see exactly which feature values the model "
        "would receive — and trace them back to their source data."
    )

    @st.cache_data(ttl=3600)
    def _tournament_teams_list() -> list[str]:
        con = _db.connect(read_only=True)
        try:
            rows = con.execute("SELECT team_name FROM tournament_teams ORDER BY team_name").fetchall()
        finally:
            con.close()
        return [r[0] for r in rows]

    @st.cache_data(ttl=3600)
    def _team_id_map() -> dict[str, str]:
        con = _db.connect(read_only=True)
        try:
            rows = con.execute("SELECT team_name, team_id FROM tournament_teams").fetchall()
        finally:
            con.close()
        return {name: tid for name, tid in rows}

    t_names = _tournament_teams_list()
    tid_map = _team_id_map()

    fc1, fc2, fc3 = st.columns(3)
    snap_home = fc1.selectbox("Home team", t_names, key="snap_home")
    snap_away = fc2.selectbox("Away team",
                              [t for t in t_names if t != snap_home],
                              key="snap_away")
    snap_date = fc3.date_input("As of date", value=date.today(),
                               max_value=date.today(), key="snap_date")

    if st.button("Load feature snapshot"):
        home_id = tid_map[snap_home]
        away_id = tid_map[snap_away]

        con = _db.connect(read_only=True)
        try:
            feats = get_match_features(home_id, away_id, snap_date, con)

            # Also fetch the raw ELO and form rows that produced these values
            elo_home = con.execute("""
                SELECT as_of_date, elo_rating FROM feature_elo
                WHERE team_id = ? AND as_of_date < ?
                ORDER BY as_of_date DESC LIMIT 5
            """, [home_id, snap_date]).df()

            elo_away = con.execute("""
                SELECT as_of_date, elo_rating FROM feature_elo
                WHERE team_id = ? AND as_of_date < ?
                ORDER BY as_of_date DESC LIMIT 5
            """, [away_id, snap_date]).df()

            form_home = con.execute("""
                SELECT as_of_date, points_rate_10, goals_scored_10, goals_conceded_10
                FROM feature_form
                WHERE team_id = ? AND as_of_date < ?
                ORDER BY as_of_date DESC LIMIT 5
            """, [home_id, snap_date]).df()

            form_away = con.execute("""
                SELECT as_of_date, points_rate_10, goals_scored_10, goals_conceded_10
                FROM feature_form
                WHERE team_id = ? AND as_of_date < ?
                ORDER BY as_of_date DESC LIMIT 5
            """, [away_id, snap_date]).df()
        finally:
            con.close()

        st.subheader(f"Features: {snap_home} vs {snap_away} (as of {snap_date})")
        feat_table = pd.DataFrame([
            {"Feature": k, "Value": round(v, 4) if isinstance(v, float) else (v or "N/A")}
            for k, v in feats.items()
        ]).set_index("Feature")
        st.dataframe(feat_table, use_container_width=True)

        st.divider()
        st.subheader("Source rows")

        src1, src2 = st.columns(2)
        with src1:
            st.markdown(f"**{snap_home} — ELO history**")
            st.dataframe(elo_home, use_container_width=True)
            st.markdown(f"**{snap_home} — Form history**")
            st.dataframe(form_home, use_container_width=True)
        with src2:
            st.markdown(f"**{snap_away} — ELO history**")
            st.dataframe(elo_away, use_container_width=True)
            st.markdown(f"**{snap_away} — Form history**")
            st.dataframe(form_away, use_container_width=True)


# ── Tab 3: Bronze Records ───────────────────────────────────────────────────
with tab_bronze:
    bronze_root = _PROJECT_ROOT / "data" / "bronze"

    @st.cache_data(ttl=60)
    def _bronze_sources() -> dict[str, list[Path]]:
        sources: dict[str, list[Path]] = {}
        if not bronze_root.exists():
            return sources
        for source_dir in sorted(bronze_root.iterdir()):
            if source_dir.is_dir():
                files = sorted(source_dir.glob("*.json"), reverse=True)
                if files:
                    sources[source_dir.name] = files
        return sources

    sources = _bronze_sources()

    if not sources:
        st.info("No bronze files found.")
    else:
        source_name = st.selectbox("Source", list(sources.keys()))
        files = sources[source_name]

        st.caption(f"{len(files)} file(s) in bronze/{source_name}/")

        # Show the 20 most recent file names
        file_names = [f.name for f in files[:20]]
        selected_file_name = st.selectbox("File (most recent first)", file_names)
        selected_file = next(f for f in files if f.name == selected_file_name)

        if st.button("Load file"):
            raw = json.loads(selected_file.read_text())
            st.caption(f"Path: `{selected_file.relative_to(_PROJECT_ROOT)}`")

            # Show top-level keys / metadata
            if isinstance(raw, dict):
                top_keys = list(raw.keys())
                st.json({k: raw[k] for k in top_keys[:5]}, expanded=False)

                # If there's a 'data' or 'response' key that's a list, show as table
                for list_key in ("response", "data", "results", "matches"):
                    if list_key in raw and isinstance(raw[list_key], list) and raw[list_key]:
                        st.subheader(f"`{list_key}` ({len(raw[list_key])} records)")
                        try:
                            st.dataframe(pd.json_normalize(raw[list_key]).head(50),
                                         use_container_width=True)
                        except Exception:
                            st.json(raw[list_key][:5])
                        break
            else:
                st.json(raw[:5] if isinstance(raw, list) else raw)

        # Also show ingestion log summary for this source
        @st.cache_data(ttl=60)
        def _ingestion_log(src: str) -> pd.DataFrame:
            con = _db.connect(read_only=True)
            try:
                return con.execute("""
                    SELECT ingestion_id, source_id, ingestion_ts, status, raw_path
                    FROM bronze_ingestion_log
                    WHERE source = ?
                    ORDER BY ingestion_ts DESC
                    LIMIT 50
                """, [src]).df()
            finally:
                con.close()

        log_df = _ingestion_log(source_name)
        if not log_df.empty:
            st.divider()
            st.subheader("Ingestion log")
            st.dataframe(log_df, use_container_width=True)
