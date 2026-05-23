"""Monte Carlo tournament simulator.

Simulates the remaining 2026 World Cup matches N times using a trained model's
win/draw/loss probabilities.  Results are stored in the simulation_results table.

Public API
----------
run(con, model, n_iterations, n_workers) -> sim_run_id
    Orchestrate parallel simulation and persist results.  Returns the UUID of
    the new simulation_results batch.
"""

from __future__ import annotations

import concurrent.futures
import logging
import uuid
from datetime import date, datetime, timezone

import duckdb
import numpy as np
import pandas as pd

from wcp.simulator import bracket

log = logging.getLogger(__name__)

_ELO_DEFAULT = 1500.0

# Canonical round labels in elimination order.
# "furthest_round" stored per team per simulation iteration.
_ROUND_SEQ = ["group_exit", "r32", "r16", "qf", "sf", "3rd_place", "final", "winner"]

# Knockout rounds in processing order.
_KO_ORDER = ["r32", "r16", "qf", "sf", "3po", "final"]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run(
    con: duckdb.DuckDBPyConnection,
    model,
    n_iterations: int = 10000,
    n_workers: int = 4,
) -> str:
    """Run N Monte Carlo simulations and store results in simulation_results.

    Returns the sim_run_id (UUID string) of the new result batch.
    """
    sim_run_id = str(uuid.uuid4())

    # Gather all state from the DB in the main process.
    bracket_state = bracket.get_bracket_state(con)
    team_rows = con.execute("SELECT team_id, group_id FROM tournament_teams").fetchall()
    team_ids = [r[0] for r in team_rows]
    group_assignments = {r[0]: r[1] for r in team_rows}

    # Pre-fetch features and batch-predict all team-pair probabilities once.
    as_of = date.today()
    feature_lookup = _build_feature_lookup(con, team_ids, as_of)
    h2h_lookup = _build_h2h_lookup(con, team_ids, as_of)
    proba_lookup = _build_proba_lookup(team_ids, feature_lookup, h2h_lookup, model)

    log.info(
        "Monte Carlo: %d iterations, %d workers, model=%s",
        n_iterations, n_workers, getattr(model, "name", "?"),
    )

    # Distribute iterations across process workers.
    chunks = _partition(n_iterations, n_workers)
    worker_args = [
        (bracket_state, group_assignments, proba_lookup, chunk, seed)
        for seed, chunk in enumerate(chunks)
    ]

    tallies: list[dict[str, dict[str, int]]] = []
    if n_workers <= 1:
        # Sequential path: avoids ProcessPoolExecutor spawn issues on macOS + Streamlit
        # (spawned workers inherit a clean sys.path that lacks the project root).
        for args in worker_args:
            tallies.append(_worker(*args))
    else:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_worker, *args) for args in worker_args]
                for future in concurrent.futures.as_completed(futures):
                    tallies.append(future.result())
        except concurrent.futures.process.BrokenProcessPool:
            log.warning(
                "ProcessPoolExecutor crashed (common on macOS + Streamlit) "
                "— retrying sequentially."
            )
            tallies = []
            for args in worker_args:
                tallies.append(_worker(*args))

    # Merge tallies from all workers.
    merged: dict[str, dict[str, int]] = {}
    for tally in tallies:
        for team_id, round_counts in tally.items():
            if team_id not in merged:
                merged[team_id] = {}
            for rnd, cnt in round_counts.items():
                merged[team_id][rnd] = merged[team_id].get(rnd, 0) + cnt

    _store_results(con, sim_run_id, merged, n_iterations, getattr(model, "name", "unknown"))
    log.info("Monte Carlo complete: sim_run_id=%s", sim_run_id)
    return sim_run_id


# ---------------------------------------------------------------------------
# Worker (runs in a subprocess — no DB access)
# ---------------------------------------------------------------------------

def _worker(
    bracket_state: dict,
    group_assignments: dict[str, str],
    proba_lookup: dict[tuple[str, str], np.ndarray],
    n_iterations: int,
    seed: int,
) -> dict[str, dict[str, int]]:
    """Simulate n_iterations tournaments. Returns {team_id: {round: count}}."""
    rng = np.random.default_rng(seed)
    tally: dict[str, dict[str, int]] = {}

    for _ in range(n_iterations):
        result = _simulate_once(bracket_state, group_assignments, proba_lookup, rng)
        for team_id, rnd in result.items():
            if team_id not in tally:
                tally[team_id] = {}
            tally[team_id][rnd] = tally[team_id].get(rnd, 0) + 1

    return tally


# ---------------------------------------------------------------------------
# Single simulation
# ---------------------------------------------------------------------------

def _simulate_once(
    bracket_state: dict,
    group_assignments: dict[str, str],   # {team_id: group_id}
    proba_lookup: dict[tuple[str, str], np.ndarray],
    rng: np.random.Generator,
) -> dict[str, str]:
    """Simulate one complete tournament. Returns {team_id: furthest_round_label}."""
    fixtures = bracket_state["fixtures"]
    group_fx = [f for f in fixtures if f["stage"] == "group"]

    # --- Stage 1: simulate all group matches ---
    group_results: dict[str, tuple[int, int]] = {}  # {fixture_id: (home_g, away_g)}
    for f in group_fx:
        if f["status"] == "completed":
            group_results[f["fixture_id"]] = (f["home_score"] or 0, f["away_score"] or 0)
        else:
            proba = proba_lookup.get((f["home_team_id"], f["away_team_id"]),
                                     np.array([1/3, 1/3, 1/3]))
            proba = proba / proba.sum()  # guard against floating-point drift
            outcome = int(rng.choice(3, p=proba))
            if outcome == 0:       # home win
                group_results[f["fixture_id"]] = (1, 0)
            elif outcome == 1:     # draw
                group_results[f["fixture_id"]] = (1, 1)
            else:                  # away win
                group_results[f["fixture_id"]] = (0, 1)

    # --- Stage 2: compute group standings ---
    group_teams: dict[str, list[str]] = {}
    for team_id, gid in group_assignments.items():
        group_teams.setdefault(gid, []).append(team_id)

    # stats: {team_id: [pts, gd, gf]}
    group_stats: dict[str, dict[str, list[int]]] = {}
    standings: dict[str, list[str]] = {}

    for gid, teams in group_teams.items():
        stats: dict[str, list[int]] = {t: [0, 0, 0] for t in teams}
        for f in group_fx:
            h, a = f["home_team_id"], f["away_team_id"]
            if h not in stats:
                continue
            hg, ag = group_results[f["fixture_id"]]
            stats[h][2] += hg
            stats[h][1] += hg - ag
            stats[a][2] += ag
            stats[a][1] += ag - hg
            if hg > ag:
                stats[h][0] += 3
            elif hg == ag:
                stats[h][0] += 1
                stats[a][0] += 1
            else:
                stats[a][0] += 3
        group_stats[gid] = stats
        standings[gid] = sorted(teams, key=lambda t: (-stats[t][0], -stats[t][1], -stats[t][2], t))

    # --- Stage 3: build slot_to_team for group positions ---
    slot_to_team: dict[str, str] = {}
    all_thirds: list[tuple[str, list[int]]] = []

    for gid, sorted_teams in standings.items():
        slot_to_team[f"1{gid}"] = sorted_teams[0]
        slot_to_team[f"2{gid}"] = sorted_teams[1]
        third_id = sorted_teams[2]
        all_thirds.append((third_id, group_stats[gid][third_id]))

    # Rank the 12 third-placed teams; best 8 advance.
    all_thirds.sort(key=lambda x: (-x[1][0], -x[1][1], -x[1][2], x[0]))
    for i, (team_id, _) in enumerate(all_thirds[:8]):
        slot_to_team[f"3best_{i + 1}"] = team_id

    # --- Stage 4: initialise round_reached ---
    round_reached: dict[str, str] = {tid: "group_exit" for tid in group_assignments}

    for gid, sorted_teams in standings.items():
        round_reached[sorted_teams[0]] = "r32"
        round_reached[sorted_teams[1]] = "r32"
    for team_id, _ in all_thirds[:8]:
        round_reached[team_id] = "r32"

    # --- Stage 5: simulate knockout rounds in order ---
    ko_fixtures: dict[str, list[dict]] = {r: [] for r in _KO_ORDER}
    for f in fixtures:
        if f["stage"] in ko_fixtures:
            ko_fixtures[f["stage"]].append(f)

    for rnd in _KO_ORDER:
        for f in sorted(ko_fixtures[rnd], key=lambda x: x["fixture_id"]):
            # Resolve team IDs (from DB or simulated slot)
            home_id = f.get("home_team_id") or slot_to_team.get(f.get("home_source") or "")
            away_id = f.get("away_team_id") or slot_to_team.get(f.get("away_source") or "")

            if not home_id or not away_id:
                continue  # cannot resolve; bracket not yet fully determined

            if f["status"] == "completed":
                hs = f.get("home_score") or 0
                as_ = f.get("away_score") or 0
                hp = f.get("home_score_pen")
                ap = f.get("away_score_pen")
                if hs > as_ or (hs == as_ and hp is not None and hp > ap):
                    winner_id, loser_id = home_id, away_id
                else:
                    winner_id, loser_id = away_id, home_id
            else:
                proba = proba_lookup.get((home_id, away_id), np.array([1/3, 1/3, 1/3]))
                # Knockout: distribute draw probability equally.
                p_home = proba[0] + 0.5 * proba[1]
                p_away = proba[2] + 0.5 * proba[1]
                total = p_home + p_away
                if rng.random() < p_home / total:
                    winner_id, loser_id = home_id, away_id
                else:
                    winner_id, loser_id = away_id, home_id

            fid = f["fixture_id"]
            slot_to_team[f"W_{fid}"] = winner_id
            slot_to_team[f"L_{fid}"] = loser_id

            if rnd == "final":
                round_reached[winner_id] = "winner"
                # loser stays at "final" (runner-up)
            elif rnd == "3po":
                round_reached[winner_id] = "3rd_place"
                # loser stays at "sf" (4th place)
            else:
                # Advance winner to next round label.
                next_rnd = _KO_ORDER[_KO_ORDER.index(rnd) + 1]
                # Map "3po" advancement → "sf" label (both SF losers already set).
                label = "sf" if next_rnd == "3po" else next_rnd
                round_reached[winner_id] = label

    return round_reached


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------

def _build_feature_lookup(
    con: duckdb.DuckDBPyConnection,
    team_ids: list[str],
    as_of_date: date,
) -> dict[str, dict[str, float | None]]:
    """Fetch latest ELO, form, days-since, and xG for each WC team."""
    team_set = set(team_ids)

    elo_df = con.execute("""
        SELECT team_id, elo_rating
        FROM (
            SELECT team_id, elo_rating,
                   ROW_NUMBER() OVER (PARTITION BY team_id ORDER BY as_of_date DESC) AS rn
            FROM feature_elo
            WHERE as_of_date <= ?
        ) t
        WHERE rn = 1
    """, [as_of_date]).df()
    elo_map = {row["team_id"]: row["elo_rating"]
               for _, row in elo_df.iterrows() if row["team_id"] in team_set}

    form_df = con.execute("""
        SELECT team_id, points_rate_10, goals_scored_10, goals_conceded_10
        FROM (
            SELECT team_id, points_rate_10, goals_scored_10, goals_conceded_10,
                   ROW_NUMBER() OVER (PARTITION BY team_id ORDER BY as_of_date DESC) AS rn
            FROM feature_form
            WHERE as_of_date <= ?
        ) t
        WHERE rn = 1
    """, [as_of_date]).df()
    form_map = {
        row["team_id"]: {
            "points_rate_10":    row["points_rate_10"],
            "goals_scored_10":   row["goals_scored_10"],
            "goals_conceded_10": row["goals_conceded_10"],
        }
        for _, row in form_df.iterrows() if row["team_id"] in team_set
    }

    days_df = con.execute("""
        SELECT team_id, DATEDIFF('day', MAX(match_date), ?) AS days_since
        FROM (
            SELECT home_team_id AS team_id, match_date FROM silver_matches WHERE match_date < ?
            UNION ALL
            SELECT away_team_id AS team_id, match_date FROM silver_matches WHERE match_date < ?
        ) sub
        GROUP BY team_id
    """, [as_of_date, as_of_date, as_of_date]).df()
    days_map = {row["team_id"]: row["days_since"]
                for _, row in days_df.iterrows() if row["team_id"] in team_set}

    xg_df = con.execute("""
        SELECT team_id, xg_scored_10, xg_conceded_10
        FROM (
            SELECT team_id, xg_scored_10, xg_conceded_10,
                   ROW_NUMBER() OVER (PARTITION BY team_id ORDER BY as_of_date DESC) AS rn
            FROM feature_xg
            WHERE as_of_date <= ?
        ) t
        WHERE rn = 1
    """, [as_of_date]).df()
    xg_map = {
        row["team_id"]: {
            "xg_scored_10":   row["xg_scored_10"],
            "xg_conceded_10": row["xg_conceded_10"],
        }
        for _, row in xg_df.iterrows() if row["team_id"] in team_set
    }

    return {
        tid: {
            "elo":               elo_map.get(tid, _ELO_DEFAULT),
            "points_rate_10":    form_map.get(tid, {}).get("points_rate_10"),
            "goals_scored_10":   form_map.get(tid, {}).get("goals_scored_10"),
            "goals_conceded_10": form_map.get(tid, {}).get("goals_conceded_10"),
            "days_since":        days_map.get(tid),
            "xg_scored_10":      xg_map.get(tid, {}).get("xg_scored_10"),
            "xg_conceded_10":    xg_map.get(tid, {}).get("xg_conceded_10"),
        }
        for tid in team_ids
    }


def _build_h2h_lookup(
    con: duckdb.DuckDBPyConnection,
    team_ids: list[str],
    as_of_date: date,
) -> dict[tuple[str, str], dict[str, float | None]]:
    """Compute H2H stats for all ordered pairs of WC teams from historical matches."""
    team_set = set(team_ids)

    df = con.execute("""
        SELECT home_team_id, away_team_id, home_score, away_score
        FROM silver_matches
        WHERE match_date < ? AND home_score IS NOT NULL AND away_score IS NOT NULL
    """, [as_of_date]).df()

    df = df[df["home_team_id"].isin(team_set) | df["away_team_id"].isin(team_set)]

    # Expand into (perspective_home, perspective_away, win, goals_for, goals_against)
    records = []
    for _, row in df.iterrows():
        h, a, hs, aws = row["home_team_id"], row["away_team_id"], row["home_score"], row["away_score"]
        if h in team_set and a in team_set:
            records.append({"p_home": h, "p_away": a, "win": 1.0 if hs > aws else 0.0, "gf": hs, "ga": aws})
            records.append({"p_home": a, "p_away": h, "win": 1.0 if aws > hs else 0.0, "gf": aws, "ga": hs})

    if not records:
        return {}

    rdf = pd.DataFrame(records)
    agg = rdf.groupby(["p_home", "p_away"]).agg(
        win_rate=("win", "mean"),
        goals_for=("gf", "mean"),
        goals_against=("ga", "mean"),
    ).reset_index()

    return {
        (row["p_home"], row["p_away"]): {
            "win_rate":    row["win_rate"],
            "goals_for":   row["goals_for"],
            "goals_against": row["goals_against"],
        }
        for _, row in agg.iterrows()
    }


def _build_proba_lookup(
    team_ids: list[str],
    feature_lookup: dict[str, dict],
    h2h_lookup: dict[tuple[str, str], dict],
    model,
) -> dict[tuple[str, str], np.ndarray]:
    """Batch-predict outcome probabilities for all ordered team pairs."""
    pairs = [(h, a) for h in team_ids for a in team_ids if h != a]

    rows = []
    for h, a in pairs:
        hf = feature_lookup.get(h, {})
        af = feature_lookup.get(a, {})
        h2h = h2h_lookup.get((h, a), {})
        home_elo = hf.get("elo") or _ELO_DEFAULT
        away_elo = af.get("elo") or _ELO_DEFAULT
        rows.append({
            "home_elo":                home_elo,
            "away_elo":                away_elo,
            "elo_diff":                home_elo - away_elo,
            "home_points_rate_10":     hf.get("points_rate_10"),
            "home_goals_scored_10":    hf.get("goals_scored_10"),
            "home_goals_conceded_10":  hf.get("goals_conceded_10"),
            "away_points_rate_10":     af.get("points_rate_10"),
            "away_goals_scored_10":    af.get("goals_scored_10"),
            "away_goals_conceded_10":  af.get("goals_conceded_10"),
            "h2h_win_rate":            h2h.get("win_rate"),
            "h2h_goals_for":           h2h.get("goals_for"),
            "h2h_goals_against":       h2h.get("goals_against"),
            "home_days_since_last_match": hf.get("days_since"),
            "away_days_since_last_match": af.get("days_since"),
            "neutral_venue":           1.0,  # all WC matches are at neutral sites
            "home_xg_scored_10":       hf.get("xg_scored_10"),
            "home_xg_conceded_10":     hf.get("xg_conceded_10"),
            "away_xg_scored_10":       af.get("xg_scored_10"),
            "away_xg_conceded_10":     af.get("xg_conceded_10"),
        })

    X = pd.DataFrame(rows)
    proba_df = model.predict_proba(X)

    return {
        pairs[i]: np.array([
            proba_df["home_win"].iloc[i],
            proba_df["draw"].iloc[i],
            proba_df["away_win"].iloc[i],
        ])
        for i in range(len(pairs))
    }


# ---------------------------------------------------------------------------
# Storage helper
# ---------------------------------------------------------------------------

def _store_results(
    con: duckdb.DuckDBPyConnection,
    sim_run_id: str,
    merged: dict[str, dict[str, int]],
    n_iterations: int,
    model_name: str,
) -> None:
    now = datetime.now(timezone.utc)
    rows = [
        {
            "sim_run_id":   sim_run_id,
            "team_id":      team_id,
            "round":        rnd,
            "probability":  cnt / n_iterations,
            "n_iterations": n_iterations,
            "model_name":   model_name,
            "simulated_at": now,
        }
        for team_id, round_counts in merged.items()
        for rnd, cnt in round_counts.items()
    ]
    if not rows:
        return
    df = pd.DataFrame(rows)
    con.register("_mc_pending", df)
    con.execute("""
        INSERT INTO simulation_results
        SELECT sim_run_id, team_id, round, probability,
               n_iterations, model_name, simulated_at
        FROM _mc_pending
        ON CONFLICT (sim_run_id, team_id, round) DO NOTHING
    """)
    con.unregister("_mc_pending")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _partition(n_total: int, n_workers: int) -> list[int]:
    """Divide n_total into n_workers roughly equal chunks."""
    base = n_total // n_workers
    rem  = n_total % n_workers
    return [base + (1 if i < rem else 0) for i in range(n_workers)]
