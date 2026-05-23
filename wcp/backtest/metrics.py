"""Metric computation for backtest predictions.

All functions operate on a DataFrame of predictions with at least:
    p_home_win, p_draw, p_away_win  — predicted probabilities
    actual_outcome                   — 0=home_win 1=draw 2=away_win
    model_name, match_id, train_cutoff

Use `deduplicate()` before computing summary metrics to get one prediction
per match (the one from the most recently trained model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one prediction per (model_name, match_id) — latest train_cutoff wins."""
    return (
        df.sort_values("train_cutoff")
          .groupby(["model_name", "match_id"], sort=False)
          .last()
          .reset_index()
    )


def log_loss(df: pd.DataFrame) -> float:
    """Multi-class log-loss on the three-outcome distribution."""
    proba = np.clip(
        df[["p_home_win", "p_draw", "p_away_win"]].values, 1e-7, 1.0
    )
    proba /= proba.sum(axis=1, keepdims=True)
    labels = df["actual_outcome"].values
    n = len(labels)
    picked = proba[np.arange(n), labels]
    return float(-np.log(picked).mean())


def brier_score(df: pd.DataFrame) -> float:
    """Mean Brier score across all three outcome classes."""
    labels = df["actual_outcome"].values
    proba = df[["p_home_win", "p_draw", "p_away_win"]].values
    scores = []
    for k in range(3):
        indicator = (labels == k).astype(float)
        scores.append(((proba[:, k] - indicator) ** 2).mean())
    return float(np.mean(scores))


def accuracy(df: pd.DataFrame) -> float:
    """Fraction of correctly predicted outcomes (argmax of probabilities)."""
    preds = df[["p_home_win", "p_draw", "p_away_win"]].values.argmax(axis=1)
    return float((preds == df["actual_outcome"].values).mean())


def compute_all(df: pd.DataFrame) -> dict[str, float]:
    """Return all metrics for a deduplicated predictions DataFrame."""
    return {
        "log_loss":    round(log_loss(df), 6),
        "brier_score": round(brier_score(df), 6),
        "accuracy":    round(accuracy(df), 6),
        "n":           len(df),
    }


def per_model_summary(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return metrics broken out by model name (after deduplication)."""
    dedup = deduplicate(df)
    result: dict[str, dict] = {}
    for model_name, grp in dedup.groupby("model_name"):
        result[str(model_name)] = compute_all(grp)
    return result
