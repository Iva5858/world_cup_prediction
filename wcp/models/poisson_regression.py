"""Poisson regression model.

Fits two independent Poisson GLMs — one for home goals, one for away goals.
Win/draw/loss probabilities are derived by numerically integrating the joint
Poisson distribution over all (h, a) goal pairs up to max_goals.

expected_score() returns the predicted Poisson lambdas directly.

Hyperparameters (all in config.yaml under models.poisson_regression):
    alpha      L2 regularisation for PoissonRegressor (default 1.0)
    max_iter   solver iteration cap (default 1000)
    max_goals  upper bound on goals per team for probability summation (default 10)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wcp.models.base import BaseModel

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


class PoissonRegressionModel(BaseModel):
    name = "poisson_regression"
    required_features = [
        "home_elo", "away_elo", "elo_diff",
        "home_points_rate_10", "home_goals_scored_10", "home_goals_conceded_10",
        "away_points_rate_10", "away_goals_scored_10", "away_goals_conceded_10",
        "h2h_win_rate", "h2h_goals_for", "h2h_goals_against",
        "home_days_since_last_match", "away_days_since_last_match",
        "neutral_venue",
        "home_xg_scored_10", "home_xg_conceded_10",
        "away_xg_scored_10", "away_xg_conceded_10",
    ]

    def __init__(self) -> None:
        p = _cfg().get("models", {}).get("poisson_regression", {})
        self.hyperparameters = {
            "alpha": float(p.get("alpha", 1.0)),
            "max_iter": int(p.get("max_iter", 1000)),
            "max_goals": int(p.get("max_goals", 10)),
        }
        self._home_pipe: Pipeline | None = None
        self._away_pipe: Pipeline | None = None

    def _make_pipe(self) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("model", PoissonRegressor(
                alpha=self.hyperparameters["alpha"],
                max_iter=self.hyperparameters["max_iter"],
            )),
        ])

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        feats = X[self.required_features]
        self._home_pipe = self._make_pipe()
        self._away_pipe = self._make_pipe()
        self._home_pipe.fit(feats, y["home_score"])
        self._away_pipe.fit(feats, y["away_score"])

    def _lambdas(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        feats = X[self.required_features]
        home_lam = np.clip(self._home_pipe.predict(feats), 0.01, None)
        away_lam = np.clip(self._away_pipe.predict(feats), 0.01, None)
        return home_lam, away_lam

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        home_lam, away_lam = self._lambdas(X)
        return _poisson_match_probs(home_lam, away_lam, self.hyperparameters["max_goals"])

    def expected_score(self, X: pd.DataFrame) -> pd.DataFrame:
        home_lam, away_lam = self._lambdas(X)
        return pd.DataFrame({"home_xg": home_lam, "away_xg": away_lam})


def _poisson_match_probs(
    home_lam: np.ndarray,
    away_lam: np.ndarray,
    max_goals: int,
) -> pd.DataFrame:
    """Vectorised home_win / draw / away_win from Poisson rate parameters."""
    goals = np.arange(max_goals + 1)
    # shape (n, max_goals+1)
    home_pmf = stats.poisson.pmf(goals[None, :], home_lam[:, None])
    away_pmf = stats.poisson.pmf(goals[None, :], away_lam[:, None])
    # shape (n, max_goals+1, max_goals+1)
    joint = home_pmf[:, :, None] * away_pmf[:, None, :]

    i_idx, j_idx = np.meshgrid(goals, goals, indexing="ij")
    home_win_p = (joint * (i_idx > j_idx)[None]).sum(axis=(1, 2))
    draw_p     = (joint * (i_idx == j_idx)[None]).sum(axis=(1, 2))
    away_win_p = (joint * (i_idx < j_idx)[None]).sum(axis=(1, 2))

    return pd.DataFrame({"home_win": home_win_p, "draw": draw_p, "away_win": away_win_p})
