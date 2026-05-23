"""Ordered logistic regression model.

Treats win/draw/loss as an ordinal outcome on a latent home-team performance
axis: 0 = home_win (strongest home result), 1 = draw, 2 = away_win.

Uses statsmodels OrderedModel with logistic link.  A sklearn Pipeline handles
mean imputation and standardisation before the statsmodels fit, since
OrderedModel does not accept NaN inputs.

expected_score() is not supported — raises NotImplementedError (inherited
from BaseModel) because ordered logistic does not model goal counts.

Hyperparameters (config.yaml models.ordered_logistic):
    distr    link function: "logit" or "probit" (default "logit")
    method   statsmodels optimiser: "bfgs", "newton", etc. (default "bfgs")
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

from wcp.models.base import BaseModel


class OrderedLogisticModel(BaseModel):
    name = "ordered_logistic"
    # elo_diff excluded: it is a linear combination of home_elo + away_elo, causing
    # Hessian singularity in the ordered logistic fit.  Tree models include it.
    required_features = [
        "home_elo", "away_elo",
        "home_points_rate_10", "home_goals_scored_10", "home_goals_conceded_10",
        "away_points_rate_10", "away_goals_scored_10", "away_goals_conceded_10",
        "h2h_win_rate", "h2h_goals_for", "h2h_goals_against",
        "home_days_since_last_match", "away_days_since_last_match",
        "neutral_venue",
        "home_xg_scored_10", "home_xg_conceded_10",
        "away_xg_scored_10", "away_xg_conceded_10",
    ]
    hyperparameters = {"distr": "logit", "method": "bfgs"}

    def __init__(self) -> None:
        self._preprocessor: Pipeline | None = None
        self._result = None

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        feats = X[self.required_features]
        self._preprocessor = Pipeline([
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ])
        X_pre = self._preprocessor.fit_transform(feats)
        model = OrderedModel(
            y["outcome"].astype(int),
            X_pre,
            distr=self.hyperparameters["distr"],
        )
        # HessianInversionWarning fires when features are collinear (e.g. elo_diff
        # is a linear combination of home_elo + away_elo). SEs are unavailable but
        # predicted probabilities remain valid. Suppressed per DEBT.md note.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Inverting hessian failed",
                                    category=UserWarning)
            self._result = model.fit(
                method=self.hyperparameters["method"],
                disp=False,
            )

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        feats = X[self.required_features]
        X_pre = self._preprocessor.transform(feats)
        # proba shape (n, 3); columns correspond to sorted categories [0, 1, 2]
        proba = self._result.predict(X_pre)
        return pd.DataFrame({
            "home_win": proba[:, 0],
            "draw":     proba[:, 1],
            "away_win": proba[:, 2],
        })
