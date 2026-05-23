"""XGBoost classifier model.

Fits a multiclass XGBoost classifier on the same 9 FEATURE_COLS used by the
Poisson and ordered-logistic baselines, enabling direct apples-to-apples
comparison on the hold-out test set.

expected_score() raises NotImplementedError — XGBoost predicts outcome
probabilities, not goal counts.

Hyperparameters (config.yaml models.xgboost):
    n_estimators      boosting rounds (default 300)
    max_depth         tree depth (default 4)
    learning_rate     step-size shrinkage (default 0.05)
    subsample         row sampling ratio per tree (default 0.8)
    colsample_bytree  feature sampling ratio per tree (default 0.8)
    seed              random seed (default 42)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from sklearn.impute import SimpleImputer

from wcp.models.base import BaseModel

_PROJECT_ROOT = Path(__file__).parent.parent.parent
_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"


def _cfg() -> dict:
    with open(_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


class XGBoostModel(BaseModel):
    name = "xgboost"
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
        p = _cfg().get("models", {}).get("xgboost", {})
        self.hyperparameters = {
            "n_estimators":     int(p.get("n_estimators", 300)),
            "max_depth":        int(p.get("max_depth", 4)),
            "learning_rate":    float(p.get("learning_rate", 0.05)),
            "subsample":        float(p.get("subsample", 0.8)),
            "colsample_bytree": float(p.get("colsample_bytree", 0.8)),
            "seed":             int(p.get("seed", 42)),
        }
        self._clf: xgb.XGBClassifier | None = None
        self._imputer: SimpleImputer | None = None

    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        feats = X[self.required_features].copy()
        self._imputer = SimpleImputer(strategy="mean")
        X_imp = self._imputer.fit_transform(feats)
        self._clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=self.hyperparameters["n_estimators"],
            max_depth=self.hyperparameters["max_depth"],
            learning_rate=self.hyperparameters["learning_rate"],
            subsample=self.hyperparameters["subsample"],
            colsample_bytree=self.hyperparameters["colsample_bytree"],
            random_state=self.hyperparameters["seed"],
            eval_metric="mlogloss",
            verbosity=0,
        )
        self._clf.fit(X_imp, y["outcome"].values)

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        feats = X[self.required_features].copy()
        X_imp = self._imputer.transform(feats)
        proba = self._clf.predict_proba(X_imp)  # (n, 3); columns = [0=home_win, 1=draw, 2=away_win]
        return pd.DataFrame({
            "home_win": proba[:, 0],
            "draw":     proba[:, 1],
            "away_win": proba[:, 2],
        })
