"""BaseModel interface that every model in wcp/models/ must implement."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseModel(ABC):
    """Every model must subclass this and set `name` as a class attribute.

    `required_features` is declared upfront so the registry can validate
    feature availability before training starts.
    """

    name: str
    required_features: list[str]
    hyperparameters: dict

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.DataFrame) -> None:
        """Train the model.

        X: feature DataFrame containing at least `required_features` columns.
        y: target DataFrame with columns home_score, away_score, and
           outcome (0 = home_win, 1 = draw, 2 = away_win).
        """

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return outcome probabilities for each row in X.

        Returns a DataFrame with columns: home_win, draw, away_win.
        Each row sums to 1.0.
        """

    def expected_score(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return expected goals per team for each row in X.

        Returns a DataFrame with columns: home_xg, away_xg.
        Models that do not support scoreline prediction raise NotImplementedError.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support scoreline prediction"
        )
