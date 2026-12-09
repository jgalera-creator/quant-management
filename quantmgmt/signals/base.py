
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class SignalError(ValueError):
    """Invalid signal input or output."""


def validate_signal_frame(
    frame: pd.DataFrame,
    *,
    allow_nan: bool = True,
    require_positive: bool = False,
) -> None:
    """
    Validate a dates x assets numerical matrix.

    Input prices can require positivity.
    Signal scores may be negative or NaN.
    """

    if not isinstance(frame, pd.DataFrame):
        raise SignalError("Expected a DataFrame")

    if frame.empty or len(frame.columns) == 0:
        raise SignalError("DataFrame cannot be empty")

    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SignalError("Index must be a DatetimeIndex")

    if frame.index.tz is not None:
        raise SignalError("Index must be timezone-naive")

    if frame.index.has_duplicates:
        raise SignalError("Duplicate observation dates")

    if not frame.index.is_monotonic_increasing:
        raise SignalError("Dates must be sorted")

    if frame.columns.has_duplicates:
        raise SignalError("Duplicate asset columns")

    if not all(
        isinstance(asset, str) and asset
        for asset in frame.columns
    ):
        raise SignalError("Asset names must be nonempty strings")

    for asset in frame.columns:

        series = frame[asset]

        if not pd.api.types.is_numeric_dtype(series):
            raise SignalError(
                f"Non-numeric values for {asset}"
            )

        values = series.to_numpy(dtype=float)

        if np.isinf(values).any():
            raise SignalError(
                f"Infinite values for {asset}"
            )

        if not allow_nan and np.isnan(values).any():
            raise SignalError(
                f"Missing values for {asset}"
            )

        if require_positive and np.any(
            values[~np.isnan(values)] <= 0
        ):
            raise SignalError(
                f"Non-positive prices for {asset}"
            )


class Signal(ABC):
    """
    Abstract interface for predictive signals.

    Convention
    ----------
    - Input: historical adjusted price matrix.
    - Output: numerical scores, dates x assets.
    - Higher score means higher expected future return.
    - Missing warm-up observations are represented by NaN.
    - _compute must not use future observations.
    - Scores are indexed by their observation date,
      not by the date of the future return.

    The base class validates structure, but temporal
    causality must also be verified by dedicated tests.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique signal name."""

    @property
    @abstractmethod
    def lookback(self) -> int:
        """Minimum historical observations required."""

    @abstractmethod
    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """Calculate raw signal scores."""

    def compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:
        """Validate input, calculate scores and validate output."""

        validate_signal_frame(
            prices,
            allow_nan=True,
            require_positive=True,
        )

        if self.lookback < 1:
            raise SignalError(
                "lookback must be positive"
            )

        result = self._compute(prices.copy())

        validate_signal_frame(
            result,
            allow_nan=True,
            require_positive=False,
        )

        if not result.index.equals(prices.index):
            raise SignalError(
                "Signal dates must match input dates"
            )

        if not result.columns.equals(prices.columns):
            raise SignalError(
                "Signal assets must match input assets"
            )

        return result
