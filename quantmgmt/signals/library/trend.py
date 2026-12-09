from __future__ import annotations
import numpy as np
import pandas as pd

from quantmgmt.signals.base import Signal


class TimeSeriesMomentum12M(Signal):
    """
    Classical 12-month time-series momentum signal.

    Input:
        Monthly adjusted prices.

    At month t:
        return_12m = P[t] / P[t-12] - 1

    Scores:
        +1 = positive trend
         0 = zero trend
        -1 = negative trend

    Missing warm-up observations remain NaN.

    The signal uses information through t and must
    be evaluated against returns after t.
    """

    @property
    def name(self) -> str:
        return "time_series_momentum_12m"

    @property
    def lookback(self) -> int:
        return 13

    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:

        trailing_returns = (
            prices / prices.shift(12) - 1.0
        )

        scores = pd.DataFrame(
            np.sign(trailing_returns.to_numpy(dtype=float)),
            index=prices.index,
            columns=prices.columns,
        )

        return scores.astype(float)
