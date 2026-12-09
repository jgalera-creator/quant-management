
from __future__ import annotations

import pandas as pd

from quantmgmt.signals.base import Signal


class Momentum121(Signal):
    """
    Cross-sectional 12-1 momentum signal.

    Monthly prices are expected.

    At month t, the score is:
        P[t-1] / P[t-12] - 1

        
    The latest month is excluded.

    A higher value indicates stronger historical momentum.
    """

    @property
    def name(self) -> str:
        return "momentum_12_1"

    @property
    def lookback(self) -> int:
        return 13

    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:

        previous_month = prices.shift(1)
        twelve_months_ago = prices.shift(12)

        momentum = (
            previous_month / twelve_months_ago - 1.0
        )

        return momentum.astype(float)
