from __future__ import annotations
import pandas as pd
from quantmgmt.signals.base import Signal




class Reversal1M(Signal):
    """
    Cross-sectional one-month reversal signal.

    Monthly adjusted prices are expected.

    At month t:
        signal[t] = -(P[t] / P[t-1] - 1)

    Higher values indicate stronger expected reversal.

    The signal is known after the closing price at t
    becomes available and may only be evaluated
    against returns occurring subsequently.
    """

    @property
    def name(self) -> str:
        return "reversal_1m"

    @property
    def lookback(self) -> int:
        return 2

    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:

        monthly_returns = prices.pct_change(
            fill_method=None
        )

        return (-monthly_returns).astype(float)
