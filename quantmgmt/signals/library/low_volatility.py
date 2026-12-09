from __future__ import annotations
import numpy as np
import pandas as pd

from quantmgmt.signals.base import Signal




class LowVolatility12M(Signal):
    """
    Cros-sectional low-volatility signal.

    Input:
        Monthly adjusted prices.

    Signal:
        Negative annualized historical volatility
        of the previous 12 monthly returns.

    Higher scores correspond to lower volatility.

    A score at t uses prices through t,
    never prices after t.
    """

    @property
    def name(self) -> str:
        return "low_volatility_12m"

    @property
    def lookback(self) -> int:
        return 13

    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:

        monthly_returns = prices.pct_change(
            fill_method=None
        )

        realized_volatility = (
            monthly_returns
            .rolling(
                window=12,
                min_periods=12,
            )
            .std(ddof=1)
            * np.sqrt(12)
        )

        signal = -realized_volatility

        return signal.astype(float)
