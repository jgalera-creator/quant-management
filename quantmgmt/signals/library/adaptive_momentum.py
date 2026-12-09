from __future__ import annotations

import numpy as np
import pandas as pd

from quantmgmt.signals.base import Signal


class AdaptiveRiskMomentum(Signal):
    """
    Risk-adaptive 12-1 momentum signal.
    Monthly adjusted pries are expected.

    Definition:
        momentum = P[t-1] / P[t-12] - 1

        ratio = annualized_vol_12m /
                max(annualized_vol_3m, epsilon)

        signal = momentum * clip(ratio, 0.5, 2.0)

    Both volatility estimates use monthly returns
    available through month t.

    All parameters are fixed before evaluation.
    """

    def __init__(
        self,
        lower_bound: float = 0.5,
        upper_bound: float = 2.0,
        epsilon: float = 1e-8,
    ):
        if not (
            np.isfinite(lower_bound)
            and np.isfinite(upper_bound)
            and 0 < lower_bound < upper_bound
        ):
            raise ValueError("Invalid multiplier bounds")

        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive")

        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.epsilon = epsilon

    @property
    def name(self) -> str:
        return "adaptive_risk_momentum"

    @property
    def lookback(self) -> int:
        return 13

    def _compute(
        self,
        prices: pd.DataFrame,
    ) -> pd.DataFrame:

        # Momentum excluding the most recent month.
        momentum = (
            prices.shift(1)
            / prices.shift(12)
            - 1.0
        )

        monthly_returns = prices.pct_change(
            fill_method=None
        )

        # Trailing 12 monthly returns.
        vol_12m = (
            monthly_returns
            .rolling(window=12, min_periods=12)
            .std(ddof=1)
            * np.sqrt(12)
        )

        # Trailing 3 monthly returns.
        vol_3m = (
            monthly_returns
            .rolling(window=3, min_periods=3)
            .std(ddof=1)
            * np.sqrt(12)
        )

        denominator = vol_3m.clip(
            lower=self.epsilon
        )

        ratio = vol_12m / denominator

        multiplier = ratio.clip(
            lower=self.lower_bound,
            upper=self.upper_bound,
        )

        signal = momentum * multiplier

        return signal.astype(float)
