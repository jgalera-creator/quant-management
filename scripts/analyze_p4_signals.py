from __future__ import annotations

import numpy as np
import pandas as pd

from quantmgmt.data.cache import MarketDataCache
from quantmgmt.data.sources.yahoo import YahooPriceSource
from quantmgmt.data.sources.base import PriceField
from quantmgmt.data.universe import P4_UNIVERSE
from quantmgmt.data.availability import forward_returns

from quantmgmt.signals.library.momentum import Momentum121
from quantmgmt.signals.library.reversal import Reversal1M
from quantmgmt.signals.library.low_volatility import LowVolatility12M
from quantmgmt.signals.library.trend import TimeSeriesMomentum12M
from quantmgmt.signals.library.adaptive_momentum import AdaptiveRiskMomentum

from quantmgmt.signals.evaluation import (
    rank_ic,
    summarize_ic,
    summarize_ic_hac,
)


# --------------------------------------------------
# 1. Fixed research configuration
# ------------------------------------------------
START_DATE = "2008-01-01"
RESEARCH_END_EXCLUSIVE = "2023-01-01"

EVALUATION_START = "2010-01-01"
MIN_ASSETS = 20

TICKERS = list(P4_UNIVERSE.tickers)


# --------------------------------------------------
# 2.Download or retrieve historical data
# --------------------------------------------------

source = YahooPriceSource()

cache = MarketDataCache(
    cache_dir="data/cache/p4"
)

print("Loading historical prices...")

daily_prices = cache.get_prices(
    source=source,
    tickers=TICKERS,
    start=START_DATE,
    end=RESEARCH_END_EXCLUSIVE,
    field=PriceField.ADJUSTED_CLOSE,
)

assert daily_prices.columns.tolist() == TICKERS
assert not daily_prices.empty

print("Daily observations:", len(daily_prices))
print("Assets:", daily_prices.shape[1])




# -------------------------------------------------
# 3. Monthly price
# --------------------------------------------------

# Last available trading observation of each month.
monthly_prices = daily_prices.resample("ME").last()

# No forward filling across missing months.
# Resample.last() returns NaN for empty months.
assert monthly_prices.index.is_monotonic_increasing

print("Monthly observations:", len(monthly_prices))
print(
    "Monthly period:",
    monthly_prices.index.min().date(),
    "to",
    monthly_prices.index.max().date(),
)

print(
    "Missing monthly prices:",
    int(monthly_prices.isna().sum().sum()),
)


# --------------------------------------------------
#  4. Future monthly returns
# --------------------------------------------------

# Label at month t = return from t to t+1.
# These labels are NEVER passed into Signal.compute().
future_returns = forward_returns(
    monthly_prices,
    horizon=1,
)


# --------------------------------------------------
# 5. Signal definitions
# --------------------------------------------------

signals = [
    Momentum121(),
    Reversal1M(),
    LowVolatility12M(),
    TimeSeriesMomentum12M(),
    AdaptiveRiskMomentum(),
]


# --------------------------------------------------
# 6. Compute signals and Rank IC
# --------------------------------------------------

summary_rows = []
ic_series = {}

print("\nEvaluating signals...")

for signal in signals:

    print(f"\nSignal: {signal.name}")

    scores = signal.compute(monthly_prices)

    # Align to the research period.
    # The last month has no future return in this dataset.
    scores = scores.loc[EVALUATION_START:]

    labels = future_returns.loc[scores.index]

    ic = rank_ic(
        signals=scores,
        future_returns=labels,
        min_assets=MIN_ASSETS,
    )

    summary = summarize_ic(
        ic,
        periods_per_year=12,
    )


    summary_rows.append({
        "signal": signal.name,
        **summary.to_dict(),
    })

    ic_series[signal.name] = ic

    print(
        "Mean IC:",
        round(summary["ic_mean"], 4),
    )

    print(
        "Annual ICIR:",
        round(summary["icir_annual"], 4),
    )

    print(
        "Naive t-stat:",
        round(summary["t_stat_naive"], 4),
    )

    print(
        "Valid months:",
        int(summary["n_periods"]),
    )


# --------------------------------------------------
# 7. Summary table
# --------------------------------------------------
summary_table = pd.DataFrame(
    summary_rows
).set_index("signal")

print("\n" + "=" * 70)
print("SIGNAL RESEARCH SUMMARY: 2010–2022")
print("=" * 70)

print(
    summary_table.round(4).to_string()
)




# --------------------------------------------------
# 8. Signal IC correlation matrix
# --------------------------------------------------

ic_panel = pd.DataFrame(ic_series)

print("\n" + "=" * 70)
print("CORRELATION BETWEEN IC SERIES")
print("=" * 70)

print(
    ic_panel.corr(min_periods=24)
    .round(3)
    .to_string()
)


# --------------------------------------------------
# 9. Basic consistency checks
# --------------------------------------------------

assert len(TICKERS) == 33

assert monthly_prices.index.max() < pd.Timestamp(
    RESEARCH_END_EXCLUSIVE
)

assert (
    ic_panel.dropna(how="all")
    .index.min()
    >= pd.Timestamp(EVALUATION_START)
)

for column in ic_panel.columns:
    valid_ic = ic_panel[column].dropna()

    assert np.isfinite(valid_ic).all()

    assert (
        valid_ic.abs() <= 1 + 1e-10
    ).all()

print("\nResearch evaluation completed.")
print("Reserved 2023–2026 period has not been evaluated.")




# --------------------------------------------------
# 10. HAC significance
# --------------------------------------------------

print("\n" + "=" * 70)
print("HAC SIGNIFICANCE: NEWey-WEST, 3 LAGS")
print("=" * 70)

hac_rows = []

for signal_name in ic_panel.columns:
    summary = summarize_ic_hac(
        ic_panel[signal_name],
        max_lags=3,
    )

    hac_rows.append({
        "signal": signal_name,
        "mean_ic": summary["ic_mean"],
        "hac_se": summary["hac_se"],
        "t_hac": summary["t_stat_hac"],
        "n": int(summary["n_periods"]),
    })

hac_table = pd.DataFrame(
    hac_rows
).set_index("signal")

print(hac_table.round(4).to_string())


# --------------------------------------------------
# 11. Paired momentum comparison
# --------------------------------------------------

print("\n" + "=" * 70)
print("ADAPTIVE MINUS CONVENTIONAL MOMENTUM")
print("=" * 70)

paired = ic_panel[
    ["momentum_12_1", "adaptive_risk_momentum"]
].dropna()

difference = (
    paired["adaptive_risk_momentum"]
    - paired["momentum_12_1"]
)

comparison = summarize_ic_hac(
    difference,
    max_lags=3,
)

print(comparison.round(6).to_string())
