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
    ic_decay,
    incremental_ic_profile,
    signal_correlation_matrix,
    quintile_returns,
    signal_turnover,
    apply_turnover_costs
)

from quantmgmt.signals.groups import (
    P4_ASSET_GROUPS,
    validate_asset_groups,
)
from quantmgmt.signals.transforms import neutralize_groups
from quantmgmt.signals.combinations import (
    equal_weight_combination,
    ic_weighted_combination,
)
from quantmgmt.signals.lookahead import compare_reversal_lookahead
from quantmgmt.data.factors import load_fama_french_factors

from quantmgmt.signals.factor_analysis import (
    run_long_short_factor_regressions,
)
from quantmgmt.signals.sample_size import (
    estimate_months_for_positive_t,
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




# --------------------------------------------------
# 12. Cumulative forward IC by horizon
# --------------------------------------------------

print("\n" + "=" * 70)
print("IC DECAY: CUMULATIVE FORWARD RETURNS")
print("=" * 70)

decay_rows = []

for signal in signals:

    scores = signal.compute(monthly_prices)

    scores = scores.loc[EVALUATION_START:]

    research_prices = monthly_prices.loc[scores.index]

    ic_panel_h, summary_h = ic_decay(
        signals=scores,
        prices=research_prices,
        max_horizon=12,
        min_assets=MIN_ASSETS,
    )

    for horizon, row in summary_h.iterrows():
        decay_rows.append({
            "signal": signal.name,
            "horizon": horizon,
            "mean_ic": row["ic_mean"],
            "n_periods": int(row["n_periods"]),
        })

decay_results = pd.DataFrame(decay_rows)

decay_table = decay_results.pivot(
    index="horizon",
    columns="signal",
    values="mean_ic",
)

count_table = decay_results.pivot(
    index="horizon",
    columns="signal",
    values="n_periods",
)

print("\nMEAN RANK IC BY HORIZON")
print(decay_table.round(4).to_string())

print("\nVALID OBSERVATIONS BY HORIZON")
print(count_table.to_string())

print(
    "\nNote: cumulative forward returns overlap "
    "at horizons greater than one month."
)




# --------------------------------------------------
# 13. Incremental IC profile
# --------------------------------------------------

print("\n" + "=" * 70)
print("INCREMENTAL IC: INDIVIDUAL FUTURE MONTHS")
print("=" * 70)

incremental_rows = []

for signal in signals:

    scores = signal.compute(monthly_prices)
    scores = scores.loc[EVALUATION_START:]

    research_prices = monthly_prices.loc[scores.index]

    ic_h, summary_h = incremental_ic_profile(
        signals=scores,
        prices=research_prices,
        max_horizon=12,
        min_assets=MIN_ASSETS,
    )

    for horizon, row in summary_h.iterrows():
        incremental_rows.append({
            "signal": signal.name,
            "horizon": horizon,
            "mean_ic": row["ic_mean"],
            "n_periods": int(row["n_periods"]),
        })

incremental_results = pd.DataFrame(incremental_rows)

incremental_table = incremental_results.pivot(
    index="horizon",
    columns="signal",
    values="mean_ic",
)

print("\nMEAN INCREMENTAL IC BY FUTURE MONTH")
print(incremental_table.round(4).to_string())

print("\nVALID OBSERVATIONS")
print(
    incremental_results.pivot(
        index="horizon",
        columns="signal",
        values="n_periods",
    ).to_string()
)








# --------------------------------------------------
# 14. Cross-sectional signal redundancy
# --------------------------------------------------

print("\n" + "=" * 70)
print("CROSS-SECTIONAL SIGNAL CORRELATIONS")
print("=" * 70)

signal_frames = {}

for signal in signals:
    scores = signal.compute(monthly_prices)

    signal_frames[signal.name] = scores.loc[
        EVALUATION_START:
    ]

correlations, counts = signal_correlation_matrix(
    signal_frames,
    min_assets=MIN_ASSETS,
)

print("\nMEAN MONTHLY SPEARMAN CORRELATION")
print(correlations.round(3).to_string())

print("\nVALID MONTHS PER PAIR")
print(counts.to_string())




# --------------------------------------------------
# 15. Group-demeaned Rank IC diagnostic
# --------------------------------------------------

print("\n" + "=" * 70)
print("GROUP-NEUTRALIZED RANK IC: RESEARCH PERIOD")
print("=" * 70)

validate_asset_groups(
    monthly_prices.columns,
    P4_ASSET_GROUPS,
)

neutralized_rows = []

for signal in signals:

    scores = signal.compute(monthly_prices)
    scores = scores.loc[EVALUATION_START:]

    labels = future_returns.loc[scores.index]

    # Original cross-sectional Rank IC.
    raw_ic = rank_ic(
        scores,
        labels,
        min_assets=MIN_ASSETS,
    )

    # Remove each group's monthly mean
    # from both the predictor and the outcome.
    adjusted_scores = neutralize_groups(
        scores,
        P4_ASSET_GROUPS,
    )

    adjusted_returns = neutralize_groups(
        labels,
        P4_ASSET_GROUPS,
    )

    adjusted_ic = rank_ic(
        adjusted_scores,
        adjusted_returns,
        min_assets=MIN_ASSETS,
    )

    # Compare on exactly the same valid dates.
    paired = pd.concat(
        [
            raw_ic.rename("raw"),
            adjusted_ic.rename("adjusted"),
        ],
        axis=1,
    ).dropna()

    raw_hac = summarize_ic_hac(
        paired["raw"],
        max_lags=3,
    )

    adjusted_hac = summarize_ic_hac(
        paired["adjusted"],
        max_lags=3,
    )

    difference_hac = summarize_ic_hac(
        paired["adjusted"] - paired["raw"],
        max_lags=3,
    )

    neutralized_rows.append({
        "signal": signal.name,
        "raw_ic": raw_hac["ic_mean"],
        "neutral_ic": adjusted_hac["ic_mean"],
        "difference": difference_hac["ic_mean"],
        "t_neutral_hac": adjusted_hac["t_stat_hac"],
        "t_difference_hac": difference_hac["t_stat_hac"],
        "n_common": int(len(paired)),
    })

neutral_table = pd.DataFrame(
    neutralized_rows
).set_index("signal")

print(neutral_table.round(4).to_string())




# --------------------------------------------------
# 16. Equal-weighted quintile returns
# --------------------------------------------------

print("\n" + "=" * 70)
print("QUINTILE PORTFOLIOS: GROSS MONTHLY RETURNS")
print("=" * 70)

quintile_rows = []

for signal in signals:
    scores = signal_frames[signal.name]
    labels = future_returns.loc[scores.index]

    q = quintile_returns(
        signals=scores,
        future_returns=labels,
        min_assets=MIN_ASSETS,
    )

    valid_ls = q["LS"].dropna()

    quintile_rows.append({
        "signal": signal.name,
        "Q1_mean": q["Q1"].mean(),
        "Q5_mean": q["Q5"].mean(),
        "LS_mean": valid_ls.mean(),
        "LS_vol_monthly": valid_ls.std(ddof=1),
        "n_months": len(valid_ls),
    })

quintile_table = pd.DataFrame(
    quintile_rows
).set_index("signal")

print(quintile_table.round(5).to_string())
print("\nReturns are gross, before costs and financing.")
print("LS uses +100% Q5 and -100% Q1.")





# --------------------------------------------------
# 17. Rank persistence and target turnover
# --------------------------------------------------

print("\n" + "=" * 70)
print("SIGNAL PERSISTENCE AND TARGET TURNOVER")
print("=" * 70)

turnover_rows = []

for signal in signals:
    scores = signal_frames[signal.name]

    metrics = signal_turnover(
        signals=scores,
        min_assets=MIN_ASSETS,
    )

    turnover_rows.append({
        "signal": signal.name,
        "mean_rank_autocorr": (
            metrics["rank_autocorr"].mean()
        ),
        "mean_target_turnover": (
            metrics["target_turnover"].mean()
        ),
        "n_rank_months": (
            metrics["rank_autocorr"].notna().sum()
        ),
        "n_turnover_months": (
            metrics["target_turnover"].notna().sum()
        ),
    })

turnover_table = pd.DataFrame(
    turnover_rows
).set_index("signal")

print(turnover_table.round(4).to_string())
print("\nTurnover excludes weight drift and trading costs.")




# --------------------------------------------------
# 18. Transaction-cost sensitivity
# --------------------------------------------------

print("\n" + "=" * 70)
print("LONG-SHORT TRANSACTION COST SENSITIVITY")
print("=" * 70)

cost_rows = []

for signal in signals:
    scores = signal_frames[signal.name]
    labels = future_returns.loc[scores.index]

    q = quintile_returns(
        scores,
        labels,
        min_assets=MIN_ASSETS,
    )

    turnover = signal_turnover(
        scores,
        min_assets=MIN_ASSETS,
    )["target_turnover"]

    for bps in [0, 5, 10, 20]:

        result = apply_turnover_costs(
            gross_returns=q["LS"],
            target_turnover=turnover,
            cost_bps=bps,
        )

        valid = result.dropna(
            subset=["gross", "net"]
        )

        cost_rows.append({
            "signal": signal.name,
            "cost_bps": bps,
            "gross_mean": valid["gross"].mean(),
            "net_mean": valid["net"].mean(),
            "mean_cost": valid["cost"].mean(),
            "n_months": len(valid),
        })

cost_table = pd.DataFrame(cost_rows)

print(
    cost_table.round(6).to_string(index=False)
)

print(
    "\nIllustrative costs on target-weight changes only."
)
print(
    "Excludes weight drift, financing, borrow costs, "
    "execution timing and market impact."
)




# --------------------------------------------------
# 19. Signal combinations
# --------------------------------------------------

print("\n" + "=" * 70)
print("SIGNAL COMBINATIONS: RESEARCH PERIOD")
print("=" * 70)

# signal_frames already contains the five raw signals
# restricted to the research evaluation period.

# Equal-weighted normalized combination.
combined_ew = equal_weight_combination(
    signal_frames
)

# Historical IC-weighted combination.
# ic_panel contains one-month Rank IC observations.
# Each IC at date t is only available after t+1.
combined_ic, historical_weights = (
    ic_weighted_combination(
        panels=signal_frames,
        ic_panel=ic_panel,
        min_history=24,
    )
)

# Reference model.
momentum_scores = signal_frames["momentum_12_1"]

models = {
    "momentum_12_1": momentum_scores,
    "combined_equal_weight": combined_ew,
    "combined_ic_expanding": combined_ic,
}

labels = future_returns.loc[combined_ew.index]

# --------------------------------------------------
# 20. Compare on identical decision dates
# --------------------------------------------------

model_ics = {}

for name, scores in models.items():
    model_ics[name] = rank_ic(
        signals=scores,
        future_returns=labels,
        min_assets=MIN_ASSETS,
    )

ic_comparison = pd.DataFrame(model_ics)

# Common dates: all three models have defined IC.
common_ic = ic_comparison.dropna()

print("\nCOMMON EVALUATION PERIOD")
print("First month:", common_ic.index.min())
print("Last month:", common_ic.index.max())
print("Valid months:", len(common_ic))

summary_rows = []

for name in models:
    ic = common_ic[name]

    basic = summarize_ic(ic)
    robust = summarize_ic_hac(
        ic,
        max_lags=3,
    )

    summary_rows.append({
        "model": name,
        "mean_ic": basic["ic_mean"],
        "icir_annual": basic["icir_annual"],
        "t_hac": robust["t_stat_hac"],
        "positive_fraction": basic["positive_fraction"],
        "n_months": int(basic["n_periods"]),
    })

combined_summary = pd.DataFrame(
    summary_rows
).set_index("model")

print("\nCOMBINED SIGNAL RANK IC")
print(combined_summary.round(5).to_string())


# --------------------------------------------------
# 21. Paired improvement tests
# --------------------------------------------------

print("\nPAIRED IC IMPROVEMENT VS MOMENTUM")

for name in [
    "combined_equal_weight",
    "combined_ic_expanding",
]:
    difference = (
        common_ic[name]
        - common_ic["momentum_12_1"]
    )

    stats = summarize_ic_hac(
        difference,
        max_lags=3,
    )
    print("HAC stats:", stats.to_dict())

    print(
        f"{name}: "
        f"mean_diff={stats['ic_mean']:.5f}, "
        f"t_hac={stats['t_stat_hac']:.4f}"
    )


# --------------------------------------------------
# 22. Inspect historical weights
# --------------------------------------------------

print("\nIC-BASED WEIGHT AVAILABILITY")

valid_weight_rows = historical_weights.dropna(
    how="all"
)

print("First valid date:", valid_weight_rows.index.min())
print("Valid months:", len(valid_weight_rows))

print("\nFINAL RESEARCH WEIGHTS")
print(
    valid_weight_rows.tail(1)
    .T.round(4)
    .to_string()
)


# --------------------------------------------------
# 23. Economic evaluation
# --------------------------------------------------

economic_rows = []

for name, scores in models.items():
    q = quintile_returns(
        signals=scores,
        future_returns=labels,
        min_assets=MIN_ASSETS,
    )

    turnover = signal_turnover(
        scores,
        min_assets=MIN_ASSETS,
    )["target_turnover"]

    # Align to common IC dates.
    gross = q.loc[common_ic.index, "LS"]
    turnover = turnover.loc[common_ic.index]

    for cost_bps in [0, 5, 10]:
        net = apply_turnover_costs(
            gross_returns=gross,
            target_turnover=turnover,
            cost_bps=cost_bps,
        )

        valid = net.dropna(subset=["net"])

        economic_rows.append({
            "model": name,
            "cost_bps": cost_bps,
            "gross_mean": valid["gross"].mean(),
            "net_mean": valid["net"].mean(),
            "turnover_mean": valid["turnover"].mean(),
            "n_months": len(valid),
        })

economic_summary = pd.DataFrame(economic_rows)

print("\nCOMBINED SIGNAL ECONOMIC COMPARISON")
print(
    economic_summary.round(6).to_string(index=False)
)

print(
    "\nGross and net returns are research approximations."
)
print(
    "Execution, weight drift, financing and borrow "
    "costs remain outside this model."
)




# --------------------------------------------------
# 24. Deliberate look-ahead experiment
# --------------------------------------------------

print("\n" + "=" * 70)
print("DELIBERATE LOOK-AHEAD EXPERIMENT")
print("=" * 70)

reversal_scores = signal_frames["reversal_1m"]
labels = future_returns.loc[reversal_scores.index]

experiment = compare_reversal_lookahead(
    reversal_scores,
    labels,
    min_assets=MIN_ASSETS,
)

paired = experiment.dropna()

correct = summarize_ic(paired["correct_ic"])
leaked = summarize_ic(paired["leaked_ic"])

print("Common valid months:", len(paired))
print("Correct mean IC:", round(correct["ic_mean"], 6))
print("Leaked mean IC:", round(leaked["ic_mean"], 6))
print(
    "Absolute IC inflation:",
    round(
        abs(leaked["ic_mean"]) - abs(correct["ic_mean"]),
        6,
    ),
)

print(
    "\nWARNING: leaked signal uses future information."
)
print(
    "These results demonstrate invalid backtesting, "
    "not genuine predictability."
)




# --------------------------------------------------
# 25. Factor attribution: adaptive momentum
# --------------------------------------------------

print("\n" + "=" * 70)
print("ADAPTIVE MOMENTUM: FACTOR REGRESSION")
print("=" * 70)

# Download historical factor returns.
factor_data = load_fama_french_factors(
    start="2010-01-01"
)

# Strictly exclude reserved observations.
factor_data = factor_data.loc[
    factor_data.index < "2023-01-01"
].copy()

# Reference and original proposed strategy.
factor_models = {
    "momentum_12_1": signal_frames[
        "momentum_12_1"
    ],
    "adaptive_risk_momentum": signal_frames[
        "adaptive_risk_momentum"
    ],
}

for model_name, scores in factor_models.items():

    labels = future_returns.loc[scores.index]

    q = quintile_returns(
        signals=scores,
        future_returns=labels,
        min_assets=MIN_ASSETS,
    )

    # The LS series is dated at decision month t.
    # The adapter shifts it to realization month t+1.
    ls_returns = q["LS"].dropna()

    regression_table = run_long_short_factor_regressions(
        decision_date_returns=ls_returns,
        factors=factor_data,
    )

    print(f"\nSIGNAL: {model_name}")

    selected_columns = [
        "alpha_annual",
        "alpha_tstat",
        "adj_r_squared",
        "n_obs",
    ]

    print(
        regression_table[selected_columns]
        .round(5)
        .to_string()
    )

    print("\nFactor exposures:")
    beta_columns = [
        col for col in regression_table.columns
        if col.startswith("beta_")
    ]

    print(
        regression_table[beta_columns]
        .round(4)
        .to_string()
    )

print(
    "\nOLS standard errors; gross research returns."
)
print(
    "Zero-net-investment spread convention; "
    "financing and borrow costs excluded."
)




# --------------------------------------------------
# 26. Exploratory sample-size requirements
# --------------------------------------------------

print("\n" + "=" * 70)
print("SAMPLE SIZE REQUIRED FOR POSITIVE T = 2")
print("=" * 70)

sample_rows = []

for signal in signals:
    scores = signal_frames[signal.name]
    labels = future_returns.loc[scores.index]

    ic = rank_ic(
        scores,
        labels,
        min_assets=MIN_ASSETS,
    )

   
    stats = summarize_ic_hac(
        ic,
        max_lags=3,
    )

    observed_n = int(stats["n_periods"])

    required_n = estimate_months_for_positive_t(
        mean_ic=float(stats["ic_mean"]),
        observed_t=float(stats["t_stat_hac"]),
        observed_months=observed_n,
    )

    sample_rows.append({
        "signal": signal.name,
        "mean_ic": stats["ic_mean"],
        "observed_t_hac": stats["t_stat_hac"],
        "observed_months": observed_n,
        "required_months": required_n,
        "additional_months": required_n - observed_n,
    })


sample_table = pd.DataFrame(
    sample_rows
).set_index("signal")

print(sample_table.round(3).to_string())

print(
    "\nExploratory extrapolation only. "
    "Assumes stable IC and dependence structure."
)
print(
    "Not a formal power calculation or a guarantee "
    "of future statistical significance."
)
