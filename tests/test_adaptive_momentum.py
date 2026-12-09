import numpy as np
import pandas as pd
import pytest
from quantmgmt.signals.library.adaptive_momentum import (
    AdaptiveRiskMomentum,
)


@pytest.fixture
def monthly_prices():

    dates = pd.date_range(
        "2020-01-31",
        periods=24,
        freq="ME",
    )

    returns_spy = np.array(
        [0.04, -0.01, 0.03, 0.02] * 6
    )

    returns_gld = np.array(
        [0.015, 0.005, -0.003, 0.01] * 6
    )

    def build_prices(returns):
        return 100 * np.cumprod(
            np.concatenate([
                [1.0],
                1.0 + returns[:23],
            ])
        )

    return pd.DataFrame(
        {
            "SPY": build_prices(returns_spy),
            "GLD": build_prices(returns_gld),
        },
        index=dates,
    )


def test_name_and_lookback():
    signal = AdaptiveRiskMomentum()

    assert signal.name == "adaptive_risk_momentum"
    assert signal.lookback == 13


def test_first_twelve_scores_are_nan(monthly_prices):
    result = AdaptiveRiskMomentum().compute(
        monthly_prices
    )

    assert result.iloc[:12].isna().all().all()
    assert result.iloc[12].notna().all()


def test_formula(monthly_prices):
    result = AdaptiveRiskMomentum().compute(
        monthly_prices
    )

    prices = monthly_prices["SPY"]

    momentum = prices.iloc[11] / prices.iloc[0] - 1

    returns = prices.pct_change(fill_method=None)

    vol_12 = (
        returns.iloc[1:13].std(ddof=1)
        * np.sqrt(12)
    )

    vol_3 = (
        returns.iloc[10:13].std(ddof=1)
        * np.sqrt(12)
    )

    multiplier = np.clip(
        vol_12 / max(vol_3, 1e-8),
        0.5,
        2.0,
    )

    assert result.iloc[12]["SPY"] == pytest.approx(
        momentum * multiplier
    )


def test_parameters_are_fixed():
    signal = AdaptiveRiskMomentum(
        lower_bound=0.5,
        upper_bound=2.0,
    )

    assert signal.lower_bound == 0.5
    assert signal.upper_bound == 2.0


def test_reject_invalid_bounds():
    with pytest.raises(ValueError):
        AdaptiveRiskMomentum(
            lower_bound=2.0,
            upper_bound=0.5,
        )


def test_reject_invalid_epsilon():
    with pytest.raises(ValueError):
        AdaptiveRiskMomentum(epsilon=0)


def test_no_lookahead(monthly_prices):
    signal = AdaptiveRiskMomentum()

    full = signal.compute(monthly_prices)

    for cutoff in range(13, len(monthly_prices) + 1):
        partial = signal.compute(
            monthly_prices.iloc[:cutoff]
        )

        pd.testing.assert_frame_equal(
            partial,
            full.iloc[:cutoff],
            check_freq=False,
        )


def test_future_prices_do_not_change_past(
    monthly_prices,
):
    modified = monthly_prices.copy()

    modified.iloc[-1, 0] *= 100

    signal = AdaptiveRiskMomentum()

    original = signal.compute(monthly_prices)
    altered = signal.compute(modified)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        altered.iloc[:-1],
        check_freq=False,
    )


def test_input_not_modified(monthly_prices):
    original = monthly_prices.copy(deep=True)

    AdaptiveRiskMomentum().compute(monthly_prices)

    pd.testing.assert_frame_equal(
        monthly_prices,
        original,
    )


def test_zero_volatility_does_not_create_inf():
    dates = pd.date_range(
        "2020-01-31",
        periods=18,
        freq="ME",
    )

    prices = pd.DataFrame(
        {"SPY": [100.0] * 18},
        index=dates,
    )

    result = AdaptiveRiskMomentum().compute(prices)

    values = result.to_numpy(dtype=float)

    assert not np.isinf(values).any()

    assert result.iloc[12]["SPY"] == pytest.approx(0.0)



def test_multiplier_respects_bounds(monthly_prices):
    signal = AdaptiveRiskMomentum()

    result = signal.compute(monthly_prices)

    momentum = (
        monthly_prices.shift(1)
        / monthly_prices.shift(12)
        - 1.0
    )

    # Only observations with valid, nonzero momentum
    # and a computed adaptive signal are eligible.
    valid = (
        momentum.notna()
        & result.notna()
        & (momentum.abs() > 1e-12)
    )

    multipliers = (
        result.where(valid) / momentum.where(valid)
    ).to_numpy(dtype=float)

    multipliers = multipliers[np.isfinite(multipliers)]

    assert multipliers.size > 0
    assert np.all(multipliers >= 0.5 - 1e-10)
    assert np.all(multipliers <= 2.0 + 1e-10)

