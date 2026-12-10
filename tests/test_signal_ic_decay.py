import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import ic_decay


@pytest.fixture
def example_data():
    dates = pd.date_range(
        "2020-01-31",
        periods=24,
        freq="ME",
    )

    assets = ["A", "B", "C", "D", "E"]

    # Different constant growth rates.
    rates = np.array([0.01, 0.02, 0.03, 0.04, 0.05])

    prices = pd.DataFrame(
        {
            asset: 100.0 * (1.0 + rate) ** np.arange(24)
            for asset, rate in zip(assets, rates)
        },
        index=dates,
    )

    signals = pd.DataFrame(
        np.tile(np.arange(1, 6), (24, 1)),
        index=dates,
        columns=assets,
        dtype=float,
    )

    return signals, prices


def test_output_horizons(example_data):
    signals, prices = example_data

    ic, summary = ic_decay(
        signals,
        prices,
        max_horizon=12,
        min_assets=5,
    )

    assert ic.shape == (24, 12)
    assert list(ic.columns) == list(range(1, 13))
    assert list(summary.index) == list(range(1, 13))


def test_perfect_positive_rank_for_all_horizons(example_data):
    signals, prices = example_data

    ic, _ = ic_decay(
        signals,
        prices,
        max_horizon=12,
        min_assets=5,
    )

    for horizon in range(1, 13):
        valid = ic[horizon].dropna()

        assert not valid.empty
        assert np.allclose(valid, 1.0)


def test_last_horizon_months_are_missing(example_data):
    signals, prices = example_data

    ic, _ = ic_decay(
        signals,
        prices,
        max_horizon=12,
        min_assets=5,
    )

    for horizon in range(1, 13):
        assert ic[horizon].iloc[-horizon:].isna().all()


def test_valid_month_count_decreases(example_data):
    signals, prices = example_data

    _, summary = ic_decay(
        signals,
        prices,
        max_horizon=12,
        min_assets=5,
    )

    for horizon in range(1, 13):
        assert summary.loc[
            horizon, "n_periods"
        ] == 24 - horizon


def test_reversed_signal_has_negative_ic(example_data):
    signals, prices = example_data

    ic, _ = ic_decay(
        -signals,
        prices,
        max_horizon=6,
        min_assets=5,
    )

    for horizon in range(1, 7):
        assert np.allclose(
            ic[horizon].dropna(),
            -1.0,
        )


def test_reject_misaligned_assets(example_data):
    signals, prices = example_data

    with pytest.raises(SignalError):
        ic_decay(
            signals.drop(columns="E"),
            prices,
            min_assets=3,
        )


def test_reject_invalid_horizon(example_data):
    signals, prices = example_data

    with pytest.raises(ValueError):
        ic_decay(
            signals,
            prices,
            max_horizon=0,
        )


def test_does_not_modify_inputs(example_data):
    signals, prices = example_data

    original_signals = signals.copy(deep=True)
    original_prices = prices.copy(deep=True)

    ic_decay(
        signals,
        prices,
        max_horizon=3,
        min_assets=5,
    )

    pd.testing.assert_frame_equal(
        signals,
        original_signals,
    )

    pd.testing.assert_frame_equal(
        prices,
        original_prices,
    )


def test_research_boundary_is_respected(example_data):
    signals, prices = example_data

    # Simulate keeping only the research period.
    restricted_signals = signals.iloc[:18]
    restricted_prices = prices.iloc[:18]

    ic, _ = ic_decay(
        restricted_signals,
        restricted_prices,
        max_horizon=6,
        min_assets=5,
    )

    # No forward labels may be created after
    # the last permitted research observation.
    assert ic[6].iloc[-6:].isna().all()
    assert ic.index.max() == restricted_prices.index.max()
