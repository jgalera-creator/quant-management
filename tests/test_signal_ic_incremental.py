import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import (
    rank_ic,
    ic_decay,
    incremental_ic_profile,
)
from quantmgmt.data.availability import forward_returns


@pytest.fixture
def example_data():
    dates = pd.date_range(
        "2020-01-31",
        periods=5,
        freq="ME",
    )

    assets = ["A", "B", "C", "D", "E"]

    # All assets start at 100.
    # Month 1: higher-ranked assets outperform.
    # Month 2: higher-ranked assets underperform.
    ranks = np.arange(1, 6, dtype=float)

    p0 = np.full(5, 100.0)
    p1 = p0 * (1.0 + 0.02 * ranks)
    p2 = p1 * (1.0 - 0.01 * ranks)
    p3 = p2 * 1.01
    p4 = p3 * 1.02

    prices = pd.DataFrame(
        np.vstack([p0, p1, p2, p3, p4]),
        index=dates,
        columns=assets,
    )

    signals = pd.DataFrame(
        np.tile(ranks, (5, 1)),
        index=dates,
        columns=assets,
    )

    return signals, prices


def test_output_shape(example_data):
    signals, prices = example_data

    ic, summary = incremental_ic_profile(
        signals,
        prices,
        max_horizon=3,
        min_assets=5,
    )

    assert ic.shape == (5, 3)
    assert list(summary.index) == [1, 2, 3]


def test_month_one_positive_ic(example_data):
    signals, prices = example_data

    ic, _ = incremental_ic_profile(
        signals,
        prices,
        max_horizon=2,
        min_assets=5,
    )

    assert ic.iloc[0, 0] == pytest.approx(1.0)


def test_second_month_negative_ic(example_data):
    signals, prices = example_data

    ic, _ = incremental_ic_profile(
        signals,
        prices,
        max_horizon=2,
        min_assets=5,
    )

    assert ic.iloc[0, 1] == pytest.approx(-1.0)


def test_incremental_differs_from_cumulative(example_data):
    signals, prices = example_data

    incremental, _ = incremental_ic_profile(
        signals,
        prices,
        max_horizon=2,
        min_assets=5,
    )

    cumulative, _ = ic_decay(
        signals,
        prices,
        max_horizon=2,
        min_assets=5,
    )

    assert incremental.iloc[0, 1] == pytest.approx(-1.0)
    assert cumulative.iloc[0, 1] == pytest.approx(1.0)


def test_horizon_one_matches_existing_rank_ic(example_data):
    signals, prices = example_data

    incremental, _ = incremental_ic_profile(
        signals,
        prices,
        max_horizon=1,
        min_assets=5,
    )

    expected = rank_ic(
        signals,
        forward_returns(prices, horizon=1),
        min_assets=5,
    )

    pd.testing.assert_series_equal(
        incremental[1].rename("rank_ic"),
        expected,
    )


def test_trailing_months_missing(example_data):
    signals, prices = example_data

    ic, _ = incremental_ic_profile(
        signals,
        prices,
        max_horizon=3,
        min_assets=5,
    )

    for horizon in range(1, 4):
        assert ic[horizon].iloc[-horizon:].isna().all()


def test_reject_misaligned_assets(example_data):
    signals, prices = example_data

    with pytest.raises(SignalError):
        incremental_ic_profile(
            signals.drop(columns="E"),
            prices,
            max_horizon=2,
            min_assets=3,
        )


def test_reject_invalid_horizon(example_data):
    signals, prices = example_data

    with pytest.raises(ValueError):
        incremental_ic_profile(
            signals,
            prices,
            max_horizon=0,
            min_assets=5,
        )


def test_does_not_modify_inputs(example_data):
    signals, prices = example_data

    original_signals = signals.copy(deep=True)
    original_prices = prices.copy(deep=True)

    incremental_ic_profile(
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
