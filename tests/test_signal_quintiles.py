import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import quintile_returns


@pytest.fixture
def example_data():
    dates = pd.date_range(
        "2020-01-31",
        periods=3,
        freq="ME",
    )
    assets = ["A", "B", "C", "D", "E"]

    signals = pd.DataFrame(
        [[1, 2, 3, 4, 5]] * 3,
        index=dates,
        columns=assets,
        dtype=float,
    )

    returns = pd.DataFrame(
        [
            [0.01, 0.02, 0.03, 0.04, 0.05],
            [0.05, 0.04, 0.03, 0.02, 0.01],
            [np.nan] * 5,
        ],
        index=dates,
        columns=assets,
    )

    return signals, returns


def test_quintile_order(example_data):
    signals, returns = example_data

    result = quintile_returns(
        signals, returns, min_assets=5
    )

    assert result.iloc[0]["Q1"] == pytest.approx(0.01)
    assert result.iloc[0]["Q5"] == pytest.approx(0.05)


def test_long_short_spread(example_data):
    signals, returns = example_data

    result = quintile_returns(
        signals, returns, min_assets=5
    )

    assert result.iloc[0]["LS"] == pytest.approx(0.04)
    assert result.iloc[1]["LS"] == pytest.approx(-0.04)


def test_missing_future_returns(example_data):
    signals, returns = example_data

    result = quintile_returns(
        signals, returns, min_assets=5
    )

    assert result.iloc[-1].isna().all()


def test_constant_signal_cannot_form_quintiles(example_data):
    signals, returns = example_data

    constant = signals * 0 + 1

    result = quintile_returns(
        constant, returns, min_assets=5
    )

    assert result.isna().all().all()


def test_missing_winner_not_replaced(example_data):
    signals, returns = example_data
    modified = returns.copy()

    modified.iloc[0, 4] = np.nan

    result = quintile_returns(
        signals, modified, min_assets=5
    )

    assert np.isnan(result.iloc[0]["Q5"])
    assert np.isnan(result.iloc[0]["LS"])
    assert result.iloc[0]["Q1"] == pytest.approx(0.01)


def test_reject_different_assets(example_data):
    signals, returns = example_data

    with pytest.raises(SignalError):
        quintile_returns(
            signals,
            returns.drop(columns="E"),
            min_assets=5,
        )


def test_does_not_modify_inputs(example_data):
    signals, returns = example_data

    original_signals = signals.copy(deep=True)
    original_returns = returns.copy(deep=True)

    quintile_returns(
        signals, returns, min_assets=5
    )

    pd.testing.assert_frame_equal(
        signals, original_signals
    )
    pd.testing.assert_frame_equal(
        returns, original_returns
    )
