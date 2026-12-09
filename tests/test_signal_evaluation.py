import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import (
    rank_ic,
    summarize_ic,
)


@pytest.fixture
def signal_data():

    dates = pd.date_range(
        "2020-01-31",
        periods=4,
        freq="ME",
    )

    assets = ["A", "B", "C", "D", "E"]

    signals = pd.DataFrame(
        [
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            [1, 2, 3, 4, 5],
            [1, 1, 1, 1, 1],
        ],
        index=dates,
        columns=assets,
        dtype=float,
    )

    future_returns = pd.DataFrame(
        [
            [0.01, 0.02, 0.03, 0.04, 0.05],
            [0.05, 0.04, 0.03, 0.02, 0.01],
            [0.02, 0.04, 0.01, 0.05, 0.03],
            [0.01, 0.02, 0.03, 0.04, 0.05],
        ],
        index=dates,
        columns=assets,
    )

    return signals, future_returns


def test_perfect_positive_rank_ic(signal_data):
    signals, returns = signal_data

    result = rank_ic(signals, returns)

    assert result.iloc[0] == pytest.approx(1.0)


def test_perfect_negative_rank_ic(signal_data):
    signals, returns = signal_data

    result = rank_ic(signals, returns)

    assert result.iloc[1] == pytest.approx(-1.0)


def test_constant_signal_returns_nan(signal_data):
    signals, returns = signal_data

    result = rank_ic(signals, returns)

    assert np.isnan(result.iloc[3])


def test_insufficient_assets_returns_nan(signal_data):
    signals, returns = signal_data

    altered = signals.copy()

    altered.iloc[0, :3] = np.nan

    result = rank_ic(altered, returns, min_assets=3)

    assert np.isnan(result.iloc[0])


def test_reject_different_assets(signal_data):
    signals, returns = signal_data

    with pytest.raises(SignalError):
        rank_ic(
            signals,
            returns.drop(columns="E"),
        )


def test_reject_different_dates(signal_data):
    signals, returns = signal_data

    with pytest.raises(SignalError):
        rank_ic(
            signals,
            returns.iloc[:-1],
        )


def test_reject_invalid_min_assets(signal_data):
    signals, returns = signal_data

    with pytest.raises(ValueError):
        rank_ic(signals, returns, min_assets=2)


def test_ic_summary_mean_and_std():
    ic = pd.Series([0.1, 0.2, 0.3])

    summary = summarize_ic(ic)

    assert summary["ic_mean"] == pytest.approx(0.2)
    assert summary["ic_std"] == pytest.approx(0.1)
    assert summary["n_periods"] == 3


def test_ic_summary_positive_fraction():
    ic = pd.Series([0.1, -0.2, 0.3, 0.0])

    summary = summarize_ic(ic)

    assert summary["positive_fraction"] == pytest.approx(0.5)


def test_ic_summary_annual_icir():
    ic = pd.Series([0.1, 0.2, 0.3])

    summary = summarize_ic(ic)

    expected = np.sqrt(12) * 0.2 / 0.1

    assert summary["icir_annual"] == pytest.approx(
        expected
    )


def test_ic_summary_naive_t_stat():
    ic = pd.Series([0.1, 0.2, 0.3])

    summary = summarize_ic(ic)

    expected = 0.2 / (0.1 / np.sqrt(3))

    assert summary["t_stat_naive"] == pytest.approx(
        expected
    )


def test_constant_ic_has_undefined_t_stat():
    ic = pd.Series([0.1, 0.1, 0.1])

    summary = summarize_ic(ic)

    assert np.isnan(summary["t_stat_naive"])


def test_empty_ic_summary():
    ic = pd.Series(
        [np.nan, np.nan],
        dtype=float,
    )

    summary = summarize_ic(ic)

    assert summary["n_periods"] == 0
    assert np.isnan(summary["ic_mean"])


def test_rank_ic_does_not_mutate_inputs(signal_data):
    signals, returns = signal_data

    signals_original = signals.copy(deep=True)
    returns_original = returns.copy(deep=True)

    rank_ic(signals, returns)

    pd.testing.assert_frame_equal(
        signals,
        signals_original,
    )

    pd.testing.assert_frame_equal(
        returns,
        returns_original,
    )


def test_future_return_alignment():
    from quantmgmt.data.availability import forward_returns

    dates = pd.date_range(
        "2020-01-31",
        periods=3,
        freq="ME",
    )

    prices = pd.DataFrame(
        {
            "A": [100.0, 110.0, 121.0],
            "B": [100.0, 90.0, 81.0],
        },
        index=dates,
    )

    future = forward_returns(prices, horizon=1)

    assert future.iloc[0]["A"] == pytest.approx(0.10)
    assert future.iloc[0]["B"] == pytest.approx(-0.10)

    assert future.iloc[-1].isna().all()



def test_constant_ic_has_undefined_t_stat():
    ic = pd.Series([0.1, 0.1, 0.1])

    summary = summarize_ic(ic)

    assert np.isnan(summary["t_stat_naive"])
    assert np.isnan(summary["icir_annual"])

    assert summary["ic_mean"] == pytest.approx(0.1)
    assert summary["n_periods"] == 3