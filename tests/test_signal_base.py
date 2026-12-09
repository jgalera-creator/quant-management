
import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import (
    Signal,
    SignalError,
    validate_signal_frame,
)


@pytest.fixture
def prices():
    dates = pd.bdate_range(
        "2020-01-01",
        periods=10,
    )

    return pd.DataFrame(
        {
            "SPY": np.linspace(100, 110, 10),
            "GLD": np.linspace(140, 145, 10),
        },
        index=dates,
    )


class ExampleSignal(Signal):

    @property
    def name(self):
        return "example"

    @property
    def lookback(self):
        return 2

    def _compute(self, prices):
        return prices.pct_change(
            fill_method=None
        )


class InvalidSignal(ExampleSignal):

    def _compute(self, prices):
        return prices[["SPY"]]


class FutureSignal(ExampleSignal):

    def _compute(self, prices):
        return prices.shift(-1)


def test_signal_computes_valid_frame(prices):
    signal = ExampleSignal()

    result = signal.compute(prices)

    assert result.index.equals(prices.index)
    assert result.columns.equals(prices.columns)
    assert result.iloc[0].isna().all()
    assert np.isfinite(result.iloc[1:].to_numpy()).all()


def test_reject_duplicate_dates(prices):
    invalid = prices.copy()
    invalid.index = [prices.index[0]] * len(prices)

    with pytest.raises(SignalError):
        validate_signal_frame(invalid)


def test_reject_unsorted_dates(prices):
    with pytest.raises(SignalError):
        validate_signal_frame(
            prices.iloc[::-1]
        )


def test_reject_negative_prices(prices):
    invalid = prices.copy()
    invalid.iloc[0, 0] = -1.0

    with pytest.raises(SignalError):
        ExampleSignal().compute(invalid)


def test_reject_infinite_values(prices):
    invalid = prices.copy()
    invalid.iloc[0, 0] = np.inf

    with pytest.raises(SignalError):
        ExampleSignal().compute(invalid)


def test_reject_different_assets(prices):
    with pytest.raises(SignalError):
        InvalidSignal().compute(prices)


def test_signal_does_not_mutate_input(prices):
    original = prices.copy(deep=True)

    ExampleSignal().compute(prices)

    pd.testing.assert_frame_equal(
        prices,
        original,
    )


def test_signal_abstract_contract():
    with pytest.raises(TypeError):
        Signal()


def test_future_signal_requires_temporal_test(prices):
    """
    The base interface alone cannot detect
    a signal that uses future observations.
    """

    result = FutureSignal().compute(prices)

    assert result.index.equals(prices.index)


def test_reject_non_numeric_signal(prices):

    class TextSignal(ExampleSignal):
        def _compute(self, prices):
            return prices.astype(str)

    with pytest.raises(SignalError):
        TextSignal().compute(prices)
