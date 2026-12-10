import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import (
    signal_correlation_matrix,
)


@pytest.fixture
def signal_frames():
    dates = pd.date_range(
        "2020-01-31",
        periods=4,
        freq="ME",
    )

    assets = ["A", "B", "C", "D", "E"]

    base = pd.DataFrame(
        np.tile([1, 2, 3, 4, 5], (4, 1)),
        index=dates,
        columns=assets,
        dtype=float,
    )

    return {
        "original": base,
        "identical": base * 2.0,
        "inverse": -base,
    }


def test_identical_signals_have_correlation_one(signal_frames):
    corr, _ = signal_correlation_matrix(
        signal_frames,
        min_assets=5,
    )

    assert corr.loc[
        "original", "identical"
    ] == pytest.approx(1.0)


def test_inverse_signals_have_negative_one(signal_frames):
    corr, _ = signal_correlation_matrix(
        signal_frames,
        min_assets=5,
    )

    assert corr.loc[
        "original", "inverse"
    ] == pytest.approx(-1.0)


def test_matrix_is_symmetric(signal_frames):
    corr, counts = signal_correlation_matrix(
        signal_frames,
        min_assets=5,
    )

    pd.testing.assert_frame_equal(
        corr,
        corr.T,
    )

    pd.testing.assert_frame_equal(
        counts,
        counts.T,
    )


def test_valid_month_counts(signal_frames):
    _, counts = signal_correlation_matrix(
        signal_frames,
        min_assets=5,
    )

    assert counts.loc[
        "original", "identical"
    ] == 4


def test_constant_signal_is_undefined(signal_frames):
    reference = signal_frames["original"]

    constant = reference * 0.0 + 1.0

    frames = {
        "original": reference,
        "constant": constant,
    }

    corr, counts = signal_correlation_matrix(
        frames,
        min_assets=5,
    )

    assert np.isnan(
        corr.loc["original", "constant"]
    )

    assert counts.loc[
        "original", "constant"
    ] == 0


def test_reject_different_assets(signal_frames):
    altered = dict(signal_frames)

    altered["inverse"] = altered[
        "inverse"
    ].drop(columns="E")

    with pytest.raises(SignalError):
        signal_correlation_matrix(
            altered,
            min_assets=3,
        )


def test_reject_empty_input():
    with pytest.raises(ValueError):
        signal_correlation_matrix({})


def test_inputs_are_not_modified(signal_frames):
    original = {
        name: frame.copy(deep=True)
        for name, frame in signal_frames.items()
    }

    signal_correlation_matrix(
        signal_frames,
        min_assets=5,
    )

    for name in signal_frames:
        pd.testing.assert_frame_equal(
            signal_frames[name],
            original[name],
        )
