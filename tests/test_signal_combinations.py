import numpy as np
import pandas as pd
import pytest

from quantmgmt.signals.base import SignalError
from quantmgmt.signals.combinations import (
    equal_weight_combination,
    expanding_ic_weights,
    ic_weighted_combination,
)


@pytest.fixture
def example_data():
    dates = pd.date_range(
        "2020-01-31",
        periods=8,
        freq="ME",
    )

    assets = ["A", "B", "C", "D", "E"]

    base = pd.DataFrame(
        np.tile([1, 2, 3, 4, 5], (8, 1)),
        index=dates,
        columns=assets,
        dtype=float,
    )

    panels = {
        "momentum": base,
        "reversal": -base,
    }

    ic_panel = pd.DataFrame(
        {
            "momentum": [
                0.1, 0.2, 0.3, 0.2,
                0.1, 0.2, 0.3, 0.2,
            ],
            "reversal": [
                -0.1, -0.2, -0.1, -0.2,
                -0.1, -0.2, -0.1, -0.2,
            ],
        },
        index=dates,
    )

    return panels, ic_panel


def test_equal_weight_opposite_signals_cancel(example_data):
    panels, _ = example_data

    result = equal_weight_combination(panels)

    assert np.allclose(
        result.to_numpy(),
        0.0,
    )


def test_weights_require_history(example_data):
    _, ic = example_data

    weights = expanding_ic_weights(
        ic,
        min_history=3,
    )

    assert weights.iloc[:3].isna().all().all()
    assert weights.iloc[3].notna().all()


def test_positive_ic_receives_weight(example_data):
    _, ic = example_data

    weights = expanding_ic_weights(
        ic,
        min_history=3,
    )

    assert weights.iloc[3]["momentum"] == pytest.approx(
        1.0
    )

    assert weights.iloc[3]["reversal"] == pytest.approx(
        0.0
    )


def test_weights_sum_to_one(example_data):
    _, ic = example_data

    weights = expanding_ic_weights(
        ic,
        min_history=3,
    )

    valid = weights.dropna(how="all")

    assert np.allclose(
        valid.sum(axis=1),
        1.0,
    )


def test_current_ic_cannot_affect_current_weights(example_data):
    _, ic = example_data

    changed = ic.copy()
    changed.iloc[4] = [-999.0, 999.0]

    original = expanding_ic_weights(ic, min_history=3)
    altered = expanding_ic_weights(changed, min_history=3)

    pd.testing.assert_series_equal(
        original.iloc[4],
        altered.iloc[4],
    )


def test_future_ic_cannot_affect_past_weights(example_data):
    _, ic = example_data

    changed = ic.copy()
    changed.iloc[-1] = [999.0, -999.0]

    original = expanding_ic_weights(ic, min_history=3)
    altered = expanding_ic_weights(changed, min_history=3)

    pd.testing.assert_frame_equal(
        original.iloc[:-1],
        altered.iloc[:-1],
    )


def test_ic_weighted_combination_selects_positive_signal(
    example_data,
):
    panels, ic = example_data

    combined, weights = ic_weighted_combination(
        panels,
        ic,
        min_history=3,
    )

    assert weights.iloc[3]["momentum"] == pytest.approx(1.0)

    assert combined.iloc[3]["A"] < combined.iloc[3]["E"]


def test_reject_misaligned_dates(example_data):
    panels, ic = example_data

    with pytest.raises(SignalError):
        ic_weighted_combination(
            panels,
            ic.iloc[:-1],
            min_history=3,
        )


def test_inputs_are_unchanged(example_data):
    panels, ic = example_data

    original_panels = {
        name: frame.copy(deep=True)
        for name, frame in panels.items()
    }
    original_ic = ic.copy(deep=True)

    ic_weighted_combination(
        panels,
        ic,
        min_history=3,
    )

    for name in panels:
        pd.testing.assert_frame_equal(
            panels[name],
            original_panels[name],
        )

    pd.testing.assert_frame_equal(
        ic,
        original_ic,
    )
