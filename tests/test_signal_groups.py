import pytest

from quantmgmt.data.universe import P4_UNIVERSE
from quantmgmt.signals.base import SignalError
from quantmgmt.signals.groups import (
    P4_ASSET_GROUPS,
    validate_asset_groups,
)


def test_all_p4_assets_have_group():
    validate_asset_groups(
        P4_UNIVERSE.tickers,
        P4_ASSET_GROUPS,
    )


def test_expected_group_sizes():
    from collections import Counter

    sizes = Counter(P4_ASSET_GROUPS.values())

    assert sizes == {
        "us_equity_reits": 12,
        "international_equity": 14,
        "fixed_income": 5,
        "commodities": 2,
    }


def test_reject_missing_asset():
    groups = dict(P4_ASSET_GROUPS)
    del groups["SPY"]

    with pytest.raises(SignalError):
        validate_asset_groups(
            P4_UNIVERSE.tickers,
            groups,
        )


def test_reject_extra_asset():
    groups = dict(P4_ASSET_GROUPS)
    groups["UNKNOWN"] = "other"

    with pytest.raises(SignalError):
        validate_asset_groups(
            P4_UNIVERSE.tickers,
            groups,
        )


def test_reject_invalid_group_name():
    groups = dict(P4_ASSET_GROUPS)
    groups["SPY"] = ""

    with pytest.raises(SignalError):
        validate_asset_groups(
            P4_UNIVERSE.tickers,
            groups,
        )
