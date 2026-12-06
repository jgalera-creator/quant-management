
import pytest

from quantmgmt.data.universe import (
    AssetUniverse,
    P4_UNIVERSE,
    P4_ASSET_GROUPS,
    get_universe,
)


def test_p4_universe_has_33_assets():
    assert len(P4_UNIVERSE.tickers) == 33


def test_p4_universe_has_unique_tickers():
    assert len(set(P4_UNIVERSE.tickers)) == 33


def test_p4_universe_start_date():
    assert P4_UNIVERSE.start_date == "2010-01-01"


def test_groups_cover_universe_exactly():
    grouped = [
        ticker
        for group in P4_ASSET_GROUPS.values()
        for ticker in group
    ]

    assert len(grouped) == 33
    assert set(grouped) == set(P4_UNIVERSE.tickers)


def test_get_universe():
    assert get_universe() is P4_UNIVERSE


def test_unknown_universe():
    with pytest.raises(KeyError):
        get_universe("unknown")


def test_reject_duplicate_assets():
    with pytest.raises(ValueError):
        AssetUniverse(
            name="invalid",
            tickers=("SPY", "SPY"),
            start_date="2010-01-01",
        )


def test_reject_empty_universe():
    with pytest.raises(ValueError):
        AssetUniverse(
            name="empty",
            tickers=(),
            start_date="2010-01-01",
        )

