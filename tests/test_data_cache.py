
import json

import pandas as pd
import pytest

from quantmgmt.data.cache import (
    CacheIntegrityError,
    MarketDataCache,
)
from quantmgmt.data.sources.base import (
    PriceField,
    PriceSource,
)


class FakePriceSource(PriceSource):

    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "fake"

    def get_prices(
        self,
        tickers,
        start,
        end,
        field=PriceField.ADJUSTED_CLOSE,
    ):
        self.calls.append(
            (tuple(tickers), start, end, field)
        )

        dates = pd.date_range(
            start=start,
            end=pd.Timestamp(end) - pd.Timedelta(days=1),
            freq="B",
        )

        return pd.DataFrame(
            {
                ticker: [
                    100.0 + i
                    for i in range(len(dates))
                ]
                for ticker in tickers
            },
            index=dates,
        )


@pytest.fixture
def setup_cache(tmp_path):
    return MarketDataCache(tmp_path), FakePriceSource()


def test_first_request_downloads(setup_cache):
    cache, source = setup_cache

    prices = cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    assert not prices.empty
    assert len(source.calls) == 1


def test_identical_request_uses_cache(setup_cache):
    cache, source = setup_cache

    first = cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    second = cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    assert len(source.calls) == 1
    pd.testing.assert_frame_equal(
        first, second, check_freq=False,
    )


def test_incremental_extension(setup_cache):
    cache, source = setup_cache

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-03-01",
    )

    assert len(source.calls) == 2
    assert source.calls[1][1:3] == (
        "2020-02-01", "2020-03-01",
    )


def test_interior_request_never_downloads(setup_cache):
    cache, source = setup_cache

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-04-01",
    )

    cache.get_prices(
        source, ["SPY"],
        "2020-02-01", "2020-03-01",
    )

    assert len(source.calls) == 1


def test_disjoint_intervals_retrieve_gap(setup_cache):
    cache, source = setup_cache

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    cache.get_prices(
        source, ["SPY"],
        "2020-03-01", "2020-04-01",
    )

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-04-01",
    )

    assert len(source.calls) == 3
    assert source.calls[-1][1:3] == (
        "2020-02-01", "2020-03-01",
    )


def test_force_refresh_downloads_again(setup_cache):
    cache, source = setup_cache

    for refresh in (False, True):
        cache.get_prices(
            source, ["SPY"],
            "2020-01-01", "2020-02-01",
            force_refresh=refresh,
        )

    assert len(source.calls) == 2


def test_separate_price_fields(setup_cache):
    cache, source = setup_cache

    for field in (
        PriceField.CLOSE,
        PriceField.ADJUSTED_CLOSE,
    ):
        cache.get_prices(
            source, ["SPY"],
            "2020-01-01", "2020-02-01",
            field=field,
        )

    assert len(source.calls) == 2


def test_metadata_saved(setup_cache, tmp_path):
    cache, source = setup_cache

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    metadata_files = list(tmp_path.glob("*.json"))

    assert len(metadata_files) == 1

    metadata = json.loads(
        metadata_files[0].read_text()
    )

    assert metadata["source"] == "fake"
    assert metadata["field"] == "adjusted_close"
    assert metadata["coverage"] == [
        ["2020-01-01", "2020-02-01"]
    ]
    assert metadata["sha256"]
    assert metadata["downloaded_at_utc"]


def test_detect_corrupted_cache(setup_cache, tmp_path):
    cache, source = setup_cache

    cache.get_prices(
        source, ["SPY"],
        "2020-01-01", "2020-02-01",
    )

    data_file = next(tmp_path.glob("*.csv"))
    data_file.write_text("corrupted")

    with pytest.raises(CacheIntegrityError):
        cache.get_prices(
            source, ["SPY"],
            "2020-01-01", "2020-02-01",
        )


def test_invalidation(setup_cache):
    cache, source = setup_cache

    for _ in range(2):
        cache.get_prices(
            source, ["SPY"],
            "2020-01-01", "2020-02-01",
        )
        cache.invalidate(source, ["SPY"])

    assert len(source.calls) == 2


def test_invalid_dates(setup_cache):
    cache, source = setup_cache

    with pytest.raises(ValueError):
        cache.get_prices(
            source, ["SPY"],
            "2020-02-01", "2020-01-01",
        )
