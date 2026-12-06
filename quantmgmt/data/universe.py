
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class AssetUniverse:
    """Immutable definition of an investment universe."""

    name: str
    tickers: tuple[str, ...]
    start_date: str

    def __post_init__(self):
        if not self.tickers:
            raise ValueError("Universe cannot be empty")

        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("Duplicate tickers")


P4_UNIVERSE = AssetUniverse(
    name="p4_global_etf",
    start_date="2010-01-01",
    tickers=(
        # Multi-asset
        "SPY", "IWM", "EFA", "EEM",
        "TLT", "IEF", "LQD", "HYG",
        "GLD", "DBC", "VNQ", "TIP",

        # US sectors
        "XLB", "XLE", "XLF", "XLI",
        "XLK", "XLP", "XLU", "XLV", "XLY",

        # Countries
        "EWA", "EWC", "EWG", "EWH",
        "EWJ", "EWT", "EWW", "EWZ",
        "EWS", "EZA", "EWI", "EWP",
    ),
)


P4_ASSET_GROUPS = {
    "multi_asset": (
        "SPY", "IWM", "EFA", "EEM",
        "TLT", "IEF", "LQD", "HYG",
        "GLD", "DBC", "VNQ", "TIP",
    ),
    "us_sectors": (
        "XLB", "XLE", "XLF", "XLI",
        "XLK", "XLP", "XLU", "XLV", "XLY",
    ),
    "countries": (
        "EWA", "EWC", "EWG", "EWH",
        "EWJ", "EWT", "EWW", "EWZ",
        "EWS", "EZA", "EWI", "EWP",
    ),
}


def get_universe(name: str = "p4_global_etf") -> AssetUniverse:
    """Return a known universe without modifying its definition."""

    if name == P4_UNIVERSE.name:
        return P4_UNIVERSE

    raise KeyError(f"Unknown universe: {name}")
