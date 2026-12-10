from __future__ import annotations
from collections.abc import Iterable
from quantmgmt.signals.base import SignalError


P4_ASSET_GROUPS = {
    # United States equity and listed real estate
    **{
        ticker: "us_equity_reits"
        for ticker in (
            "SPY", "IWM", "VNQ",
            "XLB", "XLE", "XLF",
            "XLI", "XLK", "XLP",
            "XLU", "XLV", "XLY",
        )
    },

    # International equity and country ETFs
    **{
        ticker: "international_equity"
        for ticker in (
            "EFA", "EEM",
            "EWA", "EWC", "EWG", "EWH",
            "EWJ", "EWT", "EWW", "EWZ",
            "EWS", "EZA", "EWI", "EWP",
        )
    },

    # Government and corporate fixed income
    **{
        ticker: "fixed_income"
        for ticker in (
            "TLT", "IEF", "LQD", "HYG", "TIP",
        )
    },

    # Commodity-linked ETFs
    "GLD": "commodities",
    "DBC": "commodities",
}


def validate_asset_groups(
    assets: Iterable[str],
    groups: dict[str, str],
) -> None:
    """
    Require every asset to have one predefined group.
    """
    asset_list = list(assets)

    if len(asset_list) != len(set(asset_list)):
        raise SignalError("Duplicate assets")

    if set(asset_list) != set(groups):
        missing = set(asset_list) - set(groups)
        extra = set(groups) - set(asset_list)

        raise SignalError(
            f"Group mismatch: missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )

    if any(
        not isinstance(group, str) or not group
        for group in groups.values()
    ):
        raise SignalError("Invalid group name")
