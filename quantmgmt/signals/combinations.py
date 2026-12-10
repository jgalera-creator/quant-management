from __future__ import annotations
from collections.abc import Mapping
import numpy as np
import pandas as pd
from quantmgmt.signals.base import (
    SignalError,
    validate_signal_frame,
)
from quantmgmt.signals.transforms import rank_to_normal





def _validate_panels(
    panels: Mapping[str, pd.DataFrame],
) -> None:
    if not panels:
        raise ValueError("At least one signal is required")

    names = list(panels)

    reference = panels[names[0]]
    validate_signal_frame(reference)

    for name, panel in panels.items():
        validate_signal_frame(panel)

        if not panel.index.equals(reference.index):
            raise SignalError(
                f"Date mismatch for {name}"
            )

        if not panel.columns.equals(reference.columns):
            raise SignalError(
                f"Asset mismatch for {name}"
            )


def normalized_signals(
    panels: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    Rank-normalize every signal cross-sectionally.

    No future observations are used.
    """
    _validate_panels(panels)

    return {
        name: rank_to_normal(panel)
        for name, panel in panels.items()
    }


def equal_weight_combination(
    panels: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Average rank-normalized scores.

    Each available signal receives equal weight
    for each asset/date.

    If no signal is available, output NaN.
    """
    normalized = normalized_signals(panels)

    stacked = pd.concat(
        normalized,
        names=["signal", "date"],
    )

    result = stacked.groupby(
        level="date"
    ).mean()

    reference = next(iter(panels.values()))

    return result.reindex(
        index=reference.index,
        columns=reference.columns,
    )


def expanding_ic_weights(
    ic_panel: pd.DataFrame,
    min_history: int = 24,
) -> pd.DataFrame:
    """
    IC-based weights known at each decision date.

    At decision date t:
      - use IC observations strictly before t;
      - require min_history valid historical ICs;
      - clip negative historical means to zero;
      - normalize positive weights to sum to one.

    If enough history exists but all historical
    means are nonpositive, fall back to equal weights
    across eligible signals.

    Before enough history exists, return NaN weights.
    """
    validate_signal_frame(ic_panel)

    if (
        isinstance(min_history, bool)
        or not isinstance(min_history, int)
        or min_history < 2
    ):
        raise ValueError("min_history must be >= 2")

    # The IC at date t is not known until t+1.
    known_ic = ic_panel.shift(1)

    historical_means = known_ic.expanding(
        min_periods=min_history
    ).mean()

    historical_counts = known_ic.notna().cumsum()

    eligible = historical_counts >= min_history

    strengths = historical_means.clip(
        lower=0.0
    ).where(eligible)

    rows = []

    for date in ic_panel.index:
        row = strengths.loc[date]
        available = eligible.loc[date]

        weights = pd.Series(
            np.nan,
            index=ic_panel.columns,
            dtype=float,
        )

        if not available.any():
            rows.append(weights)
            continue

        positive = row.fillna(0.0)

        total = positive.sum()

        if total > 0:
            weights.loc[available] = (
                positive.loc[available] / total
            )
        else:
            # Prespecified fallback, not optimized.
            weights.loc[available] = (
                1.0 / available.sum()
            )

        rows.append(weights)

    return pd.DataFrame(
        rows,
        index=ic_panel.index,
        columns=ic_panel.columns,
    )


def ic_weighted_combination(
    panels: Mapping[str, pd.DataFrame],
    ic_panel: pd.DataFrame,
    min_history: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Combine normalized signals with historical IC weights.

    Missing individual asset scores are excluded
    and remaining weights renormalized for that asset.

    Returns:
      combined_scores, historical_weights
    """
    normalized = normalized_signals(panels)

    reference = next(iter(panels.values()))

    if not ic_panel.index.equals(reference.index):
        raise SignalError("IC dates must match signal dates")

    if set(ic_panel.columns) != set(panels):
        raise SignalError("IC signal names must match")

    ic_panel = ic_panel.reindex(
        columns=list(panels)
    )

    weights = expanding_ic_weights(
        ic_panel,
        min_history=min_history,
    )

    combined = pd.DataFrame(
        np.nan,
        index=reference.index,
        columns=reference.columns,
    )

    for date in reference.index:
        row_weights = weights.loc[date].dropna()

        if row_weights.empty:
            continue

        score_table = pd.DataFrame({
            name: normalized[name].loc[date]
            for name in row_weights.index
        })

        valid = score_table.notna()

        weighted_sum = score_table.fillna(0.0).mul(
            row_weights,
            axis=1,
        ).sum(axis=1)

        available_weight = valid.mul(
            row_weights,
            axis=1,
        ).sum(axis=1)

        combined.loc[date] = (
            weighted_sum
            / available_weight.where(
                available_weight > 0
            )
        )

    return combined, weights
