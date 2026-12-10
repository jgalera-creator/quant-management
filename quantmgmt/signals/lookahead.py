from __future__ import annotations
import pandas as pd
from quantmgmt.signals.base import SignalError
from quantmgmt.signals.evaluation import rank_ic


def compare_reversal_lookahead(
    reversal_scores: pd.DataFrame,
    future_returns: pd.DataFrame,
    min_assets: int = 20,
) -> pd.DataFrame:
    """
    Deliberate look-ahead demonstration.

    correct:
        Reversal score at decision date t.

    leaked:
        Reversal score from t+1 incorrectly assigned
        to decision date t.

    Since REV[t+1] = -return[t -> t+1],
    leaked Rank IC is -1 when returns are nonconstant.
    Educational diagnostic only. Never use leaked
    scores to construct a production strategy.
    """
    if not reversal_scores.index.equals(future_returns.index):
        raise SignalError("Dates must match")

    if not reversal_scores.columns.equals(future_returns.columns):
        raise SignalError("Assets must match")

    correct = rank_ic(
        reversal_scores,
        future_returns,
        min_assets=min_assets,
    )

    leaked_scores = reversal_scores.shift(-1)

    leaked = rank_ic(
        leaked_scores,
        future_returns,
        min_assets=min_assets,
    )

    return pd.DataFrame({
        "correct_ic": correct,
        "leaked_ic": leaked,
    })
