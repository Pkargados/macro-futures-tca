"""
Shared utilities for the TRA pipeline.

C1: single consistent bps formula — replaces ~15 independent inline implementations
    scattered across aggregation.py, analytics.py, settlement_window.py, spreads.py.
    Consistent eps guard; returns np.nan (not 0) when notional is below eps.

C2: dominant() — modal value with NaN fallback for metadata aggregation.
    Previously defined as a local function inside aggregate_block_level(); placing it
    here makes it available to spreads.py aggregate_group() without duplication.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bps(
    slip_usd: float | np.ndarray,
    notional: float | np.ndarray,
    eps: float = 1e-8,
) -> float | np.ndarray:
    """
    Compute slippage in basis points: (slip_usd / notional) × 10,000.

    Accepts both scalar and array inputs.
    Returns np.nan when |notional| < eps (not 0, to avoid misleading zeros
    for exchanges with genuinely zero or near-zero notional).

    Parameters
    ----------
    slip_usd : scalar or ndarray
        Slippage in USD (can be negative for favourable execution).
    notional : scalar or ndarray
        Absolute notional denominator in USD. Must be on the settlement-price
        basis (abs_settlement_exposure_usd) per the FIX 3 requirement.
    eps : float
        Minimum notional below which result is np.nan. Default 1e-8.
    """
    if np.isscalar(slip_usd) and np.isscalar(notional):
        return (slip_usd / notional * 10_000) if abs(notional) >= eps else float("nan")
    return np.where(np.abs(notional) >= eps, slip_usd / notional * 10_000, np.nan)


def dominant(s: pd.Series):
    """
    Modal value of a Series; falls back to first non-NaN element if all values are NaN.

    Use for block/placement metadata aggregation when fills within a group may
    disagree on a field (e.g. EXCHANGE_NAME, SEC_TYP2, commodity_sector).
    Using mode prevents silent misattribution that .iloc[0] / .first() would cause
    for mixed groups — the most common value wins instead of an arbitrary first row.

    Parameters
    ----------
    s : pd.Series
        Series of categorical values to reduce to a single representative.

    Returns
    -------
    Scalar — the modal value, or s.iloc[0] if s is entirely NaN.
    """
    m = s.dropna().mode()
    return m.iloc[0] if len(m) > 0 else s.iloc[0]
