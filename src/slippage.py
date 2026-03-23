# This module contains the functions to calculate slippage for outright trades

## Import packages
import pandas as pd
import numpy as np

## Function to compute slippage and exposure for outright trades

def compute_slippage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute exposure and slippage for outright trades.

    IMPORTANT FX ASSUMPTION:
    Based on diagnostics, EXCH_RT appears to represent
    local currency per 1 USD (e.g., KRW ≈ 1438, JPY ≈ 150).

    Therefore:
        exposure_usd = exposure_local / EXCH_RT

    NOT multiplied.

    This interpretation is validated by magnitude sanity checks
    across KRW and JPY exposures.
    """

    df = df.copy()

    # Defensive handling of PRICE_FCTR
    price_factor = df["PRICE_FCTR"].replace(0, 1)

    # Side mapping
    df["side"] = df["TRAN_CODE"].map({"B": 1, "S": -1})

    # --------------------------------------------------
    # Price slippage (price space)
    # --------------------------------------------------

    df["slippage_price"] = df["side"] * (
        df["trn_price"] - df["settlement_price"]
    )

    # --------------------------------------------------
    # Exposure (LOCAL currency)
    # --------------------------------------------------

    df["exposure_local"] = (
        df["qty"]
        * (df["CONTRACT_SIZE"] / price_factor)
        * df["trn_price"]
    )

    # --------------------------------------------------
    # FX conversion
    # P4-8: The case spec writes "exposure_usd = exposure_local × EXCH_RT",
    # but EXCH_RT in the DB is stored as local-currency-per-USD
    # (e.g. JPY ≈ 150, KRW ≈ 1438, confirmed via exchange_rates table).
    # Division is therefore the correct operation.
    # Diagnostic: multiplication inflates JPY exposures by ~150× and KRW
    # by ~1438× relative to expected USD contract notionals — clearly wrong.
    # Division produces magnitudes consistent with known contract sizes.
    # --------------------------------------------------

    df["exposure_usd"] = (
        df["exposure_local"] / df["EXCH_RT"]
    )

    # --------------------------------------------------
    # Slippage USD — same FX convention as exposure (divide by EXCH_RT)
    # --------------------------------------------------

    df["slippage_usd"] = (
        df["slippage_price"]
        * df["qty"]
        * (df["CONTRACT_SIZE"] / price_factor)
        / df["EXCH_RT"]
    )

    # --------------------------------------------------
    # Trading costs (already USD)
    # --------------------------------------------------

    df["commission_usd"] = df["COMMISSION_AMT_USD"].fillna(0)
    df["fee_usd"] = df["FEE_AMT_USD"].fillna(0)

    df["total_cost_usd"] = (
        df["slippage_usd"]
        + df["commission_usd"]
        + df["fee_usd"]
    )

    # --------------------------------------------------
    # Diagnostics
    # --------------------------------------------------

    print("PRICE_FCTR zeros:", (df["PRICE_FCTR"] == 0).sum())
    print("Infinite exposure:", np.isinf(df["exposure_usd"]).sum())
    print("NaN exposure:", df["exposure_usd"].isna().sum())

    return df