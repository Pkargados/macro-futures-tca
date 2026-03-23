#

## Import packages

import sqlite3
import pandas as pd

## Function to run the SQL query and return the results as a DataFrame

def load_base_data(db_path: str):
    """
    Returns:
        trade_df : execution-level dataset (merged on trade date only)
        price_df : full settlement price panel
    """

    conn = sqlite3.connect(db_path)

    # ---------------------------------------------------
    # 1. Execution dataset
    # ---------------------------------------------------
    trade_query = """
    WITH latest_sec_details AS (
        SELECT s.*
        FROM sec_table_details s
        INNER JOIN (
            SELECT sec_id, MAX(EFF_DT) AS max_eff_dt
            FROM sec_table_details
            GROUP BY sec_id
        ) latest
        ON s.sec_id = latest.sec_id
        AND s.EFF_DT = latest.max_eff_dt
    )

    SELECT
        t.ots_trn_id,
        t.block_id,
        t.PLACEMENT_ID,
        t.DESCRIPTOR,
        t.TRAN_CODE,
        t.qty,
        t.trade_dt,
        t.trn_price,
        t.CONTRACT_SIZE,
        t.PRICE_FCTR,
        t.TRADE_CURCY_CD,
        t.FIRST_EXECUTION,
        t.LAST_EXECUTION,
        t.SEC_CLASSIFICATION_CD,
        t.SPECIAL_INSTRUCTIONS,
        t.TRADE_TYPE,
        t.COMMISSION_AMT_USD,
        t.FEE_AMT_USD,
        p.PRICE AS settlement_price,
        fx.EXCH_RT,
        s.EXPIRATION_DT,
        s.EXCHANGE_NAME,
        s.SEC_EXCHANGE_REGION,
        s.SEC_EXCHANGE_COUNTRY_NAME,
        s.SEC_TYP1,
        s.SEC_TYP2,
        s.commodity_sector,
        sp.SPREAD_LINK_ID,
        sp.SPREAD_DIRECTION,
        sp.SPREAD_QUANTITY,
        t.sec_id

    FROM trade_archive t

    LEFT JOIN sec_table_prices p
        ON t.sec_id = p.sec_id
        AND t.trade_dt = p.trade_dt

    LEFT JOIN exchange_rates fx
        ON t.TRADE_CURCY_CD = fx.TRADE_CURCY_CD
        AND t.trade_dt = fx.trade_dt

    LEFT JOIN latest_sec_details s
        ON t.sec_id = s.sec_id

    LEFT JOIN spread_placements sp
        ON t.PLACEMENT_ID = sp.PLACEMENT_ID
    ;
    """

    trade_df = pd.read_sql_query(trade_query, conn)

    # ---------------------------------------------------
    # Convert datetime columns (CRITICAL FIX)
    # ---------------------------------------------------
    trade_date_cols = [
        "trade_dt",
        "FIRST_EXECUTION",
        "LAST_EXECUTION",
        "EXPIRATION_DT"
    ]

    for col in trade_date_cols:
        if col in trade_df.columns:
            trade_df[col] = pd.to_datetime(trade_df[col], errors="coerce")

    # ---------------------------------------------------
    # 2. Full price panel
    # ---------------------------------------------------
    price_query = """
    SELECT sec_id, trade_dt, PRICE
    FROM sec_table_prices
    ;
    """

    price_df = pd.read_sql_query(price_query, conn)

    # Convert price panel dates
    if "trade_dt" in price_df.columns:
        price_df["trade_dt"] = pd.to_datetime(price_df["trade_dt"], errors="coerce")

    # ---------------------------------------------------
    # DESIGN 7: Post-load security master remapping
    # Resolves known commodity_sector misclassifications.
    # Root cause: security master stores "NOT AVAILABLE" for
    # micro-contracts and newer products not yet fully tagged.
    # ---------------------------------------------------

    _sector_remap = {
        # COMEX Micro Gold — same settlement rules as GC (PRECIOUS METALS)
        "MGC": "PRECIOUS METALS",
        # COMEX Micro Copper — same settlement rules as HG (BASE METALS)
        "MHC": "BASE METALS",
        # NYMEX WTI Midland crude — same settlement rules as CL (ENERGY)
        "WMI": "ENERGY",
        # Winnipeg Canola — commodity_sector needed for cleaner attribution
        "RS": "GRAINS",
        # IJ = Euronext Rapeseed (Colza) futures, Euronext Paris (MATIF),
        #   exchange contract code ECO, Bloomberg vendor symbol IJA.
        #   Dataset stores truncated root IJ (IJA minus trailing month code → IJ).
        # QC = London Cocoa futures, ICE Futures Europe,
        #   exchange contract symbol C, Bloomberg vendor symbol QCA.
        #   Dataset stores truncated root QC (QCA minus trailing month code → QC).
        # Source: Settlement Windows / "Identifying 'IJ' and 'QC' Root Tickers
        #   in a European Commodity Futures TCA Dataset.pdf"
        "IJ": "GRAINS",
        "QC": "SOFTS",
    }

    # Bloomberg futures tickers: ROOT + MONTH_CODE (1 letter) + YEAR (1-2 digits) + " Comdty"
    # e.g. "MGCG6 Comdty" → root "MGC", month "G", year "6"
    # Strip the last letter (month code) from the leading alpha block to get the true root.
    _alpha = trade_df["DESCRIPTOR"].str.extract(r"^([A-Za-z]+)", expand=False).fillna("")
    _root  = _alpha.str[:-1]   # drop trailing month-code letter

    _mapped = _root.map(_sector_remap)

    # Apply only where DB has "NOT AVAILABLE" and we have a known mapping
    _needs_fix = (trade_df["commodity_sector"] == "NOT AVAILABLE") & _mapped.notna()
    trade_df.loc[_needs_fix, "commodity_sector"] = _mapped[_needs_fix]

    # DESIGN 7: Exchange misclassification — MES (Micro E-mini S&P 500)
    # is a CME product but appears under NYBOT in the security master.
    # Remap EXCHANGE_NAME so it picks up the CME INDEX settlement window.
    # MES tickers: "MES H6 Comdty" — alpha block is "MES", strip last letter -> "ME".
    # Match directly on the full alpha block instead.
    _mes_alpha = trade_df["DESCRIPTOR"].str.extract(r"^(MES)", expand=False).notna()
    _mes_mask = _mes_alpha & (trade_df["EXCHANGE_NAME"] == "ICE Futures U.S. (NYBOT)")
    trade_df.loc[_mes_mask, "EXCHANGE_NAME"] = "Chicago Mercantile Exchange (CME)"

    conn.close()

    return trade_df, price_df


def validate_price_fx_coverage(trade_df: pd.DataFrame) -> dict:
    """
    M-7: Validate that every fill has a matched settlement price and FX rate.

    The SQL uses LEFT JOINs, so any (sec_id, trade_dt) pair absent from
    sec_table_prices — or any (TRADE_CURCY_CD, trade_dt) pair absent from
    exchange_rates — produces a NULL in the merged row.  Fills with NULL
    settlement_price or NULL EXCH_RT produce NaN slippage / exposure and
    will silently propagate through the pipeline or be dropped in cleaning.

    Also checks for potential settlement-price staleness: an identical
    settlement price on two consecutive dates for the same security suggests
    the price may have been carried forward from a prior session (common for
    thinly traded contracts or bank holidays).  This is a soft warning, not
    a hard error — some contracts legitimately trade flat across dates.

    Returns a dict of diagnostic counts; prints a summary.
    """

    print("\n===== M-7: SETTLEMENT PRICE AND FX RATE COVERAGE DIAGNOSTIC =====")

    n_total = len(trade_df)

    # ------------------------------------------------------------------
    # 1. Missing settlement prices
    # ------------------------------------------------------------------
    missing_price_mask = trade_df["settlement_price"].isna()
    n_missing_price = int(missing_price_mask.sum())
    pct_missing_price = n_missing_price / n_total * 100 if n_total > 0 else 0.0

    print(f"\nFills with NULL settlement_price : {n_missing_price:>6,}  "
          f"({pct_missing_price:.2f}% of {n_total:,} fills)")

    if n_missing_price > 0:
        by_exch = (
            trade_df[missing_price_mask]
            .groupby("EXCHANGE_NAME", dropna=False)
            .size()
            .sort_values(ascending=False)
            .head(10)
        )
        print("  Top exchanges with missing settlement price:")
        for exch, cnt in by_exch.items():
            print(f"    {exch}: {cnt:,}")

    # ------------------------------------------------------------------
    # 2. Missing FX rates
    # ------------------------------------------------------------------
    missing_fx_mask = trade_df["EXCH_RT"].isna() | (trade_df["EXCH_RT"] == 0)
    n_missing_fx = int(missing_fx_mask.sum())
    pct_missing_fx = n_missing_fx / n_total * 100 if n_total > 0 else 0.0

    print(f"\nFills with NULL / zero EXCH_RT    : {n_missing_fx:>6,}  "
          f"({pct_missing_fx:.2f}% of {n_total:,} fills)")

    if n_missing_fx > 0:
        by_ccy = (
            trade_df[missing_fx_mask]
            .groupby("TRADE_CURCY_CD", dropna=False)
            .size()
            .sort_values(ascending=False)
        )
        print("  Currencies with missing FX rate:")
        for ccy, cnt in by_ccy.items():
            print(f"    {ccy}: {cnt:,}")

    # ------------------------------------------------------------------
    # 3. Potential stale settlement prices (same price on consecutive dates)
    # ------------------------------------------------------------------
    if "settlement_price" in trade_df.columns and "sec_id" in trade_df.columns:
        price_panel = (
            trade_df[["sec_id", "trade_dt", "settlement_price"]]
            .dropna(subset=["settlement_price", "trade_dt"])
            .drop_duplicates(subset=["sec_id", "trade_dt"])
            .sort_values(["sec_id", "trade_dt"])
        )
        price_panel["prev_price"] = (
            price_panel.groupby("sec_id")["settlement_price"].shift(1)
        )
        price_panel["prev_dt"] = (
            price_panel.groupby("sec_id")["trade_dt"].shift(1)
        )
        # Flag if price is identical AND dates are consecutive calendar days (≤ 3 days gap
        # to allow for weekends and single bank-holiday gaps).
        price_panel["gap_days"] = (
            (price_panel["trade_dt"] - price_panel["prev_dt"]).dt.days
        )
        stale_mask = (
            price_panel["settlement_price"] == price_panel["prev_price"]
        ) & (
            price_panel["gap_days"].between(1, 3)
        )
        n_stale = int(stale_mask.sum())
        n_pairs = int(price_panel["prev_price"].notna().sum())
        pct_stale = n_stale / n_pairs * 100 if n_pairs > 0 else 0.0

        print(f"\nPotential stale settlement prices  : {n_stale:>6,}  "
              f"({pct_stale:.2f}% of {n_pairs:,} consecutive-date pairs)")
        if n_stale > 0:
            stale_sample = (
                price_panel[stale_mask]
                .groupby("sec_id")
                .size()
                .sort_values(ascending=False)
                .head(5)
            )
            print("  Securities with most repeated consecutive prices (soft warning):")
            for sec, cnt in stale_sample.items():
                print(f"    sec_id={sec}: {cnt} consecutive repeated price(s)")
            print("  Note: flat prices across dates may be genuine (illiquid contract,")
            print("  bank holiday, or contract expiry day). Cross-check against trading")
            print("  calendars before treating as data error.")
    else:
        n_stale = 0
        pct_stale = 0.0

    print()
    if n_missing_price == 0 and n_missing_fx == 0:
        print("RESULT: All fills have matched settlement prices and FX rates. "
              "No coverage gaps detected.")
    else:
        print("RESULT: Coverage gaps present — fills with NULL settlement_price or EXCH_RT "
              "will produce NaN slippage/exposure.  These are handled by cleaning.py "
              "enforce_required_fields() but should be investigated for systematic patterns.")

    return {
        "n_total":            n_total,
        "n_missing_price":    n_missing_price,
        "pct_missing_price":  pct_missing_price,
        "n_missing_fx":       n_missing_fx,
        "pct_missing_fx":     pct_missing_fx,
        "n_stale_price":      n_stale,
        "pct_stale_price":    pct_stale,
    }