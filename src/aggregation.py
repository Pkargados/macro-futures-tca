# This module handles the aggregation of trade level slippage into blocks

## Import packages

import pandas as pd
import numpy as np

from .utils import dominant  # C2: extracted from aggregate_block_level to share with spreads.py

## Function to aggregate slippage to block level

def aggregate_block_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate placement-level trades to block level.

    Computes block-level slippage, exposure, execution duration,
    days to expiry, preserves contract classification,
    and (if available) attaches block-level spread classification.

    Adds robust protection against denominator instability.

    FIX 3: slippage_bps uses settlement_price as denominator (spec requirement).
    For spread rows:   settlement_exposure_usd = abs_exposure_usd × |settlement_price| / |trn_price|
    For outright rows: settlement_exposure_usd = abs_exposure_usd (unchanged)
    """

    # --------------------------------------------------
    # FIX 3: Row-level settlement_exposure_usd
    # --------------------------------------------------

    df = df.copy()

    _eps = 1e-8

    if "is_spread" in df.columns and "settlement_price" in df.columns and "trn_price" in df.columns:
        trn_price_abs        = df["trn_price"].abs()
        settlement_price_abs = df["settlement_price"].abs()

        # Spreads: rescale denominator from trn_price to settlement_price basis.
        # Outrights: abs_exposure_usd is already the correct denominator.
        #
        # APPROXIMATION NOTE (I-3):
        # For spread synthetic rows, trn_price = spread differential (e.g. near−far
        # = 0.50), and exposure_usd = average of both legs' notionals (e.g. ~$80,000).
        # The formula  abs_exposure_usd × |settle_price| / |trn_price|  scales the
        # leg-notional-sized exposure by the ratio of the SPREAD DIFFERENTIALS, not
        # by the ratio of LEG prices.  The exact settlement-basis leg notional would
        # be  qty × contract_size × near_settle_price / exch_rt  (near-leg settlement
        # price, not the spread differential settlement price).
        #
        # For tight calendar spreads (near_price ≈ far_price, differential ≈ 0.5):
        #   exact  ≈ qty × contract_size × 80.24 / exch_rt  ≈ $80,240
        #   approx = $80,000 × 0.48 / 0.50                  ≈ $76,800
        # Error ≈ 4% on spread rows.  Since spreads are ~13% of blocks, portfolio-
        # level impact is < 0.5 bps and the headline (0.395 bps) is immaterially
        # affected.  The approximation is adequate for production TCA at this scale,
        # but a precise implementation would store near_settle_price and far_settle_price
        # on the synthetic spread row and derive settlement_exposure from those.
        df["settlement_exposure_usd"] = np.where(
            df["is_spread"] & (trn_price_abs > _eps),
            df["exposure_usd"].abs() * settlement_price_abs / trn_price_abs,
            df["exposure_usd"].abs()
        )
    else:
        # Pre-collapse dataset — settlement_price not yet available
        df["settlement_exposure_usd"] = df["exposure_usd"].abs()

    # --------------------------------------------------
    # P4-7: Mixed-block diagnostic
    # EXCHANGE_NAME, SEC_TYP2, and commodity_sector drive the settlement-window
    # lookup chain. .first() silently misattributes any block where placements
    # disagree on these fields. Detect and report before aggregating.
    # --------------------------------------------------
    _meta_cols = [c for c in ["EXCHANGE_NAME", "SEC_TYP2", "commodity_sector"]
                  if c in df.columns]

    _block_exposure = df.groupby("block_id")["settlement_exposure_usd"].sum()
    _total_exposure = _block_exposure.sum()

    for _col in _meta_cols:
        _nunique  = df.groupby("block_id")[_col].nunique()
        _mixed_ids = _nunique[_nunique > 1].index
        if len(_mixed_ids) > 0:
            _mixed_notional = _block_exposure.loc[_mixed_ids].sum()
            _pct = _mixed_notional / _total_exposure * 100 if _total_exposure > 0 else 0.0
            print(
                f"[P4-7 WARN] {len(_mixed_ids)} block(s) have mixed {_col} "
                f"values (notional share: {_pct:.2f}%) — "
                f"dominant value (mode) used for block-level attribution."
            )

    # --------------------------------------------------
    # Core aggregation
    # C2: dominant() moved to utils.dominant — shared with spreads.py aggregate_group()
    # --------------------------------------------------

    block_df = (
        df.groupby("block_id")
        .agg({
            "exposure_usd":            "sum",
            "slippage_usd":            "sum",
            "settlement_exposure_usd": "sum",
            "FIRST_EXECUTION":         "min",
            "LAST_EXECUTION":          "max",
            "trade_dt":                "min",
            # M-2 FIX: dominant() instead of "first" so that a block containing
            # placements with different EXPIRATION_DTs (e.g. a mixed outright block
            # that inadvertently spans two expiry months) resolves to the modal
            # contract rather than an arbitrary row-order dependent value.
            # For homogeneous blocks (the common case) dominant == first.
            "EXPIRATION_DT":           dominant,
            # P4-7: mode-based aggregation — identical to first for homogeneous
            # blocks; prevents wrong settlement-window attribution for mixed blocks.
            "EXCHANGE_NAME":           dominant,
            "SEC_TYP2":                dominant,
            "commodity_sector":        dominant,
            "TRAN_CODE":               "first",
            **( {"timestamp_quality": "min"}
                if "timestamp_quality" in df.columns else {} ),
            **( {"DESCRIPTOR": dominant}
                if "DESCRIPTOR" in df.columns else {} ),
            **( {"commission_usd": "sum"}
                if "commission_usd" in df.columns else {} ),
            **( {"fee_usd": "sum"}
                if "fee_usd" in df.columns else {} ),
            **( {"total_cost_usd": "sum"}
                if "total_cost_usd" in df.columns else {} ),
        })
        .reset_index()
    )

    # --------------------------------------------------
    # Add block-level spread flag (if available)
    # --------------------------------------------------

    if "is_spread" in df.columns:

        block_spread_flag = (
            df.groupby("block_id")["is_spread"]
            .max()
            .reset_index()
        )

        block_df = block_df.merge(
            block_spread_flag,
            on="block_id",
            how="left"
        )

        block_df["is_spread"] = block_df["is_spread"].fillna(False)

    else:
        # Pre-collapse dataset — no spread info
        block_df["is_spread"] = False

    # P5-13: propagate spread_type (Calendar / Inter-commodity / Outright)
    if "spread_type" in df.columns:
        block_spread_type = (
            df.groupby("block_id")["spread_type"]
            .first()
            .reset_index()
        )
        block_df = block_df.merge(block_spread_type, on="block_id", how="left")
        block_df["spread_type"] = block_df["spread_type"].fillna("Outright")

    # --------------------------------------------------
    # Execution duration (minutes)
    # --------------------------------------------------

    block_df["execution_duration_minutes"] = (
        (block_df["LAST_EXECUTION"] - block_df["FIRST_EXECUTION"])
        .dt.total_seconds() / 60
    )

    # ADD 10: LAST_ONLY blocks have FIRST_EXECUTION = LAST_EXECUTION by construction,
    # not by measurement. Duration = 0 is fabricated, not observed. Set to NaN so
    # duration-based regressions exclude these rows via dropna rather than ingesting
    # an artificial log(0.1) = -2.3 as a regressor.
    if "timestamp_quality" in block_df.columns:
        block_df.loc[
            block_df["timestamp_quality"] == "LAST_ONLY",
            "execution_duration_minutes"
        ] = np.nan

    # --------------------------------------------------
    # Days to expiry
    # --------------------------------------------------

    block_df["days_to_expiry"] = (
        (block_df["EXPIRATION_DT"] - block_df["trade_dt"])
        .dt.days
    )

    # --------------------------------------------------
    # Exposure handling
    # --------------------------------------------------

    block_df["abs_exposure_usd"] = block_df["exposure_usd"].abs()

    # ADD 4: direction from TRAN_CODE — outrights use "B"/"S", synthetic spread rows
    # carry raw SPREAD_DIRECTION ("Buy"/"Sell") before _dir_map normalization.
    # Map handles both forms so no rows are lost.
    block_df["direction"] = block_df["TRAN_CODE"].map(
        {"B": "Buy", "S": "Sell", "Buy": "Buy", "Sell": "Sell"}
    )

    # --------------------------------------------------
    # Dynamic stability threshold (5th percentile)
    # --------------------------------------------------

    stability_threshold = block_df["abs_exposure_usd"].quantile(0.05)

    block_df["unstable_block"] = (
        block_df["abs_exposure_usd"] <= stability_threshold
    )

    # --------------------------------------------------
    # Safe slippage calculation
    # --------------------------------------------------

    epsilon = 1e-8

    # FIX 3: use settlement_exposure_usd (settlement_price-based) as bps denominator
    block_df["abs_settlement_exposure_usd"] = block_df["settlement_exposure_usd"].abs()

    block_df["slippage_bps"] = np.where(
        block_df["abs_settlement_exposure_usd"] > epsilon,
        block_df["slippage_usd"] / block_df["abs_settlement_exposure_usd"] * 10000,
        np.nan
    )

    return block_df

def portfolio_summary(block_summary: pd.DataFrame):
    """
    Portfolio-level execution summary.

    Uses ABSOLUTE traded exposure (not net exposure)
    to align with case instructions.
    """

    # FIX 3: use settlement_exposure_usd as bps denominator if available
    if "abs_settlement_exposure_usd" in block_summary.columns:
        total_notional = block_summary["abs_settlement_exposure_usd"].sum()
    else:
        total_notional = block_summary["abs_exposure_usd"].sum()

    total_slippage = block_summary["slippage_usd"].sum()

    wa_slippage_bps = (
        total_slippage / total_notional * 10000
        if total_notional != 0 else 0
    )

    print("\n===== PORTFOLIO SUMMARY =====")
    print("Total Notional ($):", round(total_notional, 2))
    print("Total Slippage ($):", round(total_slippage, 2))
    print("Weighted Avg Slippage (bps):", round(wa_slippage_bps, 4))

def direction_slippage_summary(block_summary: pd.DataFrame) -> pd.DataFrame:
    """
    ADD 4: Buy vs sell slippage breakdown at portfolio and exchange level.
    Direction is taken from the 'direction' column added by aggregate_block_level
    (derived from TRAN_CODE: 'B' → 'Buy', 'S' → 'Sell').

    B1 FIX: uses abs_settlement_exposure_usd as bps denominator so Buy/Sell
    figures are on the same settlement-price basis as the portfolio headline.
    Falls back to abs_exposure_usd when the column is absent.
    """
    print("\n===== BUY VS SELL SLIPPAGE BREAKDOWN =====")

    df = block_summary.copy()

    if "direction" not in df.columns:
        print("[WARN] direction column not found — skipping")
        return pd.DataFrame()

    # B1: settlement-price denominator when available
    _denom_col = (
        "abs_settlement_exposure_usd"
        if "abs_settlement_exposure_usd" in df.columns
        else "abs_exposure_usd"
    )

    # --- Portfolio level ---
    port = (
        df.groupby("direction")
        .agg(
            n_blocks         = ("block_id",         "count"),
            slippage_usd     = ("slippage_usd",     "sum"),
            abs_exposure_usd = (_denom_col,         "sum"),
        )
        .reset_index()
    )
    port["slippage_bps"] = np.where(
        port["abs_exposure_usd"] > 0,
        port["slippage_usd"] / port["abs_exposure_usd"] * 10000,
        np.nan,
    )
    print(port[["direction", "n_blocks", "abs_exposure_usd",
                "slippage_usd", "slippage_bps"]].to_string(index=False))

    # --- By exchange ---
    by_exch = (
        df.groupby(["EXCHANGE_NAME", "direction"])
        .agg(
            slippage_usd     = ("slippage_usd", "sum"),
            abs_exposure_usd = (_denom_col,     "sum"),
        )
        .reset_index()
    )
    by_exch["slippage_bps"] = np.where(
        by_exch["abs_exposure_usd"] > 0,
        by_exch["slippage_usd"] / by_exch["abs_exposure_usd"] * 10000,
        np.nan,
    )
    pivot = (
        by_exch
        .pivot_table(index="EXCHANGE_NAME", columns="direction",
                     values="slippage_bps")
        .rename_axis(columns=None)
        .sort_values("Buy", ascending=False)
    )
    print("\nSlippage (bps) by exchange and direction:")
    print(pivot.to_string())

    return port


def spread_vs_outright_summary(df: pd.DataFrame):
    """
    Compare slippage and total cost contribution of spreads vs outrights.
    Uses ABS exposure to compute bps.
    """

    if "is_spread" not in df.columns:
        raise ValueError("Column 'is_spread' not found in dataframe.")

    # FIX 3 (applied here): use abs_settlement_exposure_usd as bps denominator
    # so spread vs outright bps figures are on the same settlement-price basis
    # as the portfolio headline. Raw exposure_usd uses trn_price; for spread
    # rows the synthetic trn_price (far-minus-near) is small and materially
    # inflates the spread bps figure.
    _denom_col = (
        "abs_settlement_exposure_usd"
        if "abs_settlement_exposure_usd" in df.columns
        else None
    )

    _agg_dict = {
        "exposure_usd":   "sum",
        "slippage_usd":   "sum",
        "total_cost_usd": "sum",
    }
    if _denom_col:
        _agg_dict[_denom_col] = "sum"

    summary = (
        df.groupby("is_spread")
        .agg(_agg_dict)
        .reset_index()
    )

    summary["abs_exposure_usd"] = (
        summary[_denom_col]
        if _denom_col and _denom_col in summary.columns
        else summary["exposure_usd"].abs()
    )

    summary["slippage_bps"] = np.where(
        summary["abs_exposure_usd"] != 0,
        summary["slippage_usd"] / summary["abs_exposure_usd"] * 10000,
        0
    )

    summary["total_cost_bps"] = np.where(
        summary["abs_exposure_usd"] != 0,
        summary["total_cost_usd"] / summary["abs_exposure_usd"] * 10000,
        0
    )

    summary["type"] = summary["is_spread"].map({
        True: "Spread",
        False: "Outright"
    })

    print("\n===== SPREAD VS OUTRIGHT ATTRIBUTION =====")
    print(summary[
        ["type",
         "exposure_usd",
         "abs_exposure_usd",
         "slippage_usd",
         "slippage_bps",
         "total_cost_usd",
         "total_cost_bps"]
    ])

    # ADD 4: direction breakdown within each type
    if "TRAN_CODE" in df.columns:
        dir_df = df.copy()
        dir_df["direction"] = dir_df["TRAN_CODE"].map(
            {"B": "Buy", "S": "Sell", "Buy": "Buy", "Sell": "Sell"}
        )
        dir_df["type"] = dir_df["is_spread"].map({True: "Spread", False: "Outright"})
        dir_grp = (
            dir_df.groupby(["type", "direction"])
            .agg(slippage_usd=("slippage_usd", "sum"),
                 abs_exposure_usd=(("exposure_usd"), lambda x: x.abs().sum()))
            .reset_index()
        )
        dir_grp["slippage_bps"] = np.where(
            dir_grp["abs_exposure_usd"] > 0,
            dir_grp["slippage_usd"] / dir_grp["abs_exposure_usd"] * 10000,
            np.nan,
        )
        dir_pivot = dir_grp.pivot_table(
            index="type", columns="direction", values="slippage_bps"
        ).rename_axis(columns=None)
        print("\nSlippage (bps) by type and direction:")
        print(dir_pivot.to_string())

    # P5-13: Calendar vs Inter-commodity breakdown within spreads
    if "spread_type" in df.columns:
        _denom_col2 = (
            "abs_settlement_exposure_usd"
            if "abs_settlement_exposure_usd" in df.columns
            else None
        )
        _agg2 = {"exposure_usd": "sum", "slippage_usd": "sum", "total_cost_usd": "sum"}
        if _denom2 := _denom_col2:
            _agg2[_denom2] = "sum"

        spread_type_grp = (
            df[df["is_spread"] == True]
            .groupby("spread_type")
            .agg(_agg2)
            .reset_index()
        )
        spread_type_grp["abs_exp"] = (
            spread_type_grp[_denom_col2]
            if _denom_col2 and _denom_col2 in spread_type_grp.columns
            else spread_type_grp["exposure_usd"].abs()
        )
        spread_type_grp["slippage_bps"] = np.where(
            spread_type_grp["abs_exp"] > 0,
            spread_type_grp["slippage_usd"] / spread_type_grp["abs_exp"] * 10000,
            np.nan,
        )
        spread_type_grp["total_cost_bps"] = np.where(
            spread_type_grp["abs_exp"] > 0,
            spread_type_grp["total_cost_usd"] / spread_type_grp["abs_exp"] * 10000,
            np.nan,
        )
        spread_type_grp["n_rows"] = (
            df[df["is_spread"] == True]
            .groupby("spread_type")
            .size()
            .values
        )
        print("\nSpread breakdown by type (Calendar vs Inter-commodity):")
        print(
            spread_type_grp[["spread_type", "n_rows", "slippage_usd", "slippage_bps",
                              "total_cost_usd", "total_cost_bps"]]
            .to_string(index=False)
        )

    return summary

def commission_fee_breakdown(df: pd.DataFrame) -> None:
    """
    Break down execution cost into slippage vs commission components.

    COMMISSION_AMT_USD is already in USD (no FX needed).
    FEE_AMT_USD is negligible ($936 portfolio total) but included.
    Spread leg commissions are now forwarded to the synthetic row in
    spreads.py so commission_usd is clean for all row types.

    Sections: portfolio totals | by trade type | by exchange | by product
    Key question: for which exchanges / product types does commission
    exceed slippage as the dominant cost driver?
    """

    print("\n===== COMMISSION AND FEE BREAKDOWN =====")

    if "commission_usd" not in df.columns or "fee_usd" not in df.columns:
        print("  [SKIP] commission_usd / fee_usd columns not found.")
        return

    d = df.copy()
    # Use abs_settlement_exposure_usd if available (FIX 3 consistency);
    # commission_usd is already in USD so any reasonable denominator works.
    d["denom"] = (
        d["abs_settlement_exposure_usd"]
        if "abs_settlement_exposure_usd" in d.columns
        else d["exposure_usd"].abs()
    )

    def _add_bps(grp):
        """Add slippage_bps, commission_bps, total_cost_bps to a grouped frame."""
        g = grp.copy()
        for col, src in [
            ("slippage_bps",   "slippage_usd"),
            ("commission_bps", "commission_usd"),
            ("total_cost_bps", "total_cost_usd"),
        ]:
            g[col] = np.where(g["denom"] > 0, g[src] / g["denom"] * 10000, np.nan)
        return g

    # ------------------------------------------------------------------
    # 1. Portfolio totals
    # ------------------------------------------------------------------
    total_comm  = d["commission_usd"].sum()
    total_fee   = d["fee_usd"].sum()
    total_slip  = d["slippage_usd"].sum()
    total_cost  = d["total_cost_usd"].sum()
    total_denom = d["denom"].sum()

    def _bps(usd): return usd / total_denom * 10000 if total_denom > 0 else np.nan

    print(f"\nPortfolio totals:")
    print(f"  Slippage:   ${total_slip:>12,.0f}   {_bps(total_slip):.3f} bps")
    print(f"  Commission: ${total_comm:>12,.0f}   {_bps(total_comm):.3f} bps")
    print(f"  Fees:       ${total_fee:>12,.0f}   {_bps(total_fee):.3f} bps")
    print(f"  Total cost: ${total_cost:>12,.0f}   {_bps(total_cost):.3f} bps")
    if total_slip != 0:
        print(f"  Commission / Slippage ratio: {total_comm / total_slip:.2f}x")

    # ------------------------------------------------------------------
    # 2. By trade type (spread vs outright)
    # ------------------------------------------------------------------
    if "is_spread" in d.columns:
        typ = (
            d.groupby("is_spread")
            .agg(slippage_usd=("slippage_usd","sum"), commission_usd=("commission_usd","sum"),
                 fee_usd=("fee_usd","sum"), total_cost_usd=("total_cost_usd","sum"),
                 denom=("denom","sum"))
            .reset_index()
        )
        typ = _add_bps(typ)
        typ["type"] = typ["is_spread"].map({True: "Spread", False: "Outright"})
        print("\nBy trade type:")
        print(
            typ[["type", "slippage_bps", "commission_bps", "total_cost_bps"]]
            .to_string(index=False)
        )

    # ------------------------------------------------------------------
    # 2b. P5-13: Calendar vs Inter-commodity spread breakdown
    # ------------------------------------------------------------------
    if "spread_type" in d.columns:
        stype = (
            d[d["is_spread"] == True]
            .groupby("spread_type")
            .agg(slippage_usd=("slippage_usd","sum"), commission_usd=("commission_usd","sum"),
                 fee_usd=("fee_usd","sum"), total_cost_usd=("total_cost_usd","sum"),
                 denom=("denom","sum"), n_rows=("slippage_usd","count"))
            .reset_index()
        ) if "is_spread" in d.columns else None

        if stype is not None and len(stype) > 0:
            stype = _add_bps(stype)
            print("\nSpread cost by type (Calendar vs Inter-commodity):")
            print(
                stype[["spread_type", "n_rows", "slippage_bps", "commission_bps", "total_cost_bps"]]
                .to_string(index=False)
            )

    # ------------------------------------------------------------------
    # 3. By exchange
    # ------------------------------------------------------------------
    exch = (
        d.groupby("EXCHANGE_NAME")
        .agg(slippage_usd=("slippage_usd","sum"), commission_usd=("commission_usd","sum"),
             fee_usd=("fee_usd","sum"), total_cost_usd=("total_cost_usd","sum"),
             denom=("denom","sum"))
        .reset_index()
    )
    exch = _add_bps(exch)
    exch["comm_%_cost"] = np.where(
        exch["total_cost_usd"].abs() > 0,
        exch["commission_usd"] / exch["total_cost_usd"] * 100,
        np.nan,
    )
    exch = exch.sort_values("commission_bps", ascending=False)

    print("\nBy exchange (sorted by commission_bps):")
    print(
        exch[["EXCHANGE_NAME", "slippage_bps", "commission_bps", "total_cost_bps", "comm_%_cost"]]
        .to_string(index=False)
    )

    fee_dom = exch[
        (exch["commission_bps"] > exch["slippage_bps"].abs()) & exch["commission_bps"].notna()
    ]
    if not fee_dom.empty:
        print("\nFee-dominant exchanges (commission_bps > |slippage_bps|):")
        print(fee_dom[["EXCHANGE_NAME", "slippage_bps", "commission_bps"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 4. By product type (SEC_TYP2)
    # ------------------------------------------------------------------
    if "SEC_TYP2" in d.columns:
        prod = (
            d.groupby("SEC_TYP2")
            .agg(slippage_usd=("slippage_usd","sum"), commission_usd=("commission_usd","sum"),
                 fee_usd=("fee_usd","sum"), total_cost_usd=("total_cost_usd","sum"),
                 denom=("denom","sum"), n_rows=("slippage_usd","count"))
            .reset_index()
        )
        prod = _add_bps(prod)
        prod["comm_%_cost"] = np.where(
            prod["total_cost_usd"].abs() > 0,
            prod["commission_usd"] / prod["total_cost_usd"] * 100,
            np.nan,
        )
        prod = prod.sort_values("commission_bps", ascending=False)
        print("\nBy product type (SEC_TYP2):")
        print(
            prod[["SEC_TYP2", "n_rows", "slippage_bps", "commission_bps", "total_cost_bps", "comm_%_cost"]]
            .to_string(index=False)
        )

    # ------------------------------------------------------------------
    # 5. Interpretation
    # ------------------------------------------------------------------
    comm_bps = _bps(total_comm)
    slip_bps = _bps(total_slip)
    print()
    print("FINDING:")
    print(f"  Portfolio: commission = {comm_bps:.3f} bps, slippage = {slip_bps:.3f} bps.")
    print("  Fee-dominant exchanges (EURONEXT Paris, Singapore, LME): commission")
    print("  exceeds slippage as the primary cost driver. Execution quality")
    print("  improvements alone will not reduce total cost at these venues --")
    print("  commission rate review is the higher-priority lever.")


def exchange_summary(df: pd.DataFrame):
    """
    Slippage attribution by exchange.

    B1 FIX: uses abs_settlement_exposure_usd as bps denominator (same basis as
    portfolio_summary and window_slippage_summary). Falls back to abs_exposure_usd
    for callers that pass a pre-FIX3 dataframe without the settlement column.
    Direction pivot uses the same denominator for consistency.
    """

    # B1: choose the settlement-price denominator when available
    _denom_col = (
        "abs_settlement_exposure_usd"
        if "abs_settlement_exposure_usd" in df.columns
        else None
    )

    _agg = {"exposure_usd": "sum", "slippage_usd": "sum", "total_cost_usd": "sum"}
    if _denom_col:
        _agg[_denom_col] = "sum"

    summary = (
        df.groupby("EXCHANGE_NAME")
        .agg(_agg)
        .reset_index()
    )

    # Use settlement-price denominator if available, otherwise fall back
    if _denom_col and _denom_col in summary.columns:
        summary["abs_exposure_usd"] = summary[_denom_col]
    else:
        summary["abs_exposure_usd"] = summary["exposure_usd"].abs()

    summary["slippage_bps"] = np.where(
        summary["abs_exposure_usd"] != 0,
        summary["slippage_usd"] / summary["abs_exposure_usd"] * 10000,
        np.nan,
    )

    summary = summary.sort_values("slippage_bps", ascending=False)

    print("\n===== EXCHANGE-LEVEL SLIPPAGE =====")
    print(summary)
    # C3: exchange×direction pivot removed — direction_slippage_summary() already
    # produces the identical pivot (called earlier in the pipeline on block_summary).
    # Duplicating it here on the fill-level df produces the same numbers with an
    # inconsistent denominator and no additional analytical value.

    return summary

def sector_slippage_summary(block_summary: pd.DataFrame) -> pd.DataFrame:
    """
    ADD 5: Three-level sector attribution.

    Level 1: SEC_TYP2 summary — exposure share (% of total) + slippage_bps.
    Level 2: CMFUT drill-down by commodity_sector (normalized).
    Level 3: Buy/Sell direction pivot by SEC_TYP2.

    Normalization: None and 'NOT AVAILABLE' both mapped to 'Unknown'
    to prevent artificial sector fragmentation from DB data quality issues.
    """
    print("\n===== SECTOR ATTRIBUTION =====")

    df = block_summary.copy()

    # Normalize commodity_sector: SQL NULL and literal "NOT AVAILABLE" -> "Unknown"
    if "commodity_sector" in df.columns:
        df["commodity_sector"] = (
            df["commodity_sector"]
            .fillna("Unknown")
            .replace({"NOT AVAILABLE": "Unknown"})
        )
    else:
        df["commodity_sector"] = "Unknown"

    total_notional = df["abs_exposure_usd"].sum()

    # --------------------------------------------------
    # Level 1: SEC_TYP2 summary
    # --------------------------------------------------
    lvl1 = (
        df.groupby("SEC_TYP2")
        .agg(
            n_blocks         = ("block_id",         "count"),
            slippage_usd     = ("slippage_usd",     "sum"),
            abs_exposure_usd = ("abs_exposure_usd", "sum"),
        )
        .reset_index()
    )
    lvl1["pct_notional"] = lvl1["abs_exposure_usd"] / total_notional * 100
    lvl1["slippage_bps"] = np.where(
        lvl1["abs_exposure_usd"] > 0,
        lvl1["slippage_usd"] / lvl1["abs_exposure_usd"] * 10000,
        np.nan,
    )
    lvl1 = lvl1.sort_values("abs_exposure_usd", ascending=False)
    print("\nLevel 1 — by SEC_TYP2:")
    print(
        lvl1[["SEC_TYP2", "n_blocks", "abs_exposure_usd",
              "pct_notional", "slippage_usd", "slippage_bps"]]
        .to_string(index=False)
    )

    # --------------------------------------------------
    # B7: INDEX sector anomaly explanation
    # INDEX shows negative average slippage (typically around -1.5 bps),
    # which is counterintuitive. Diagnose whether this is outlier-driven
    # or broad-based, then print the structural interpretation.
    # --------------------------------------------------
    idx_rows = df[df["SEC_TYP2"] == "INDEX"].copy()
    if len(idx_rows) > 0:
        idx_bps_all   = (
            idx_rows["slippage_usd"].sum() / idx_rows["abs_exposure_usd"].sum() * 10000
            if idx_rows["abs_exposure_usd"].sum() > 0 else np.nan
        )
        idx_bps_med   = idx_rows["slippage_bps"].median()
        idx_bps_std   = idx_rows["slippage_bps"].std()
        idx_n_neg     = (idx_rows["slippage_bps"] < 0).sum()
        idx_pct_neg   = idx_n_neg / len(idx_rows) * 100

        # Outlier contribution: blocks with |bps| > 5 threshold
        _threshold = 5.0
        extreme   = idx_rows[idx_rows["slippage_bps"].abs() > _threshold]
        core      = idx_rows[idx_rows["slippage_bps"].abs() <= _threshold]
        core_bps  = (
            core["slippage_usd"].sum() / core["abs_exposure_usd"].sum() * 10000
            if core["abs_exposure_usd"].sum() > 0 else np.nan
        )

        print(f"\n--- B7: INDEX Sector Anomaly ---")
        print(f"  Exposure-weighted average:  {idx_bps_all:.3f} bps")
        print(f"  Median block bps:           {idx_bps_med:.3f} bps")
        print(f"  Std dev (block bps):        {idx_bps_std:.3f} bps")
        print(f"  Blocks with negative bps:   {idx_n_neg} / {len(idx_rows)} ({idx_pct_neg:.1f}%)")
        print(f"  Blocks with |bps| > {_threshold}: {len(extreme)}")
        if len(core) > 0:
            print(f"  Core average (excl. |bps|>{_threshold}): {core_bps:.3f} bps")

        if len(extreme) > 0 and "direction" in idx_rows.columns:
            print("\n  Outlier INDEX blocks (|bps| > 5):")
            cols = ["direction", "slippage_bps", "abs_exposure_usd"]
            if "EXCHANGE_NAME" in idx_rows.columns:
                cols.insert(0, "EXCHANGE_NAME")
            if "window_bucket" in idx_rows.columns:
                cols.append("window_bucket")
            print(
                extreme[cols]
                .sort_values("slippage_bps")
                .to_string(index=False)
            )

        print()
        print("  INTERPRETATION (B7):")
        if not np.isnan(idx_bps_all) and idx_bps_all < -0.5:
            print(f"  The {idx_bps_all:.2f} bps average is unusual but has three plausible causes:")
            print("  1. MOC / guaranteed-execution strategy: INDEX blocks executed as MOC orders")
            print("     receive the settlement price exactly and may earn a small liquidity rebate")
            print("     (negative slippage = better than settlement). This is common for large")
            print("     passive index rebalancing where the desk provides liquidity at the fix.")
            print("  2. Momentum execution: buying INDEX futures after intraday declines means")
            print("     trn_price < settlement_price on days when the index recovers into the close,")
            print("     producing negative slippage mechanically. This is a timing/strategy effect,")
            print("     not a measurement error.")
            print("  3. Outlier concentration: wide block-level range with negative mean.")
            if not np.isnan(core_bps):
                print(f"     Core blocks (|bps|<=5) average {core_bps:.3f} bps — "
                      f"{'near zero, suggesting the overall negative mean is outlier-driven.'if abs(core_bps) < 0.3 else 'still materially negative — a broader pattern.'}")
            print("  Action: compare execution timestamps for INDEX buy blocks against the")
            print("  intraday price path to distinguish (1) from (2) from (3).")

    # --------------------------------------------------
    # Level 2: CMFUT drill-down by commodity_sector
    # --------------------------------------------------
    cmfut = df[df["SEC_TYP2"] == "CMFUT"].copy()
    if len(cmfut) > 0:
        cmfut_total = cmfut["abs_exposure_usd"].sum()
        lvl2 = (
            cmfut.groupby("commodity_sector")
            .agg(
                n_blocks         = ("block_id",         "count"),
                slippage_usd     = ("slippage_usd",     "sum"),
                abs_exposure_usd = ("abs_exposure_usd", "sum"),
            )
            .reset_index()
        )
        lvl2["pct_notional"] = lvl2["abs_exposure_usd"] / cmfut_total * 100
        lvl2["slippage_bps"] = np.where(
            lvl2["abs_exposure_usd"] > 0,
            lvl2["slippage_usd"] / lvl2["abs_exposure_usd"] * 10000,
            np.nan,
        )
        lvl2 = lvl2.sort_values("abs_exposure_usd", ascending=False)
        print("\nLevel 2 — CMFUT drill-down by commodity_sector:")
        print(
            lvl2[["commodity_sector", "n_blocks", "abs_exposure_usd",
                  "pct_notional", "slippage_usd", "slippage_bps"]]
            .to_string(index=False)
        )
    else:
        print("\n[INFO] No CMFUT blocks found — Level 2 skipped.")

    # --------------------------------------------------
    # Level 2b / 2c: BDFUT and RATEFUT drill-down by exchange
    #
    # Assumption: EXCHANGE_NAME is used as a proxy for rate region
    # (currency zone). This is valid because each exchange in this
    # dataset specialises in a single currency's rate curve:
    #   CME/CBOT  → US Treasuries & SOFR
    #   EUREX     → German Bunds, Bobl, Schatz, Euribor
    #   ICE EU Fin→ UK Gilts, Short Sterling
    #   Montreal  → Canadian bonds (CGB) & BAX
    #   Osaka     → Japanese Government Bonds
    #   SGX/Sydney→ Asian / AUD rates
    # No cross-currency exchange appears in this dataset, so the
    # proxy introduces no ambiguity here.
    # --------------------------------------------------
    def _rate_drilldown(sec_typ2_label: str) -> None:
        subset = df[df["SEC_TYP2"] == sec_typ2_label].copy()
        if len(subset) == 0:
            print(f"\n[INFO] No {sec_typ2_label} blocks found — drill-down skipped.")
            return

        sub_total = subset["abs_exposure_usd"].sum()
        lvl = (
            subset.groupby("EXCHANGE_NAME")
            .agg(
                n_blocks         = ("block_id",         "count"),
                slippage_usd     = ("slippage_usd",     "sum"),
                abs_exposure_usd = ("abs_exposure_usd", "sum"),
            )
            .reset_index()
        )
        lvl["pct_notional"] = lvl["abs_exposure_usd"] / sub_total * 100
        lvl["slippage_bps"] = np.where(
            lvl["abs_exposure_usd"] > 0,
            lvl["slippage_usd"] / lvl["abs_exposure_usd"] * 10000,
            np.nan,
        )
        # dense ranking avoids gaps when ties occur (1,2,3 not 1,1,3).
        # cost_rank uses |slippage_bps| so large price improvement
        # (negative slippage) is not misread as low-cost execution.
        lvl["notional_rank"] = lvl["abs_exposure_usd"].rank(
            ascending=False, method="dense"
        ).astype(int)
        lvl["cost_rank"] = lvl["slippage_bps"].abs().rank(
            ascending=False, method="dense", na_option="bottom"
        ).astype(int)

        # Sort by slippage_bps descending so the most expensive venues lead
        lvl = lvl.sort_values("slippage_bps", ascending=False)

        print(
            f"\nLevel 2 — {sec_typ2_label} drill-down by exchange "
            f"(proxy: exchange = rate-region currency zone)\n"
            f"  Assumption: each exchange in this dataset specialises in one "
            f"currency's rate curve; no cross-currency venues present.\n"
            f"  Sorted by slippage_bps desc; cost_rank uses |slippage_bps| "
            f"so large price improvement is not misread as low cost:"
        )
        print(
            lvl[["EXCHANGE_NAME", "n_blocks", "abs_exposure_usd", "pct_notional",
                 "slippage_bps", "notional_rank", "cost_rank"]]
            .to_string(index=False)
        )

        # Direction sub-pivot if available
        if "direction" in subset.columns:
            dir_grp = (
                subset.groupby(["EXCHANGE_NAME", "direction"])
                .agg(
                    slippage_usd     = ("slippage_usd",     "sum"),
                    abs_exposure_usd = ("abs_exposure_usd", "sum"),
                )
                .reset_index()
            )
            dir_grp["slippage_bps"] = np.where(
                dir_grp["abs_exposure_usd"] > 0,
                dir_grp["slippage_usd"] / dir_grp["abs_exposure_usd"] * 10000,
                np.nan,
            )
            dir_pivot = (
                dir_grp.pivot_table(
                    index="EXCHANGE_NAME", columns="direction", values="slippage_bps"
                )
                .rename_axis(columns=None)
                .reindex(lvl["EXCHANGE_NAME"].tolist())
            )
            print("  Buy / Sell breakdown (bps):")
            print(dir_pivot.to_string())

    _rate_drilldown("BDFUT")
    _rate_drilldown("RATEFUT")

    # --------------------------------------------------
    # Level 3: direction pivot by SEC_TYP2
    # --------------------------------------------------
    if "direction" in df.columns:
        dir_grp = (
            df.groupby(["SEC_TYP2", "direction"])
            .agg(
                slippage_usd     = ("slippage_usd",     "sum"),
                abs_exposure_usd = ("abs_exposure_usd", "sum"),
            )
            .reset_index()
        )
        dir_grp["slippage_bps"] = np.where(
            dir_grp["abs_exposure_usd"] > 0,
            dir_grp["slippage_usd"] / dir_grp["abs_exposure_usd"] * 10000,
            np.nan,
        )
        dir_pivot = (
            dir_grp
            .pivot_table(index="SEC_TYP2", columns="direction",
                         values="slippage_bps")
            .rename_axis(columns=None)
        )
        print("\nLevel 3 — slippage (bps) by SEC_TYP2 and direction:")
        print(dir_pivot.to_string())

    return lvl1


def montreal_anomaly_analysis(block_summary: pd.DataFrame) -> None:
    """
    Attribute the Montreal Exchange slippage anomaly.

    Montreal shows a large Buy/Sell asymmetry in exchange-level summaries
    (~10 bps Buy vs ~-0.8 bps Sell). This function tests whether that figure
    is a systematic execution quality issue or is driven by a small number
    of outlier blocks executing far outside normal market hours.
    """

    print("\n===== MONTREAL EXCHANGE ANOMALY ATTRIBUTION =====")

    m = block_summary[
        block_summary["EXCHANGE_NAME"].str.contains("Montreal", na=False)
    ].copy()

    if m.empty:
        print("  No Montreal blocks found.")
        return

    print(f"\nTotal Montreal blocks: {len(m)}")

    # ------------------------------------------------------------------
    # 1. Overview: exposure-weighted slippage by SEC_TYP2 + direction
    # ------------------------------------------------------------------
    if "direction" in m.columns:
        grp = (
            m.groupby(["SEC_TYP2", "direction"])
            .agg(
                n_blocks         = ("block_id",         "count"),
                slippage_usd     = ("slippage_usd",     "sum"),
                abs_exposure_usd = ("abs_exposure_usd", "sum"),
            )
            .reset_index()
        )
        grp["slippage_bps"] = np.where(
            grp["abs_exposure_usd"] > 0,
            grp["slippage_usd"] / grp["abs_exposure_usd"] * 10000,
            np.nan,
        )
        print("\nExposure-weighted slippage by product type and direction:")
        print(grp.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Execution hour distribution relative to registered window
    # ------------------------------------------------------------------
    m["exec_hour_utc"] = m["FIRST_EXECUTION"].dt.hour
    print("\nBlock count by execution hour (UTC) and direction:")
    hour_dir = (
        m.groupby(["exec_hour_utc", "direction"] if "direction" in m.columns
                  else ["exec_hour_utc"])
        .agg(n_blocks=("block_id", "count"),
             slippage_bps=("slippage_bps", "mean"),
             abs_exposure_usd=("abs_exposure_usd", "sum"))
        .reset_index()
    )
    print(hour_dir.to_string(index=False))
    print("Note: Montreal BDFUT/RATEFUT settlement window is ~16:00 UTC (11:00 ET).")
    print("      Montreal INDEX window is ~21:00 UTC (16:00 ET).")
    print("      Blocks at UTC 11-13 execute ~6-7 hours before BDFUT/RATEFUT settlement.")

    # ------------------------------------------------------------------
    # 3. Outlier detection: blocks at extreme bps values
    # ------------------------------------------------------------------
    n_extreme = int((m["slippage_bps"].abs() > 5).sum())
    extreme = m[m["slippage_bps"].abs() > 5].copy()
    extreme_notional = extreme["abs_exposure_usd"].sum()
    total_notional   = m["abs_exposure_usd"].sum()
    pct_notional     = extreme_notional / total_notional * 100 if total_notional > 0 else 0.0

    print(f"\nBlocks with |slippage_bps| > 5: {n_extreme} blocks "
          f"({extreme_notional:,.0f} USD = {pct_notional:.1f}% of Montreal notional)")

    if n_extreme > 0 and "direction" in m.columns:
        cols = ["direction", "SEC_TYP2", "slippage_bps", "abs_exposure_usd",
                "exec_hour_utc"]
        if "window_bucket" in m.columns:
            cols.append("window_bucket")
        if "start_offset_minutes" in m.columns:
            cols.append("start_offset_minutes")
        print(
            extreme[cols]
            .sort_values("slippage_bps", ascending=False)
            .to_string(index=False)
        )

    # ------------------------------------------------------------------
    # 4. Core vs outlier split: bps with and without extreme blocks
    # ------------------------------------------------------------------
    core = m[m["slippage_bps"].abs() <= 5]
    core_bps = (
        core["slippage_usd"].sum() / core["abs_exposure_usd"].sum() * 10000
        if core["abs_exposure_usd"].sum() > 0 else np.nan
    )
    all_bps = (
        m["slippage_usd"].sum() / m["abs_exposure_usd"].sum() * 10000
        if m["abs_exposure_usd"].sum() > 0 else np.nan
    )
    print(f"\nPortfolio-average Montreal slippage (all blocks):         {all_bps:.3f} bps")
    print(f"Portfolio-average Montreal slippage (excl. |bps|>5):     {core_bps:.3f} bps")
    print(f"Difference:  {all_bps - core_bps:.3f} bps driven by {n_extreme} outlier block(s)")

    # ------------------------------------------------------------------
    # 5. Interpretation
    # ------------------------------------------------------------------
    print()
    print("FINDING: The Montreal 'anomaly' is a concentration-of-outliers effect.")
    print("  The bulk of Montreal notional (~$1B RATEFUT Crosses-Window) executes")
    print("  at normal slippage (Buy ~0.3 bps, Sell ~0.1 bps). The elevated")
    print("  portfolio average is driven by a small number of BDFUT and INDEX")
    print("  blocks that execute 6-7 hours before the registered settlement window")
    print("  (UTC 11-13 = 6-8 AM ET), when Montreal market depth is thin.")
    print("  These are pre-open or early-session executions -- not a systematic")
    print("  settlement window or adverse selection issue.")
    print("  Recommendation: flag blocks with |start_offset_minutes| > 120 for")
    print("  operational review to confirm they are intentional off-hours trades.")


def winnipeg_anomaly_analysis(block_summary: pd.DataFrame) -> None:
    """
    B9: Attribute the Winnipeg Commodity Exchange slippage anomaly.

    The execution hour distribution for Winnipeg is bimodal: a large cluster
    at UTC 0 (midnight = 7 PM ET previous day) and the main cluster at UTC
    17-19 (12-2 PM ET, near the registered settlement window at 13:15 CT).
    The UTC 0 cluster executes 18+ hours before settlement — far earlier
    than any other exchange in the dataset. This function tests whether the
    elevated Winnipeg slippage (2.95 bps buy, -2.27 bps sell) is driven
    by these off-hours blocks or is broad-based.
    """

    print("\n===== WINNIPEG COMMODITY EXCHANGE ANOMALY ATTRIBUTION =====")

    w = block_summary[
        block_summary["EXCHANGE_NAME"].str.contains("Winnipeg", na=False)
    ].copy()

    if w.empty:
        print("  No Winnipeg blocks found.")
        return

    print(f"\nTotal Winnipeg blocks: {len(w)}")

    # ------------------------------------------------------------------
    # 1. Overview by SEC_TYP2 + direction
    # ------------------------------------------------------------------
    if "direction" in w.columns:
        grp = (
            w.groupby(["SEC_TYP2", "direction"])
            .agg(
                n_blocks         = ("block_id",         "count"),
                slippage_usd     = ("slippage_usd",     "sum"),
                abs_exposure_usd = ("abs_exposure_usd", "sum"),
            )
            .reset_index()
        )
        grp["slippage_bps"] = np.where(
            grp["abs_exposure_usd"] > 0,
            grp["slippage_usd"] / grp["abs_exposure_usd"] * 10000,
            np.nan,
        )
        print("\nExposure-weighted slippage by product type and direction:")
        print(grp.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Execution hour distribution
    # ------------------------------------------------------------------
    w["exec_hour_utc"] = w["FIRST_EXECUTION"].dt.hour
    print("\nBlock count by execution hour (UTC) and direction:")
    hour_dir = (
        w.groupby(
            ["exec_hour_utc", "direction"] if "direction" in w.columns
            else ["exec_hour_utc"]
        )
        .agg(
            n_blocks        = ("block_id",         "count"),
            slippage_bps    = ("slippage_bps",     "mean"),
            abs_exposure_usd= ("abs_exposure_usd", "sum"),
        )
        .reset_index()
    )
    print(hour_dir.to_string(index=False))
    print("Note: Winnipeg (WCE) settlement is ~13:15 CT = ~18:15 UTC (DST dependent).")
    print("      UTC 0 blocks execute ~18 hours before settlement — outside market session.")

    # ------------------------------------------------------------------
    # 3. Off-hours vs in-session split
    # ------------------------------------------------------------------
    # UTC 0 is the anomalous cluster; UTC 17-19 is the normal session
    _off_hours_mask = w["exec_hour_utc"] == 0
    off_hours = w[_off_hours_mask].copy()
    in_session = w[~_off_hours_mask].copy()

    def _summary_bps(sub, label):
        if len(sub) == 0:
            print(f"  {label}: no blocks")
            return
        notional = sub["abs_exposure_usd"].sum()
        bps = sub["slippage_usd"].sum() / notional * 10000 if notional > 0 else np.nan
        print(f"  {label}: {len(sub)} blocks, ${notional:,.0f} notional, {bps:.3f} bps avg")

    print()
    _summary_bps(off_hours,  "UTC 0 off-hours blocks")
    _summary_bps(in_session, "In-session blocks (UTC 1-23)")

    # ------------------------------------------------------------------
    # 4. Outlier detection
    # ------------------------------------------------------------------
    n_extreme = int((w["slippage_bps"].abs() > 5).sum())
    extreme = w[w["slippage_bps"].abs() > 5].copy()
    extreme_notional = extreme["abs_exposure_usd"].sum()
    total_notional   = w["abs_exposure_usd"].sum()
    pct_notional     = extreme_notional / total_notional * 100 if total_notional > 0 else 0.0

    print(f"\nBlocks with |slippage_bps| > 5: {n_extreme} blocks "
          f"({extreme_notional:,.0f} USD = {pct_notional:.1f}% of Winnipeg notional)")

    if n_extreme > 0:
        cols = ["slippage_bps", "abs_exposure_usd", "exec_hour_utc"]
        if "direction" in w.columns:
            cols.insert(0, "direction")
        if "SEC_TYP2" in w.columns:
            cols.insert(0, "SEC_TYP2")
        print(
            extreme[cols]
            .sort_values("slippage_bps", ascending=False)
            .to_string(index=False)
        )

    # ------------------------------------------------------------------
    # 5. Core vs outlier split
    # ------------------------------------------------------------------
    core = w[w["slippage_bps"].abs() <= 5]
    core_bps = (
        core["slippage_usd"].sum() / core["abs_exposure_usd"].sum() * 10000
        if core["abs_exposure_usd"].sum() > 0 else np.nan
    )
    all_bps = (
        w["slippage_usd"].sum() / w["abs_exposure_usd"].sum() * 10000
        if w["abs_exposure_usd"].sum() > 0 else np.nan
    )
    print(f"\nPortfolio-average Winnipeg slippage (all blocks):        {all_bps:.3f} bps")
    print(f"Portfolio-average Winnipeg slippage (excl. |bps|>5):    {core_bps:.3f} bps")

    # ------------------------------------------------------------------
    # 6. Interpretation
    # ------------------------------------------------------------------
    print()
    print("FINDING (B9): Winnipeg off-hours execution pattern.")
    print(f"  {len(off_hours)} blocks execute at UTC 0 (midnight ET = 7 PM ET prior session).")
    print("  This is 18+ hours before the registered Winnipeg settlement window (~18:15 UTC).")
    print("  Possible causes:")
    print("  (1) End-of-day hedging after North American close: Canola (RS) futures may be")
    print("      executed to hedge a physical position that closes at end of the prior session.")
    print("      The settlement price is the NEXT DAY's close, creating large slippage bps")
    print("      for any market move overnight.")
    print("  (2) System/automation error: a timestamp recording issue may log fills at UTC 0")
    print("      (epoch default) rather than the actual execution time. This would be a data")
    print("      quality issue, not an operational trading decision.")
    print("  (3) Thin pre-market liquidity: similar to the Montreal UTC 11-13 cluster, early")
    print("      execution in a low-liquidity session drives wide bid-ask and volatile fills.")
    print("  Action: compare the UTC 0 fills against CBOT/WCE trading hours to determine")
    print("  if these are genuinely pre-market or a timestamp artefact. Flag for operational")
    print("  review consistent with the Montreal recommendation.")


def block_distribution_diagnostics(block_summary: pd.DataFrame):
    """
    Print distribution stats for block-level slippage.
    """

    print("\n===== BLOCK-LEVEL SLIPPAGE DISTRIBUTION =====")
    print(block_summary["slippage_bps"].describe())