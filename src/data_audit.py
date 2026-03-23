# This module audits the data we get from the database and performs sanity checks

## Import packages

from datetime import datetime

def inspect_time_series_prices(db_path: str):
    """
    Inspect whether we have time-series settlement prices
    beyond trade dates (i.e., multiple dates per sec_id).
    """

    import sqlite3
    import pandas as pd

    conn = sqlite3.connect(db_path)

    query = """
    SELECT 
        sec_id,
        COUNT(DISTINCT trade_dt) AS n_dates
    FROM sec_table_prices
    GROUP BY sec_id
    ORDER BY n_dates DESC
    LIMIT 10;
    """

    df = pd.read_sql_query(query, conn)
    conn.close()

    print("\n===== TIME SERIES PRICE INSPECTION =====")
    print(df)

    print("\nIf n_dates > 1 for many securities,")
    print("we have multi-day time series data.")

    
def inspect_database_schema(db_path: str):
    """
    Print all tables and their columns.
    """
    import sqlite3

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n===== DATABASE TABLES =====")

    cursor.execute("""
        SELECT name FROM sqlite_master
        WHERE type='table';
    """)
    tables = cursor.fetchall()

    for table in tables:
        table_name = table[0]
        print(f"\nTable: {table_name}")

        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()

        for col in columns:
            print(f"  - {col[1]} ({col[2]})")

    conn.close()

def inspect_trade_structure(df_trades):
    print("\n===== TRADE STRUCTURE AUDIT =====")

    print("\nTotal rows:", len(df_trades))
    print("Unique securities:", df_trades["sec_id"].nunique())
    print("Unique blocks:", df_trades["block_id"].nunique())
    print("Unique placements:", df_trades["PLACEMENT_ID"].nunique())

    print("\nDate range:")
    print("Min trade date:", df_trades["trade_dt"].min())
    print("Max trade date:", df_trades["trade_dt"].max())

    # ---------------------------------------------------
    # Execution duration stats
    # ---------------------------------------------------
    print("\nExecution duration stats:")
    duration = (
        df_trades["LAST_EXECUTION"] - df_trades["FIRST_EXECUTION"]
    ).dt.total_seconds() / 60

    print(duration.describe())

    # ---------------------------------------------------
    # Explicit timestamp integrity audit
    # ---------------------------------------------------
    total_rows = len(df_trades)

    missing_first = df_trades["FIRST_EXECUTION"].isna().sum()
    missing_last = df_trades["LAST_EXECUTION"].isna().sum()
    missing_both = (
        df_trades["FIRST_EXECUTION"].isna() &
        df_trades["LAST_EXECUTION"].isna()
    ).sum()

    print("\n===== RAW EXECUTION TIMESTAMP AUDIT =====")
    print(f"Missing FIRST_EXECUTION: {missing_first} "
          f"({missing_first / total_rows:.2%})")

    print(f"Missing LAST_EXECUTION:  {missing_last} "
          f"({missing_last / total_rows:.2%})")

    print(f"Both timestamps missing: {missing_both} "
          f"({missing_both / total_rows:.2%})")

def inspect_price_panel(df_prices):
    print("\n===== PRICE PANEL AUDIT =====")

    print("Unique securities:", df_prices["sec_id"].nunique())

    coverage = (
        df_prices.groupby("sec_id")
        .agg(
            n_obs=("trade_dt", "count"),
            first_date=("trade_dt", "min"),
            last_date=("trade_dt", "max")
        )
    )

    print("\nPanel coverage stats:")
    print(coverage["n_obs"].describe())

    print("\nTop securities by length:")
    print(coverage.sort_values("n_obs", ascending=False).head(10))

def inspect_price_gaps(df_prices):
    print("\n===== PRICE GAP AUDIT =====")

    df_prices = df_prices.sort_values(["sec_id", "trade_dt"])

    df_prices["date_diff"] = (
        df_prices.groupby("sec_id")["trade_dt"]
        .diff()
        .dt.days
    )

    print("\nGap distribution (days between prices):")
    print(df_prices["date_diff"].describe())

    print("\nLarge gaps (>7 days):")
    print((df_prices["date_diff"] > 7).sum())

def inspect_expiration_alignment(df_trades):

    print("\n===== EXPIRATION ALIGNMENT AUDIT =====")

    if "EXPIRATION_DT" not in df_trades.columns:
        print("EXPIRATION_DT not found in dataset.")
        return

    # Drop missing expiration
    df = df_trades.dropna(subset=["EXPIRATION_DT", "trade_dt"]).copy()

    if df.empty:
        print("No valid expiration data available.")
        return

    # Days to expiry
    df["days_to_expiry"] = (
        df["EXPIRATION_DT"] - df["trade_dt"]
    ).dt.days

    print("\nDays to expiry stats:")
    print(df["days_to_expiry"].describe())

    print("\nNegative days_to_expiry (post-expiry trades):")
    print((df["days_to_expiry"] < 0).sum())

def inspect_block_distribution(block_summary):
    print("\n===== BLOCK STABILITY AUDIT =====")

    print("\nSlippage distribution:")
    print(block_summary["slippage_bps"].describe())

    print("\nExposure distribution:")
    print(block_summary["exposure_usd"].describe())

    print("\nUnstable blocks:")
    print(block_summary["unstable_block"].value_counts())

def build_audit_report(
    trade_df,       # raw from load_base_data (pre-cleaning)
    price_df,       # raw settlement price panel
    df_pre,         # post-cleaning, post-roll-filter, post-compute_slippage
    df,             # post-spread-collapse unified dataset
    block_summary,  # post-aggregate_block_level, post-classify_execution_window
) -> str:
    """
    DESIGN 3: Build a structured data audit report as a markdown string.

    Covers row counts, missing value analysis, trade type distribution,
    exchange coverage, price sanity checks, date range, and the unrecoverable
    timestamp rows (formerly the '13,654 dropped rows' gap).

    Returns a markdown string; pass to write_audit_report() to save.
    """
    import pandas as pd
    import numpy as np

    lines = []
    _h2 = lambda t: lines.append(f"\n## {t}\n")
    _h3 = lambda t: lines.append(f"\n### {t}\n")
    _row = lambda label, val: lines.append(f"- **{label}:** {val}")
    _sep = lambda: lines.append("")

    # ------------------------------------------------------------------
    # 1. Dataset Overview
    # ------------------------------------------------------------------
    _h2("1. Dataset Overview")

    date_min = df_pre["trade_dt"].min()
    date_max = df_pre["trade_dt"].max()
    n_days   = (date_max - date_min).days + 1

    _row("Raw rows (trade_archive)", f"{len(trade_df):,}")
    _row("Rows after cleaning + roll filter", f"{len(df_pre):,}")
    _row("Date range", f"{date_min.date()} → {date_max.date()}  ({n_days} calendar days)")
    _row("Unique securities (sec_id)", f"{trade_df['sec_id'].nunique():,}")
    _row("Settlement price panel — unique securities", f"{price_df['sec_id'].nunique():,}")
    _row("Settlement price panel — total observations", f"{len(price_df):,}")

    # ------------------------------------------------------------------
    # 2. Hierarchy Integrity
    # ------------------------------------------------------------------
    _h2("2. Hierarchy Integrity")

    n_blocks     = df_pre["block_id"].nunique()
    n_placements = df_pre["PLACEMENT_ID"].nunique()
    n_trns       = len(df_pre)
    fills_per_pl = n_trns / n_placements if n_placements > 0 else 0
    pl_per_block = n_placements / n_blocks if n_blocks > 0 else 0

    _row("Unique blocks (block_id)", f"{n_blocks:,}")
    _row("Unique placements (PLACEMENT_ID)", f"{n_placements:,}")
    _row("Transaction rows (post-cleaning)", f"{n_trns:,}")
    _row("Avg fills per placement", f"{fills_per_pl:.2f}")
    _row("Avg placements per block", f"{pl_per_block:.2f}")

    # ------------------------------------------------------------------
    # 3. Timestamp Quality
    # ------------------------------------------------------------------
    _h2("3. Timestamp Quality")

    _total   = len(df_pre)
    _ok      = (df_pre["FIRST_EXECUTION"].notna() & df_pre["LAST_EXECUTION"].notna()).sum()
    _last_only = (df_pre["FIRST_EXECUTION"].isna() & df_pre["LAST_EXECUTION"].notna()).sum()
    _unrecov = (df_pre["FIRST_EXECUTION"].isna() & df_pre["LAST_EXECUTION"].isna()).sum()

    _row("Rows with both timestamps present (OK)", f"{_ok:,}  ({_ok/_total:.1%})")
    _row("Rows with LAST_EXECUTION only (recovered as LAST_ONLY)",
         f"{_last_only:,}  ({_last_only/_total:.1%})")
    _row("Rows with neither timestamp (unrecoverable timestamps — excluded from downstream analytics)",
         f"{_unrecov:,}  ({_unrecov/_total:.1%})")
    _sep()

    # Notional and slippage of unrecoverable rows
    _dropped_mask = df_pre["FIRST_EXECUTION"].isna() & df_pre["LAST_EXECUTION"].isna()
    _dropped      = df_pre[_dropped_mask]
    if len(_dropped) > 0:
        _drop_notional  = _dropped["exposure_usd"].abs().sum()
        _drop_slip      = _dropped["slippage_usd"].sum()
        _total_notional = df_pre["exposure_usd"].abs().sum()
        _drop_pct_not   = _drop_notional / _total_notional * 100 if _total_notional > 0 else 0
        _row("Excluded rows — absolute notional",
             f"${_drop_notional:,.0f}  ({_drop_pct_not:.1f}% of total)")
        # B2 FIX: bias direction is determined by whether dropped rows have
        # above- or below-average slippage relative to retained rows.
        # Positive dropped slippage and dropped_bps > retained_bps means
        # excluding these rows LOWERS the reported portfolio figure → downward
        # bias. The original "upward if positive" logic was inverted.
        _retained      = df_pre[~_dropped_mask]
        _ret_notional  = _retained["exposure_usd"].abs().sum()
        _ret_slip      = _retained["slippage_usd"].sum()
        _drop_bps      = _drop_slip / _drop_notional * 10000 if _drop_notional > 0 else 0.0
        _ret_bps       = _ret_slip  / _ret_notional  * 10000 if _ret_notional  > 0 else 0.0
        _bias_dir      = "downward" if _drop_bps > _ret_bps else "upward"
        _bias_note     = (
            f"dropped avg {_drop_bps:.2f} bps > retained avg {_ret_bps:.2f} bps "
            f"→ excluding depresses reported figure"
            if _drop_bps > _ret_bps
            else
            f"dropped avg {_drop_bps:.2f} bps < retained avg {_ret_bps:.2f} bps "
            f"→ excluding inflates reported figure"
        )
        _row("Excluded rows — slippage USD",
             f"${_drop_slip:,.0f}  ({_bias_dir} bias in reported figures; {_bias_note})")
        _sep()
        lines.append("**Exchange breakdown of excluded rows:**\n")
        _drop_by_exch = (
            _dropped.groupby("EXCHANGE_NAME")
            .agg(n=("block_id", "count"),
                 notional=("exposure_usd", lambda x: x.abs().sum()))
            .sort_values("notional", ascending=False)
            .reset_index()
        )
        lines.append("| Exchange | Rows | Notional (USD) |")
        lines.append("|---|---:|---:|")
        for _, r in _drop_by_exch.iterrows():
            lines.append(f"| {r['EXCHANGE_NAME']} | {r['n']:,} | ${r['notional']:,.0f} |")
        _sep()
        lines.append(
            "> **Decision:** rows with no execution timestamp cannot be classified "
            "relative to the settlement window and are excluded per institutional TCA standard. "
            "The slippage gap attributed to this exclusion is noted above."
        )

    # ------------------------------------------------------------------
    # 4. Missing Values — Critical Fields
    # ------------------------------------------------------------------
    _h2("4. Missing Values — Critical Fields")

    def _pct(n, total):
        return f"{n:,}  ({n/total:.1%})" if total > 0 else str(n)

    _n = len(df_pre)
    fields = {
        "settlement_price":  df_pre["settlement_price"].isna().sum() if "settlement_price" in df_pre.columns else "N/A",
        "EXCH_RT":           df_pre["EXCH_RT"].isna().sum()           if "EXCH_RT"          in df_pre.columns else "N/A",
        "CONTRACT_SIZE":     df_pre["CONTRACT_SIZE"].isna().sum()     if "CONTRACT_SIZE"     in df_pre.columns else "N/A",
        "PRICE_FCTR zeros":  (df_pre["PRICE_FCTR"] == 0).sum()       if "PRICE_FCTR"        in df_pre.columns else "N/A",
    }
    for field, val in fields.items():
        _row(f"Missing {field}", _pct(val, _n) if isinstance(val, (int, np.integer)) else str(val))

    if "commodity_sector" in df_pre.columns:
        _na_cs = (df_pre["commodity_sector"].isna() | (df_pre["commodity_sector"] == "NOT AVAILABLE")).sum()
        _row("commodity_sector null or NOT AVAILABLE (pre-remap)", _pct(_na_cs, _n))

    # ------------------------------------------------------------------
    # 5. Spread Collapse Step
    # ------------------------------------------------------------------
    _h2("5. Spread Collapse Step")

    _rows_pre      = len(df_pre)
    _rows_post     = len(df)
    _row("Rows before spread collapse (df_pre)", f"{_rows_pre:,}")
    _row("Rows after spread collapse (df)", f"{_rows_post:,}")
    _row("Net row reduction", f"{_rows_pre - _rows_post:,}")

    if "is_spread" in df.columns:
        _n_synthetic = int(df["is_spread"].sum())
        _n_outright  = int((~df["is_spread"]).sum())
        _row("Synthetic spread rows in unified dataset", f"{_n_synthetic:,}")
        _row("Outright rows in unified dataset", f"{_n_outright:,}")

    # ------------------------------------------------------------------
    # 6. Trade Type Distribution
    # ------------------------------------------------------------------
    _h2("6. Trade Type Distribution (post-collapse)")

    if "is_spread" in df.columns:
        _type_grp = (
            df.groupby("is_spread")
            .agg(n_rows=("block_id", "count"),
                 notional=("exposure_usd", lambda x: x.abs().sum()),
                 slippage=("slippage_usd", "sum"))
            .reset_index()
        )
        _type_grp["type"] = _type_grp["is_spread"].map({True: "Spread", False: "Outright"})
        _type_grp["slippage_bps"] = np.where(
            _type_grp["notional"] > 0,
            _type_grp["slippage"] / _type_grp["notional"] * 10000,
            np.nan
        )
        _tot_not = _type_grp["notional"].sum()
        _type_grp["notional_pct"] = _type_grp["notional"] / _tot_not * 100

        lines.append("| Type | Rows | Notional (USD) | Notional % | Slippage bps |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in _type_grp.iterrows():
            lines.append(
                f"| {r['type']} | {r['n_rows']:,} | ${r['notional']:,.0f} "
                f"| {r['notional_pct']:.1f}% | {r['slippage_bps']:.3f} |"
            )

    # ------------------------------------------------------------------
    # 7. Exchange Coverage
    # ------------------------------------------------------------------
    _h2("7. Exchange Coverage")

    if "EXCHANGE_NAME" in block_summary.columns:
        _exch = (
            block_summary.groupby("EXCHANGE_NAME")
            .agg(n_blocks=("block_id", "count"),
                 notional=("abs_exposure_usd", "sum"))
            .reset_index()
        )
        _exch["notional_pct"] = _exch["notional"] / _exch["notional"].sum() * 100

        # Window classification rate per exchange
        if "window_bucket" in block_summary.columns:
            _win = (
                block_summary.groupby("EXCHANGE_NAME")["window_bucket"]
                .apply(lambda x: x.notna().mean() * 100)
                .reset_index(name="window_classified_pct")
            )
            _exch = _exch.merge(_win, on="EXCHANGE_NAME", how="left")
        else:
            _exch["window_classified_pct"] = float("nan")

        _exch = _exch.sort_values("notional", ascending=False)

        lines.append("| Exchange | Blocks | Notional (USD) | Notional % | Window Classified % |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in _exch.iterrows():
            _wc = f"{r['window_classified_pct']:.0f}%" if not pd.isna(r.get("window_classified_pct", float("nan"))) else "—"
            lines.append(
                f"| {r['EXCHANGE_NAME']} | {r['n_blocks']:,} | ${r['notional']:,.0f} "
                f"| {r['notional_pct']:.1f}% | {_wc} |"
            )

    # ------------------------------------------------------------------
    # 8. Price Sanity Checks
    # ------------------------------------------------------------------
    _h2("8. Price Sanity Checks")

    if "settlement_price" in df_pre.columns:
        _sp = df_pre["settlement_price"].dropna()
        _zero_neg = (_sp <= 0).sum()
        _row("Settlement prices ≤ 0", _pct(_zero_neg, len(_sp)))
        _row("Settlement price range",
             f"min={_sp.min():.4f}  median={_sp.median():.4f}  max={_sp.max():.4f}")

    _price_df = price_df.sort_values(["sec_id", "trade_dt"])
    _price_df = _price_df.copy()
    _price_df["date_diff"] = (
        _price_df.groupby("sec_id")["trade_dt"].diff().dt.days
    )
    _gaps_over7 = (_price_df["date_diff"] > 7).sum()
    _row("Price panel gaps > 7 calendar days", f"{_gaps_over7:,}")

    # ------------------------------------------------------------------
    # 9. Final Pipeline Output
    # ------------------------------------------------------------------
    _h2("9. Final Pipeline Output")

    _n_blocks    = len(block_summary)
    _unstable    = block_summary["unstable_block"].sum() if "unstable_block" in block_summary.columns else "N/A"
    _total_not   = block_summary["abs_exposure_usd"].sum()
    _total_slip  = block_summary["slippage_usd"].sum()
    _wa_bps      = _total_slip / _total_not * 10000 if _total_not > 0 else float("nan")

    _row("Final block count", f"{_n_blocks:,}")
    _row("Unstable blocks (bottom 5th percentile by notional)", f"{_unstable:,}")
    _row("Total absolute notional (USD)", f"${_total_not:,.0f}")
    _row("Total slippage (USD)", f"${_total_slip:,.0f}")
    _row("Portfolio weighted-average slippage", f"{_wa_bps:.4f} bps")

    if "window_bucket" in block_summary.columns:
        _classified     = block_summary["window_bucket"].notna().sum()
        _classified_not = block_summary.loc[
            block_summary["window_bucket"].notna(), "abs_exposure_usd"
        ].sum()
        _block_pct = _classified / _n_blocks if _n_blocks > 0 else 0.0
        _not_pct   = _classified_not / _total_not if _total_not > 0 else 0.0
        _row("Blocks with settlement window classification",
             f"{_classified:,}  ({_block_pct:.1%} of blocks, "
             f"{_not_pct:.1%} of notional)")

    # ------------------------------------------------------------------
    # 10. Contract Notional Rankings
    # ------------------------------------------------------------------
    _h2("10. Contract Notional Rankings")

    import re as _re

    def _ticker_root(desc):
        """Strip month-code letter from Bloomberg futures alpha prefix.
        E.g. 'ESH6 Comdty' → alpha 'ESH' → root 'ES'.
             'CLZ5 Comdty' → alpha 'CLZ' → root 'CL'.
        """
        if pd.isna(desc) or str(desc).strip() == "":
            return "UNKNOWN"
        m = _re.match(r"^([A-Za-z]+)", str(desc))
        alpha = m.group(1) if m else ""
        return alpha[:-1] if len(alpha) > 1 else alpha

    def _ranked_table(subset, lines, label):
        """Append a markdown ranked table for a block subset."""
        if subset.empty:
            lines.append(f"*No {label} blocks in dataset.*")
            _sep()
            return
        subset = subset.copy()
        subset["contract_root"] = subset["DESCRIPTOR"].apply(_ticker_root) if "DESCRIPTOR" in subset.columns else "UNKNOWN"
        ranked = (
            subset.groupby("contract_root")["abs_exposure_usd"]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
        )
        total = ranked["abs_exposure_usd"].sum()
        lines.append(f"| Rank | Contract | Notional (USD bn) | Share of {label} |")
        lines.append(f"|------|----------|-------------------|------------------|")
        for rank, (_, row) in enumerate(ranked.head(25).iterrows(), 1):
            pct = row["abs_exposure_usd"] / total * 100 if total > 0 else 0
            lines.append(
                f"| {rank} | {row['contract_root']} | "
                f"${row['abs_exposure_usd'] / 1e9:.2f}B | {pct:.1f}% |"
            )
        _sep()

    if "spread_type" in block_summary.columns and "abs_exposure_usd" in block_summary.columns:
        _h3("Outrights")
        _ranked_table(
            block_summary[block_summary["spread_type"] == "Outright"],
            lines, "Outrights"
        )
        _h3("Calendar Spreads")
        _ranked_table(
            block_summary[block_summary["spread_type"] == "Calendar"],
            lines, "Calendar Spreads"
        )
        _h3("Inter-Commodity Spreads")
        _ranked_table(
            block_summary[block_summary["spread_type"] == "Inter-commodity"],
            lines, "Inter-Commodity Spreads"
        )
    else:
        lines.append("*spread_type not available — run post-collapse pipeline to generate rankings.*")
        _sep()

    return "\n".join(lines)


def write_audit_report(content: str, filename="reports/data_audit_report.md"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("# Data Audit Report\n")
        f.write(f"Generated: {datetime.now()}\n")
        f.write(content)