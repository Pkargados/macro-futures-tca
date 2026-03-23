# This is the main entry point for the function

## Import packages 

import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt 

from .data_audit import (
    inspect_time_series_prices,
    inspect_database_schema,
    inspect_trade_structure,
    inspect_price_panel,
    inspect_price_gaps,
    inspect_expiration_alignment,
    inspect_block_distribution,
    build_audit_report,
    write_audit_report,
)
from .db_loader import load_base_data, validate_price_fx_coverage
from .cleaning import basic_cleaning, validate_base_data, enforce_required_fields
from .roll_filter import remove_roll_trades
from .spreads import build_unified_trade_dataset
from .slippage import compute_slippage
from .aggregation import (
    aggregate_block_level,
    portfolio_summary,
    direction_slippage_summary,
    sector_slippage_summary,
    spread_vs_outright_summary,
    commission_fee_breakdown,
    exchange_summary,
    block_distribution_diagnostics,
    montreal_anomaly_analysis,
    winnipeg_anomaly_analysis,
)
from .analytics import (
    block_exposure_diagnostics,
    robust_block_metrics,
    execution_microstructure_model,
    size_bucket_analysis,
    execution_hour_diagnostics,
    hour_slippage_diagnostics,
    add_daily_volatility,
    product_level_size_analysis,
    spread_cost_regression,
    exchange_liquidity_analysis,
    direction_asymmetry_test,
    # D extensions
    settlement_reversal_test,
    slippage_stability_cusum,
    size_decile_bootstrap_ci,
    roll_vs_outright_cost,
    multi_exchange_block_analysis,
)
from .settlement_window import (
    classify_execution_window,
    window_slippage_summary,
    window_slippage_stability_check,
    window_continuous_regression
)

from .reporting import generate_pipeline_report, write_pipeline_report

from .visualization import (
    plot_exchange_dollar_contribution,
    plot_exchange_execution_quality,
    plot_window_effect,
    plot_window_timing,
    plot_pre_window_urgency,
    plot_window_timing_by_exchange,
    plot_product_slippage,
    plot_continuous_size_impact,
    plot_duration_impact,
    plot_spread_vs_outright,
    plot_weekly_slippage_trend,
)

# ---------------------------------------------------
# Tee logger (writes to console + file)
# ---------------------------------------------------
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def main():

    os.makedirs("reports", exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_path = "reports/run_log.txt"

    # Open log file
    log_file = open(log_path, "w", encoding="utf-8", buffering=1)

    # Duplicate stdout
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, log_file)

    print("===================================================")
    print("TRA Case Study Execution Log")
    print("Run timestamp:", timestamp)
    print("===================================================\n")

    db_path = "data/raw/tra_case_study_database.db"

    # ---------------------------------------------------
    # 1. Schema inspection
    # ---------------------------------------------------
    inspect_time_series_prices(db_path)
    inspect_database_schema(db_path)

    # ---------------------------------------------------
    # 2. Load raw tables
    # ---------------------------------------------------
    trade_df, price_df = load_base_data(db_path)

    # M-7: validate settlement price and FX rate coverage immediately after load
    # so any missing-join issues are surfaced before the pipeline propagates NaNs.
    validate_price_fx_coverage(trade_df)

    # ---------------------------------------------------
    # 3. Raw data audit
    # ---------------------------------------------------
    inspect_trade_structure(trade_df)
    inspect_price_panel(price_df)
    inspect_price_gaps(price_df)
    inspect_expiration_alignment(trade_df)

    # ---------------------------------------------------
    # 4. Cleaning pipeline
    # ---------------------------------------------------
    df = basic_cleaning(trade_df)

    validate_base_data(df)
    df = enforce_required_fields(df)
    df = remove_roll_trades(df)

    # ---------------------------------------------------
    # 5. Pre-collapse slippage
    # ---------------------------------------------------
    df_pre = compute_slippage(df.copy())

    print("\n===== PORTFOLIO SUMMARY (BEFORE SPREAD COLLAPSE) =====")
    block_pre = aggregate_block_level(df_pre)
    portfolio_summary(block_pre)

    print("\n===== FX DIAGNOSTIC =====")
    fx_diag = df.groupby("TRADE_CURCY_CD")["EXCH_RT"].agg(["mean", "min", "max"])
    print(fx_diag)

    # ---------------------------------------------------
    # 6. Spread collapse
    # ---------------------------------------------------
    df = build_unified_trade_dataset(df_pre)

    # ---------------------------------------------------
    # 7. Reconciliation
    # ---------------------------------------------------
    pre_slip = df_pre["slippage_usd"].sum()
    post_slip = df["slippage_usd"].sum()

    print("\n===== SLIPPAGE RECONCILIATION =====")
    print("Pre-collapse slippage:", pre_slip)
    print("Post-collapse slippage:", post_slip)
    print("Difference:", pre_slip - post_slip)

    # ---------------------------------------------------
    # 8. Post-collapse summary
    # ---------------------------------------------------
    print("\n===== PORTFOLIO SUMMARY (AFTER SPREAD COLLAPSE) =====")
    block_summary = aggregate_block_level(df)

    block_summary = add_daily_volatility(
        block_summary,
        df,
        price_df
    )

    portfolio_summary(block_summary)
    direction_slippage_summary(block_summary)
    direction_asymmetry_test(block_summary)
    sector_slippage_summary(block_summary)
    inspect_block_distribution(block_summary)

    # ---------------------------------------------------
    # 8B. Settlement window analysis
    # ---------------------------------------------------
    block_summary = classify_execution_window(block_summary)
    window_slippage_summary(block_summary)
    window_slippage_stability_check(block_summary)

    print("\n===== CME TIMESTAMP SAMPLE =====")
    print(
        block_summary[
            block_summary["EXCHANGE_NAME"] == "Chicago Mercantile Exchange (CME)"
        ][["FIRST_EXECUTION", "LAST_EXECUTION"]].head(10)
    )

    window_continuous_regression(block_summary)
    hour_slippage_diagnostics(block_summary)

    # ---------------------------------------------------
    # 9. Advanced analytics
    # ---------------------------------------------------
    execution_hour_diagnostics(df)
    block_exposure_diagnostics(block_summary)
    robust_block_metrics(block_summary)

    execution_microstructure_model(block_summary)
    spread_cost_regression(block_summary)  # B3: block level, not fill level
    product_level_size_analysis(block_summary)
    size_bucket_analysis(block_summary) 

    spread_vs_outright_summary(df)
    commission_fee_breakdown(df)
    exchange_summary(df)
    exchange_liquidity_analysis(block_summary)
    montreal_anomaly_analysis(block_summary)
    winnipeg_anomaly_analysis(block_summary)
    block_distribution_diagnostics(block_summary)

    # ---------------------------------------------------
    # 9C. D Extensions — advanced diagnostics
    # ---------------------------------------------------
    reversal_results   = settlement_reversal_test(block_summary, df, price_df)
    cusum_results      = slippage_stability_cusum(block_summary)
    decile_ci_df       = size_decile_bootstrap_ci(block_summary)
    roll_results       = roll_vs_outright_cost(block_summary)
    multi_exch_results = multi_exchange_block_analysis(df, block_summary)

    # ---------------------------------------------------
    # 9B. Visualization
    # ---------------------------------------------------

    # Core datasets for plotting
    block_df = block_summary.copy()

    # Size deciles
    size_decile_df = size_bucket_analysis(block_summary)

    # Exchange summary
    exchange_summary_df = (
        df.groupby("EXCHANGE_NAME")
        .agg({
            "exposure_usd": "sum",
            "slippage_usd": "sum"
        })
        .reset_index()
    )

    exchange_summary_df["abs_exposure_usd"] = exchange_summary_df["exposure_usd"].abs()
    exchange_summary_df["slippage_bps"] = (
        exchange_summary_df["slippage_usd"]
        / exchange_summary_df["abs_exposure_usd"]
        * 10000
    )

    # Window summary
    window_summary_df = window_slippage_summary(block_summary)

    # =====================================================
    # PRODUCT-LEVEL SUMMARY (Exposure-Weighted)
    # =====================================================

    product_summary_df = (
        df
        .groupby("SEC_TYP2", as_index=False)
        .agg({
            "exposure_usd": "sum",
            "slippage_usd": "sum"
        })
    )

    # Compute absolute exposure safely
    product_summary_df["abs_exposure_usd"] = (
        product_summary_df["exposure_usd"].abs()
    )

    # Compute exposure-weighted slippage
    product_summary_df["slippage_bps"] = (
        product_summary_df["slippage_usd"] /
        product_summary_df["abs_exposure_usd"] * 10000
    )

    product_summary_df.rename(
        columns={"SEC_TYP2": "product"},
        inplace=True
    )

    # ---------------------------------------------------
    # Spread vs outright summary (for visualization)
    # ---------------------------------------------------

    spread_summary_df = (
        df.groupby("is_spread")
        .agg({
            "exposure_usd": "sum",
            "slippage_usd": "sum"
        })
        .reset_index()
    )

    # Absolute exposure for stable bps calculation
    spread_summary_df["abs_exposure_usd"] = spread_summary_df["exposure_usd"].abs()

    spread_summary_df["slippage_bps"] = (
        spread_summary_df["slippage_usd"]
        / spread_summary_df["abs_exposure_usd"]
        * 10000
    )

    # Fix to be compatible with visualizer
    spread_summary_df["type"] = spread_summary_df["is_spread"].map({
        True: "Spread",
        False: "Outright"
    })

    # Plotting Block
    plot_exchange_dollar_contribution(exchange_summary_df)
    plot_exchange_execution_quality(exchange_summary_df)
    plot_window_effect(window_summary_df)
    plot_window_timing(block_df)
    plot_pre_window_urgency(block_df)
    plot_window_timing_by_exchange(block_df)
    plot_product_slippage(product_summary_df)
    plot_continuous_size_impact(block_df)
    plot_duration_impact(block_df)
    plot_spread_vs_outright(spread_summary_df)
    plot_weekly_slippage_trend(df)

    plt.show()

    # ---------------------------------------------------
    # 10. Save dataset
    # ---------------------------------------------------
    df.to_csv("data/processed/unified_trade_dataset.csv", index=False)
    print("\nUnified dataset saved to data/processed/unified_trade_dataset.csv")

    # ---------------------------------------------------
    # Restore stdout
    # ---------------------------------------------------
    sys.stdout = original_stdout
    log_file.close()

    print(f"\nRun complete. Full log written to {log_path}")

    # ---------------------------------------------------
    # Structured markdown audit (DESIGN 3)
    # ---------------------------------------------------
    audit_content = build_audit_report(
        trade_df=trade_df,
        price_df=price_df,
        df_pre=df_pre,
        df=df,
        block_summary=block_summary,
    )
    write_audit_report(audit_content)

    print("Audit report written to reports/data_audit_report.md")

    # ---------------------------------------------------
    # 11. Pipeline report (methodology + current run results)
    # ---------------------------------------------------
    report_content = generate_pipeline_report(
        run_timestamp=timestamp,
        block_summary=block_summary,
        df=df,
        trade_df_raw=trade_df,
        df_pre=df_pre,
        reversal_results=reversal_results,
        cusum_results=cusum_results,
        decile_ci_df=decile_ci_df,
        roll_results=roll_results,
        multi_exch_results=multi_exch_results,
    )
    write_pipeline_report(report_content)


if __name__ == "__main__":
    main()