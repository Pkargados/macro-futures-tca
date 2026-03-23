import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# =====================================================
# GLOBAL STYLE (Clean Institutional Look)
# =====================================================

sns.set_theme(style="white", context="talk")

plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["axes.titlesize"] = 18
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["font.size"] = 13


def _save(fig_name, output_dir="reports/presentation_figures"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, fig_name)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


# =====================================================
# SLIDE 2 — Dollar Contribution by Exchange
# =====================================================

def plot_exchange_dollar_contribution(exchange_df):

    import matplotlib.ticker as mtick

    df = exchange_df.copy()

    total_slippage = df["slippage_usd"].sum()

    # Rank by absolute impact
    df["abs_slippage"] = df["slippage_usd"].abs()
    df = df.sort_values("abs_slippage", ascending=False)

    # Top 6 named venues
    top6 = df.head(6).copy()
    others = df.iloc[6:]

    # Collapse others
    if len(others) > 0:
        other_row = pd.DataFrame({
            "EXCHANGE_NAME": ["Other"],
            "slippage_usd": [others["slippage_usd"].sum()]
        })
        top6 = pd.concat([top6[["EXCHANGE_NAME", "slippage_usd"]],
                          other_row],
                         ignore_index=True)
    else:
        top6 = top6[["EXCHANGE_NAME", "slippage_usd"]]

    # Contribution %
    top6["contribution_pct"] = (
        top6["slippage_usd"] / total_slippage * 100
    )

    # Ensure descending order but keep "Other" last
    other_mask = top6["EXCHANGE_NAME"] == "Other"
    named = top6[~other_mask].sort_values(
        "slippage_usd", key=abs, ascending=False
    )
    other = top6[other_mask]

    plot_df = pd.concat([named, other])

    # -------------------------------------------------
    # Shorten labels (cleaner presentation)
    # -------------------------------------------------
    label_map = {
        "Chicago Mercantile Exchange (CME)": "CME",
        "New York Mercantile Exchange": "NYMEX",
        "ICE Futures Europe Commodities": "ICE EU Comd",
        "ICE Futures Europe Financials": "ICE EU Fin",
        "ICE Futures U.S. (NYBOT)": "ICE US",
        "London Metals Exchange": "LME",
        "Montreal Exchange": "Montreal",
        "Osaka Exchange": "Osaka",
        "EUREX": "EUREX",
        "Singapore Exchange": "SGX",
        "Hong Kong Futures Exchange": "HKEX",
        "Korea Futures Exchange": "KRX"
    }

    plot_df["label"] = plot_df["EXCHANGE_NAME"].map(
        label_map
    ).fillna(plot_df["EXCHANGE_NAME"])

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------
    plt.figure(figsize=(9, 5.5))

    colors = [
        "#1f4e79" if x >= 0 else "#2ca02c"
        for x in plot_df["slippage_usd"]
    ]

    bars = plt.barh(
        plot_df["label"],
        plot_df["slippage_usd"],
        color=colors
    )

    plt.axvline(0, color="black", linewidth=1)

    plt.title("Top Slippage Contributors (Others Aggregated)", fontsize=14)
    plt.xlabel("Slippage (USD)", fontsize=11)

    # Clean x-axis formatting
    plt.gca().xaxis.set_major_formatter(
        mtick.FuncFormatter(lambda x, pos: f"${x/1000:.0f}k")
    )

    # Smart value label placement
    max_val = plot_df["slippage_usd"].abs().max()

    for bar, pct in zip(bars, plot_df["contribution_pct"]):
        width = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2

        if abs(width) > 0.6 * max_val:
            # Place inside large bars
            plt.text(
                width * 0.98,
                y,
                f"{pct:.1f}%",
                va="center",
                ha="right" if width > 0 else "left",
                color="white",
                fontsize=10,
                fontweight="bold"
            )
        else:
            # Place outside small bars
            plt.text(
                width,
                y,
                f"{pct:.1f}%",
                va="center",
                ha="left" if width > 0 else "right",
                fontsize=10
            )

    plt.gca().invert_yaxis()
    plt.tight_layout()

    _save("02_exchange_dollar_contribution.png")

# =====================================================
# SLIDE 3 — Exchange Slippage (bps)
# =====================================================

def plot_exchange_execution_quality(exchange_df):

    import numpy as np

    df = exchange_df.copy()

    # -------------------------------------------------
    # Exposure share
    # -------------------------------------------------
    total_exposure = df["abs_exposure_usd"].sum()
    df["exposure_share"] = df["abs_exposure_usd"] / total_exposure * 100

    # Keep economically meaningful venues (>1% exposure)
    df = df[df["exposure_share"] > 1].copy()

    # -------------------------------------------------
    # Shortened labels (presentation grade)
    # -------------------------------------------------
    label_map = {
        "Chicago Mercantile Exchange (CME)": "CME",
        "New York Mercantile Exchange": "NYMEX",
        "ICE Futures Europe Commodities": "ICE EU",
        "ICE Futures Europe Financials": "ICE EU Fin",
        "ICE Futures U.S. (NYBOT)": "ICE US",
        "London Metals Exchange": "LME",
        "Montreal Exchange": "MTL",
        "Osaka Exchange": "Osaka",
        "EUREX": "EUREX",
        "Singapore Exchange": "SGX",
        "Hong Kong Futures Exchange": "HKEX",
        "Korea Futures Exchange": "KRX",
        "Commodity Exchange of New York": "COMEX",
        "EURONEXT Paris": "Euronext"
    }

    df["label"] = df["EXCHANGE_NAME"].map(label_map).fillna(df["EXCHANGE_NAME"])

    # -------------------------------------------------
    # Bubble size (log exposure to avoid CME dominance)
    # -------------------------------------------------
    bubble_sizes = np.log1p(df["abs_exposure_usd"])
    bubble_sizes = bubble_sizes / bubble_sizes.max() * 2000

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------
    plt.figure(figsize=(9.5, 6))

    plt.scatter(
        df["exposure_share"],
        df["slippage_bps"],
        s=bubble_sizes,
        c="#1f4e79",
        alpha=0.85,
        edgecolors="black",
        linewidth=0.7
    )

    # Centered white labels
    for _, row in df.iterrows():
        plt.text(
            row["exposure_share"],
            row["slippage_bps"],
            row["label"],
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold"
        )

    # Zero line
    plt.axhline(0, color="black", linewidth=1)

    # Title (no Unicode symbol)
    plt.title(
        "Execution Quality by Venue\n"
        "Bubble size reflects traded exposure (log scale)",
        fontsize=14
    )

    plt.xlabel("Exposure Share (%)", fontsize=11)
    plt.ylabel("Slippage (bps)", fontsize=11)

    plt.grid(alpha=0.15)
    plt.tight_layout()

    _save("03_exchange_execution_quality.png")

# =====================================================
# SLIDE 4 — Settlement Window Effect
# =====================================================

def plot_window_effect(window_df):

    # ADD 7: Fully-In-Window must be included — its absence was a bug.
    # The result (≈ Pre-Window bps) shows the settlement window provides
    # no free execution improvement over arriving just before it opens.
    order = ["Pre-Window", "Fully-In-Window", "Crosses-Window", "Post-Window"]

    df = window_df.copy()

    # Drop NaN bucket; keep all four classified buckets
    df = df[df["window_bucket"].notna()].copy()
    df = df[df["window_bucket"].isin(order)].copy()

    # Force string type for safety
    df["window_bucket"] = df["window_bucket"].astype(str)

    df["window_bucket"] = pd.Categorical(
        df["window_bucket"],
        categories=order,
        ordered=True
    )

    df = df.sort_values("window_bucket").reset_index(drop=True)

    # Baseline (Pre)
    pre_bps = df.loc[
        df["window_bucket"] == "Pre-Window",
        "slippage_bps"
    ].values[0]

    df["incremental_vs_pre"] = df["slippage_bps"] - pre_bps

    # -----------------------------
    # Plot
    # -----------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    # Pre=gray, Fully-In=green, Crosses=dark blue, Post=light blue
    colors = ["#8c8c8c", "#2ca02c", "#1f4e79", "#4f81bd"]

    x_positions = np.arange(len(df))

    bars = ax.bar(
        x_positions,
        df["slippage_bps"].values,
        color=colors,
        edgecolor="black",
        linewidth=0.8
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(df["window_bucket"], fontsize=12)

    # Tight y-axis scaling for visibility
    y_min = df["slippage_bps"].min() - 0.03
    y_max = df["slippage_bps"].max() + 0.05
    ax.set_ylim(y_min, y_max)

    ax.set_title(
        "Settlement Window Impact on Execution Quality",
        fontsize=14,
        pad=15
    )

    ax.set_ylabel("Slippage (bps)", fontsize=12)
    ax.set_xlabel("")

    # Clean institutional look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -----------------------------
    # Annotations
    # -----------------------------

    for i, row in df.iterrows():

        # Main value
        main_text_color = (
            "black" if row["window_bucket"] == "Pre-Window" else "white"
        )

        ax.text(
            i,
            row["slippage_bps"] + 0.005,
            f"{row['slippage_bps']:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=main_text_color
        )

        # Incremental vs Pre (skip baseline)
        if row["window_bucket"] != "Pre-Window":

            inc = row["incremental_vs_pre"]
            pct = inc / pre_bps * 100

            ax.text(
                i,
                row["slippage_bps"] - 0.02,
                f"+{inc:.3f} bps\n(+{pct:.0f}%) vs Pre",
                ha="center",
                va="top",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

    plt.tight_layout()
    _save("04_settlement_window_effect.png")

# =====================================================
# SLIDE 4b — Settlement Window Execution Timing
# =====================================================

def plot_window_timing(block_df):
    """
    P4-4: Scatter of block execution timing relative to settlement window.

    X-axis: start_offset_minutes  = FIRST_EXECUTION − window_start_utc
    Y-axis: finish_offset_minutes = LAST_EXECUTION  − window_end_utc

    The two reference lines (x=0 window opens, y=0 window closes) divide
    the plane into regions that map exactly to the four window buckets:
      Pre-Window:      both x<0 and y<0 (upper-left cluster)
      Crosses-Window:  x<0 and y>0 (straddles — starts before, ends after)
      Fully-In-Window: x≥0 and y≤0 (lower-right shaded region)
      Post-Window:     both x>0 and y>0 (upper-right cluster)
    """

    df = block_df.copy()
    df = df[df["window_bucket"].notna()].copy()
    df = df.dropna(subset=["start_offset_minutes", "finish_offset_minutes"])

    # Restrict to ±120 min window to focus on the settlement-adjacent period
    clip = 120
    df = df[
        (df["start_offset_minutes"].abs() <= clip) &
        (df["finish_offset_minutes"].abs() <= clip)
    ].copy()

    bucket_colors = {
        "Pre-Window":      "#8c8c8c",
        "Fully-In-Window": "#2ca02c",
        "Crosses-Window":  "#1f4e79",
        "Post-Window":     "#4f81bd",
    }

    fig, ax = plt.subplots(figsize=(9, 7))

    # Shade the Fully-In-Window region (x≥0, y≤0)
    ax.fill_betweenx(
        y=[-clip, 0],
        x1=0,
        x2=clip,
        alpha=0.06,
        color="#2ca02c",
        zorder=0,
        label="_nolegend_",
    )

    # Plot each bucket
    for bucket, color in bucket_colors.items():
        sub = df[df["window_bucket"] == bucket]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["start_offset_minutes"],
            sub["finish_offset_minutes"],
            c=color,
            alpha=0.35,
            s=14,
            label=f"{bucket}  (n={len(sub):,})",
            rasterized=True,
        )

    # Reference lines
    ax.axvline(
        0, color="black", linewidth=1.5, linestyle="--", zorder=3,
        label="Window opens  (x = 0)"
    )
    ax.axhline(
        0, color="black", linewidth=1.5, linestyle=":",  zorder=3,
        label="Window closes (y = 0)"
    )

    # Quadrant annotations
    _ann_kw = dict(fontsize=9, color="dimgray", alpha=0.8)
    ax.text( clip * 0.95,  clip * 0.92, "Post-Window",       ha="right", va="top",    **_ann_kw)
    ax.text(-clip * 0.95,  clip * 0.92, "Crosses-Window",    ha="left",  va="top",    **_ann_kw)
    ax.text(-clip * 0.95, -clip * 0.92, "Pre-Window",        ha="left",  va="bottom", **_ann_kw)
    ax.text( clip * 0.95, -clip * 0.92, "Fully-In-Window",   ha="right", va="bottom", **_ann_kw)

    ax.set_xlim(-clip, clip)
    ax.set_ylim(-clip, clip)
    ax.set_xlabel("First Execution − Window Open  (minutes)", fontsize=12)
    ax.set_ylabel("Last Execution − Window Close  (minutes)", fontsize=12)
    ax.set_title(
        "Block Execution Timing Relative to Settlement Window",
        fontsize=14,
        pad=12,
    )

    ax.legend(fontsize=10, markerscale=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    _save("04b_window_timing.png")


# =====================================================
# SLIDE 5 — Per Product Slippage
# =====================================================

def plot_product_slippage(product_df, min_share=0.05):

    df = product_df.copy()

    # -------------------------------------------------
    # Exposure Share
    # -------------------------------------------------
    total_exposure = df["abs_exposure_usd"].sum()
    df["exposure_share"] = df["abs_exposure_usd"] / total_exposure

    major = df[df["exposure_share"] >= min_share].copy()
    minor = df[df["exposure_share"] < min_share].copy()

    if not minor.empty:
        other_row = pd.DataFrame({
            "product": ["Other"],
            "abs_exposure_usd": [minor["abs_exposure_usd"].sum()],
            "slippage_bps": [
                np.average(
                    minor["slippage_bps"],
                    weights=minor["abs_exposure_usd"]
                )
            ]
        })
        major = pd.concat([major, other_row], ignore_index=True)

    major = major.sort_values("slippage_bps", ascending=False).reset_index(drop=True)

    # -------------------------------------------------
    # Plot
    # -------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    x_positions = np.arange(len(major))
    values = major["slippage_bps"].values

    bars = ax.bar(
        x_positions,
        values,
        color="#1f4e79",
        edgecolor="black",
        linewidth=0.8
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(major["product"], fontsize=12)

    ax.set_title(
        "Product-Level Execution Cost (Exposure-Weighted)",
        fontsize=14,
        pad=15
    )

    ax.set_ylabel("Slippage (bps)", fontsize=12)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Symmetric padding
    y_min = values.min()
    y_max = values.max()
    padding = max(abs(y_min), abs(y_max)) * 0.15
    ax.set_ylim(y_min - padding, y_max + padding)

    ax.axhline(0, color="black", linewidth=0.8)

    # -------------------------------------------------
    # White labels INSIDE bars
    # -------------------------------------------------

    for i, value in enumerate(values):

        # Center label inside bar height
        y_position = value / 2

        ax.text(
            i,
            y_position,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white"
        )

    plt.tight_layout()
    _save("05_product_slippage.png")

# =====================================================
# SLIDE 6 — Continuous Size Impact (LOWESS)
# =====================================================

def plot_continuous_size_impact(block_df):

    df = block_df.copy()
    df = df[df["unstable_block"] == False]

    df["log_exposure"] = np.log(df["abs_exposure_usd"])

    lower = df["slippage_bps"].quantile(0.01)
    upper = df["slippage_bps"].quantile(0.99)

    df = df[
        (df["slippage_bps"] >= lower) &
        (df["slippage_bps"] <= upper)
    ]

    plt.figure()

    sns.regplot(
        x="log_exposure",
        y="slippage_bps",
        data=df,
        lowess=True,
        scatter_kws={"alpha": 0.2},
        line_kws={"color": "red"}
    )

    plt.title("Continuous Size Impact (LOWESS)")
    plt.xlabel("Log(Absolute Exposure USD)")
    plt.ylabel("Slippage (bps)")

    _save("06_continuous_size_impact.png")


# =====================================================
# SLIDE 7 — Duration Impact (LOWESS)
# =====================================================

def plot_duration_impact(block_df):

    df = block_df.copy()
    df = df[df["unstable_block"] == False]

    df["log_duration"] = np.log(
        df["execution_duration_minutes"].clip(lower=0.1)
    )

    lower = df["slippage_bps"].quantile(0.01)
    upper = df["slippage_bps"].quantile(0.99)

    df = df[
        (df["slippage_bps"] >= lower) &
        (df["slippage_bps"] <= upper)
    ]

    plt.figure()

    sns.regplot(
        x="log_duration",
        y="slippage_bps",
        data=df,
        lowess=True,
        scatter_kws={"alpha": 0.2},
        line_kws={"color": "red"}
    )

    plt.title("Execution Duration vs Slippage")
    plt.xlabel("Log(Duration Minutes)")
    plt.ylabel("Slippage (bps)")

    _save("07_duration_impact.png")


# =====================================================
# SLIDE 8 — Spread vs Outright (Economic View)
# =====================================================

def plot_spread_vs_outright(spread_df):

    order = ["Outright", "Spread"]

    df = spread_df.copy()

    df = df[df["type"].isin(order)].copy()

    df["type"] = pd.Categorical(
        df["type"],
        categories=order,
        ordered=True
    )

    df = df.sort_values("type").reset_index(drop=True)

    # Baseline (Outright)
    base_bps = df.loc[
        df["type"] == "Outright",
        "slippage_bps"
    ].values[0]

    df["incremental_vs_base"] = df["slippage_bps"] - base_bps

    # -----------------------------
    # Plot
    # -----------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = ["#8c8c8c", "#1f4e79"]

    x_positions = np.arange(len(df))

    bars = ax.bar(
        x_positions,
        df["slippage_bps"].values,
        color=colors,
        edgecolor="black",
        linewidth=0.8
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(df["type"], fontsize=12)

    # Tight y-axis scaling
    y_min = df["slippage_bps"].min() - 0.05
    y_max = df["slippage_bps"].max() + 0.07
    ax.set_ylim(y_min, y_max)

    ax.set_title(
        "Spread vs Outright Execution Cost",
        fontsize=14,
        pad=15
    )

    ax.set_ylabel("Slippage (bps)", fontsize=12)
    ax.set_xlabel("")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -----------------------------
    # Annotations
    # -----------------------------

    for i, row in df.iterrows():

        main_text_color = (
            "black" if row["type"] == "Outright" else "white"
        )

        # Main value
        ax.text(
            i,
            row["slippage_bps"] + 0.01,
            f"{row['slippage_bps']:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=main_text_color
        )

        # Incremental vs Outright
        if row["type"] != "Outright":

            inc = row["incremental_vs_base"]
            pct = inc / base_bps * 100 if base_bps != 0 else 0

            ax.text(
                i,
                row["slippage_bps"] - 0.03,
                f"+{inc:.3f} bps\n(+{pct:.0f}%) vs Outright",
                ha="center",
                va="top",
                fontsize=9,
                color="white",
                fontweight="bold"
            )

    plt.tight_layout()
    _save("08_spread_vs_outright.png")


# =====================================================
# SLIDE 4c — Pre-Window Urgency Premium (P5-11)
# =====================================================

def plot_pre_window_urgency(block_df):
    """
    P5-11: Bin Pre-Window blocks by minutes-before-window-open and plot
    exposure-weighted slippage_bps split by direction (Buy/Sell).

    Motivation: window_continuous_regression pre_minutes coefficient is
    insignificant (p=0.90), but a linear regression on fat-tailed data
    cannot detect non-linear urgency gradients. This non-parametric chart
    reveals whether slippage rises as blocks execute closer to the window.

    X-axis: distance from window open (far-left = calm, far-right = urgent)
    Y-axis: exposure-weighted slippage_bps
    """

    df = block_df.copy()

    # Pre-Window blocks only (LAST_EXECUTION < window_start_utc)
    df = df[df["window_bucket"] == "Pre-Window"].copy()
    df = df.dropna(subset=["start_offset_minutes", "slippage_bps", "abs_exposure_usd"])
    df = df[df["abs_exposure_usd"] > 0]

    # Minutes before window open (positive = earlier execution)
    # start_offset_minutes = FIRST_EXECUTION - window_start_utc (negative for Pre-Window)
    df["minutes_before"] = -df["start_offset_minutes"]

    # Restrict to blocks that actually started before the window
    df = df[df["minutes_before"] >= 0]

    # Bins ordered far -> close (urgency gradient reads left to right)
    bins   = [0, 5, 15, 30, 60, np.inf]
    labels = ["60+ min", "30-60 min", "15-30 min", "5-15 min", "0-5 min"]

    # Assign bins then reverse-map so "60+ min" catches the largest values
    bins_reversed   = [0, 5, 15, 30, 60, np.inf]
    labels_fwd      = ["0-5", "5-15", "15-30", "30-60", "60+"]
    df["_bin_fwd"]  = pd.cut(
        df["minutes_before"],
        bins=bins_reversed,
        labels=labels_fwd,
        right=True,
    )

    # Map to display labels (reversed order for urgency gradient)
    _fwd_to_display = {
        "0-5":   "0-5 min",
        "5-15":  "5-15 min",
        "15-30": "15-30 min",
        "30-60": "30-60 min",
        "60+":   "60+ min",
    }
    display_order = ["60+ min", "30-60 min", "15-30 min", "5-15 min", "0-5 min"]
    df["urgency_bin"] = df["_bin_fwd"].map(_fwd_to_display)

    if "direction" not in df.columns:
        print("[WARN] No direction column found for plot_pre_window_urgency; skipping.")
        return

    # Exposure-weighted slippage_bps per bin x direction
    records = []
    for bin_label in display_order:
        sub = df[df["urgency_bin"] == bin_label]
        for direction in ["Buy", "Sell"]:
            grp = sub[sub["direction"] == direction]
            n = len(grp)
            w_sum = grp["abs_exposure_usd"].sum()
            if n == 0 or w_sum == 0:
                records.append({
                    "bin": bin_label, "direction": direction,
                    "slippage_bps": np.nan, "n": 0,
                })
                continue
            w_bps = np.average(grp["slippage_bps"], weights=grp["abs_exposure_usd"])
            records.append({
                "bin": bin_label, "direction": direction,
                "slippage_bps": w_bps, "n": n,
            })

    plot_df = pd.DataFrame(records)
    pivot   = plot_df.pivot(index="bin", columns="direction", values="slippage_bps")
    n_pivot = plot_df.pivot(index="bin", columns="direction", values="n")
    pivot   = pivot.reindex(display_order)
    n_pivot = n_pivot.reindex(display_order)

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6))

    x     = np.arange(len(display_order))
    width = 0.35

    buy_vals  = pivot["Buy"].values  if "Buy"  in pivot.columns else np.full(len(display_order), np.nan)
    sell_vals = pivot["Sell"].values if "Sell" in pivot.columns else np.full(len(display_order), np.nan)

    bars_buy  = ax.bar(x - width / 2, buy_vals,  width,
                       label="Buy",  color="#1f4e79", edgecolor="black", linewidth=0.7)
    bars_sell = ax.bar(x + width / 2, sell_vals, width,
                       label="Sell", color="#4f81bd", edgecolor="black", linewidth=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(display_order, fontsize=11)
    ax.set_xlabel("Minutes Before Window Open  (left = calm, right = urgent)", fontsize=11)
    ax.set_ylabel("Slippage (bps, exposure-weighted)", fontsize=11)
    ax.set_title(
        "Pre-Window Urgency Premium\n"
        "Does slippage rise as execution approaches the settlement window?",
        fontsize=13, pad=12,
    )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(fontsize=11, frameon=False)

    # Block-count annotations
    for i in range(len(display_order)):
        nb = int(n_pivot["Buy"].iloc[i])  if "Buy"  in n_pivot.columns else 0
        ns = int(n_pivot["Sell"].iloc[i]) if "Sell" in n_pivot.columns else 0
        bv = buy_vals[i]
        sv = sell_vals[i]
        if not np.isnan(bv) and nb > 0:
            offset = abs(bv) * 0.05 + 0.01
            ax.text(i - width / 2, bv + offset, f"n={nb}",
                    ha="center", va="bottom", fontsize=8, color="#1f4e79")
        if not np.isnan(sv) and ns > 0:
            offset = abs(sv) * 0.05 + 0.01
            ax.text(i + width / 2, sv + offset, f"n={ns}",
                    ha="center", va="bottom", fontsize=8, color="#4f81bd")

    plt.tight_layout()
    _save("04c_pre_window_urgency.png")


# =====================================================
# SLIDE 4d — Per-Exchange Window Timing Small Multiples (P5-12)
# =====================================================

def plot_window_timing_by_exchange(block_df):
    """
    P5-12: Small-multiple version of plot_window_timing, one panel per
    exchange (top 8 by classified block count).

    Motivation: the aggregate scatter hides the fact that CME executions
    cluster tightly in a 30-second window (19:59:31-19:59:59) while EUREX
    executions are spread across a 60-minute period - very different patterns
    that are invisible in the combined chart.

    X-axis: start_offset_minutes  (FIRST_EXECUTION - window_open)
    Y-axis: finish_offset_minutes (LAST_EXECUTION  - window_close)
    Clipped to +-120 minutes; color-coded by bucket.
    """

    label_map = {
        "Chicago Mercantile Exchange (CME)":  "CME",
        "New York Mercantile Exchange":        "NYMEX",
        "Commodity Exchange of New York":      "COMEX",
        "EUREX":                               "EUREX",
        "ICE Futures Europe Commodities":      "ICE EU Comd",
        "ICE Futures Europe Financials":       "ICE EU Fin",
        "ICE Futures U.S. (NYBOT)":            "ICE US",
        "London Metals Exchange":              "LME",
        "Montreal Exchange":                   "Montreal",
        "EURONEXT Paris":                      "Euronext",
        "Sydney Futures Exchange":             "Sydney",
        "Osaka Exchange":                      "Osaka",
        "Singapore Exchange":                  "SGX",
        "Winnipeg Commodity Exchange":         "Winnipeg",
        "MIAX Futures Exchange":               "MIAX",
        "Hong Kong Futures Exchange":          "HKEX",
    }

    bucket_colors = {
        "Pre-Window":      "#8c8c8c",
        "Fully-In-Window": "#2ca02c",
        "Crosses-Window":  "#1f4e79",
        "Post-Window":     "#4f81bd",
    }

    clip = 120

    df = block_df.copy()
    df = df[df["window_bucket"].notna()].copy()
    df = df.dropna(subset=["start_offset_minutes", "finish_offset_minutes"])
    df = df[
        (df["start_offset_minutes"].abs()  <= clip) &
        (df["finish_offset_minutes"].abs() <= clip)
    ].copy()

    # Select top 8 exchanges by classified block count
    top_exchanges = (
        df.groupby("EXCHANGE_NAME")
        .size()
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )

    n_panels = len(top_exchanges)
    ncols    = 4
    nrows    = (n_panels + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 5, nrows * 4.5),
        sharex=True,
        sharey=True,
    )
    axes_flat = axes.flatten() if n_panels > 1 else [axes]

    for ax_idx, exchange in enumerate(top_exchanges):
        ax   = axes_flat[ax_idx]
        sub  = df[df["EXCHANGE_NAME"] == exchange]
        label = label_map.get(exchange, exchange)

        # Shade Fully-In-Window region
        ax.fill_betweenx(
            y=[-clip, 0], x1=0, x2=clip,
            alpha=0.06, color="#2ca02c", zorder=0,
        )

        for bucket, color in bucket_colors.items():
            bsub = sub[sub["window_bucket"] == bucket]
            if len(bsub) == 0:
                continue
            ax.scatter(
                bsub["start_offset_minutes"],
                bsub["finish_offset_minutes"],
                c=color, alpha=0.45, s=10,
                label=bucket, rasterized=True,
            )

        ax.axvline(0, color="black", linewidth=1.0, linestyle="--", zorder=3)
        ax.axhline(0, color="black", linewidth=1.0, linestyle=":",  zorder=3)

        ax.set_xlim(-clip, clip)
        ax.set_ylim(-clip, clip)
        ax.set_title(f"{label}  (n={len(sub):,})", fontsize=11, pad=4)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Hide unused panels
    for ax_idx in range(n_panels, len(axes_flat)):
        axes_flat[ax_idx].set_visible(False)

    # Shared axis labels
    fig.text(0.5,  0.02, "First Execution - Window Open  (minutes)",  ha="center", fontsize=11)
    fig.text(0.02, 0.5,  "Last Execution - Window Close  (minutes)",  va="center", fontsize=11, rotation="vertical")

    fig.suptitle(
        "Block Execution Timing by Exchange\n"
        "Relative to Settlement Window (+-120 min clip)",
        fontsize=14, y=1.01,
    )

    # Single shared legend (build from first panel)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=c, markersize=8, label=b)
        for b, c in bucket_colors.items()
    ]
    handles += [
        plt.Line2D([0], [0], color="black", linewidth=1.0, linestyle="--", label="Window opens  (x=0)"),
        plt.Line2D([0], [0], color="black", linewidth=1.0, linestyle=":",  label="Window closes (y=0)"),
    ]
    fig.legend(
        handles=handles, loc="lower center",
        bbox_to_anchor=(0.5, -0.04), ncol=3,
        fontsize=10, frameon=False,
    )

    plt.tight_layout(rect=[0.03, 0.05, 1.0, 0.99])
    _save("04d_window_timing_by_exchange.png")


# =====================================================
# SLIDE 9 — Weekly Slippage Time-Series (P5-14)
# =====================================================

def plot_weekly_slippage_trend(df):
    """
    P5-14: Rolling 4-week exposure-weighted slippage by sector (SEC_TYP2).

    Dataset spans ~358 calendar days (2025-02-10 to 2026-02-02).
    Each week is a Monday-anchored ISO week. The rolling 4-week average
    smooths out single-week noise while preserving regime changes.

    Motivation: directly addresses the spec "identify drivers" requirement
    with a temporal dimension; reveals whether execution quality degraded
    or improved over the period, and flags event-driven slippage spikes.

    Uses transaction-level df (not block_summary) so that week boundaries
    map to trade dates rather than first-execution timestamps.
    """

    data = df.copy()
    data = data.dropna(subset=["trade_dt", "slippage_usd"])
    data["trade_dt"] = pd.to_datetime(data["trade_dt"])

    # Use settlement denominator when available (FIX 3 consistency)
    if "abs_settlement_exposure_usd" in data.columns:
        data["weight"] = data["abs_settlement_exposure_usd"]
    elif "exposure_usd" in data.columns:
        data["weight"] = data["exposure_usd"].abs()
    else:
        print("[WARN] No exposure column found for plot_weekly_slippage_trend; skipping.")
        return

    data = data[data["weight"] > 0]

    # ISO week label (Monday-anchored)
    data["week"] = data["trade_dt"].dt.to_period("W-MON").dt.start_time

    # Sectors to show
    sectors = ["BDFUT", "CMFUT", "RATEFUT", "INDEX"]
    sector_colors = {
        "BDFUT":   "#1f4e79",
        "CMFUT":   "#d62728",
        "RATEFUT": "#2ca02c",
        "INDEX":   "#ff7f0e",
    }

    # Weekly exposure-weighted slippage_bps per sector
    records = []
    for sector in sectors:
        sub = data[data["SEC_TYP2"] == sector]
        if sub.empty:
            continue

        def _week_bps(g):
            w = g["weight"].values
            s = g["slippage_usd"].values / g["weight"].values * 10000
            return pd.Series({
                "slippage_bps": np.average(s, weights=w),
                "total_weight": w.sum(),
            })

        weekly = (
            sub.groupby("week")
            .apply(_week_bps)
            .reset_index()
        )
        weekly = weekly.sort_values("week")
        # Rolling 4-week mean (smoothed line)
        weekly["roll_bps"] = (
            weekly["slippage_bps"]
            .rolling(window=4, min_periods=1)
            .mean()
        )
        weekly["sector"] = sector
        records.append(weekly)

    if not records:
        print("[WARN] No sector data for plot_weekly_slippage_trend; skipping.")
        return

    combined = pd.concat(records, ignore_index=True)

    # ----------------------------------------------------------
    # Plot
    # ----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 6))

    for sector in sectors:
        sub = combined[combined["sector"] == sector].sort_values("week")
        if sub.empty:
            continue
        color = sector_colors.get(sector, "#333333")
        # Raw weekly dots: faint
        ax.scatter(sub["week"], sub["slippage_bps"],
                   color=color, alpha=0.2, s=8, zorder=2)
        # 4-week rolling line: solid
        ax.plot(sub["week"], sub["roll_bps"],
                color=color, linewidth=1.8, label=sector, zorder=3)

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xlabel("Trade Week (Monday)", fontsize=11)
    ax.set_ylabel("Slippage (bps, exposure-weighted)", fontsize=11)
    ax.set_title(
        "Weekly Slippage Trend by Sector  (4-week rolling average)\n"
        "Dots = weekly raw; lines = 4-week smoothed",
        fontsize=13, pad=12,
    )

    ax.legend(fontsize=10, frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.autofmt_xdate(rotation=35, ha="right")

    plt.tight_layout()
    _save("09_weekly_slippage_trend.png")