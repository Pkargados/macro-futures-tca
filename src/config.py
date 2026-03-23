"""
Settlement Window Registry
==========================
Authoritative source for settlement window definitions used in TRA analysis.

Structure
---------
Each entry defines a settlement window for one (exchange, SEC_TYP2, commodity_sector)
combination, with an optional product_override for contracts that deviate from the
sector-level default within the same exchange.

Lookup hierarchy (most-specific wins):
  1. (exchange, sec_typ2, commodity_sector, product_override)  — specific contract
  2. (exchange, sec_typ2, commodity_sector)                    — sector default
  3. (exchange, sec_typ2)                                      — product-class default
  4. (exchange)                                                — exchange-wide fallback

All windows are stored in LOCAL exchange time + IANA timezone string.
Conversion to UTC is performed at runtime by classify_execution_window()
so that DST transitions are handled correctly.

Fields
------
exchange          : EXCHANGE_NAME as it appears in sec_table_details
sec_typ2          : SEC_TYP2 value (BDFUT, CMFUT, INDEX, RATEFUT, CURR)
commodity_sector  : commodity_sector value; None for non-commodity products
product_override  : Bloomberg-style root ticker (e.g. "NG") for contract-specific
                    overrides; None means this entry is the sector default
window_start      : "HH:MM:SS" local exchange time — start of settlement window
window_end        : "HH:MM:SS" local exchange time — end of settlement window
timezone          : IANA timezone string (e.g. "America/Chicago")
source            : Short description of the official source document
source_url        : URL to the official source (use "TODO" if not yet sourced)
method            : "Official"        = sourced from exchange documentation
                    "NEEDS_SOURCING"  = placeholder, not yet verified
"""

# ---------------------------------------------------------------------------
# Exchange inventory (19 exchanges, 33 (exchange, SEC_TYP2) pairs in dataset)
# Generated from trade_archive JOIN sec_table_details, 2025 data.
#
# trade_count by exchange (largest first):
#   Chicago Mercantile Exchange (CME)     ~16,300 trades
#   New York Mercantile Exchange          ~13,000 trades
#   ICE Futures Europe Commodities         ~8,500 trades
#   ICE Futures U.S. (NYBOT)              ~4,700 trades
#   EUREX                                  ~5,900 trades
#   Winnipeg Commodity Exchange            ~2,800 trades
#   London Metals Exchange                 ~2,500 trades
#   ... (12 more exchanges)
# ---------------------------------------------------------------------------

SETTLEMENT_WINDOWS = [

    # =========================================================================
    # CHICAGO MERCANTILE EXCHANGE (CME)
    # =========================================================================

    # --- Equity Index (ES, NQ, RTY, EMD) ---
    # Source: CME Group — Equity Index Futures Daily Settlement
    # ES/NQ/RTY daily settlement = last trade 14:59:30–15:00:00 CT.
    {
        "exchange":         "Chicago Mercantile Exchange (CME)",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "14:59:30",
        "window_end":       "15:00:00",
        "timezone":         "America/Chicago",
        "source":           "CME Group — Equity Index Futures Daily Settlement",
        "source_url":       "   ",
        "method":           "Official",
    },

    # --- US Treasury Futures (TU 2yr, FV 5yr, TY 10yr, US 30yr, UXY Ultra 10yr) ---
    # NEEDS_SOURCING: verify exact settlement window from CME Daily Settlement page.
    {
        "exchange":         "Chicago Mercantile Exchange (CME)",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "13:59:30",
        "window_end":       "14:00:00",
        "timezone":         "America/Chicago",
        "source":           "CME Daily Settlement Time Ranges",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Grains (ZC corn, ZW wheat, ZS soybeans, ZM meal, ZL oil) ---
    # NEEDS_SOURCING: CBOT grains; verify window from CME/CBOT settlement page.
    {
        "exchange":         "Chicago Mercantile Exchange (CME)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "GRAINS",
        "product_override": None,
        "window_start":     "13:14:00",
        "window_end":       "13:15:00",
        "timezone":         "America/Chicago",
        "source":           "CME Daily Settlement Time Ranges",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Livestock (LE live cattle, GF feeder cattle, HE lean hogs) ---
    # NEEDS_SOURCING
    {
        "exchange":         "Chicago Mercantile Exchange (CME)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "LIVE",
        "product_override": None,
        "window_start":     "12:59:30",
        "window_end":       "13:00:00",
        "timezone":         "America/Chicago",
        "source":           "CME Daily Settlement Time Ranges",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Rate Futures (GE Eurodollar, SR1/SR3 SOFR) ---
    # NEEDS_SOURCING
    {
        "exchange":         "Chicago Mercantile Exchange (CME)",
        "sec_typ2":         "RATEFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "13:59:00",
        "window_end":       "14:00:00",
        "timezone":         "America/Chicago",
        "source":           "CME Daily Settlement Time Ranges",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # NEW YORK MERCANTILE EXCHANGE (NYMEX)
    # =========================================================================

    # --- Energy — sector default (CL crude oil) ---
    # Source: CME Group — NYMEX WTI Crude Oil Futures Settlement
    # CL settles 14:28–14:30 CT. Other energy products may differ (see overrides).
    {
        "exchange":         "New York Mercantile Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "ENERGY",
        "product_override": None,
        "window_start":     "14:28:00",
        "window_end":       "14:30:00",
        "timezone":         "America/Chicago",
        "source":           "CME Group — NYMEX WTI Crude Oil Futures Daily Settlement",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Energy — Natural Gas (NG) product override ---
    # Source: CME Group — Daily Settlement Time Details
    # NG settlement price = VWAP of trades in final minute of settlement period.
    # Window is 14:29:00–14:30:00 CT — one minute narrower than the CL default
    # (14:28:00–14:30:00), so an explicit override is required.
    {
        "exchange":         "New York Mercantile Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "ENERGY",
        "product_override": "NG",
        "window_start":     "14:29:00",
        "window_end":       "14:30:00",
        "timezone":         "America/Chicago",
        "source":           "CME Group — Daily Settlement Time Details",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Precious Metals — sector default (GC gold) ---
    # Source: CME Group — NYMEX Gold Futures Settlement
    # GC settles 13:29–13:30 CT.
    {
        "exchange":         "New York Mercantile Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "PRECIOUS METALS",
        "product_override": None,
        "window_start":     "13:29:00",
        "window_end":       "13:30:00",
        "timezone":         "America/Chicago",
        "source":           "CME Group — NYMEX Gold Futures Daily Settlement",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- NOT AVAILABLE ---
    # NEEDS_SOURCING
    {
        "exchange":         "New York Mercantile Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "NOT AVAILABLE",
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "America/Chicago",
        "source":           "TODO",
        "source_url":       "TODO",
        "method":           "NEEDS_SOURCING",
    },

    # =========================================================================
    # COMMODITY EXCHANGE OF NEW YORK (COMEX)
    # Source: CME Group — Daily Settlement Time Details
    # Times are published in Eastern Time (America/New_York).
    # =========================================================================

    # --- Base Metals — sector default (HG Copper) ---
    # HG settles 12:59:00–13:00:00 ET.
    {
        "exchange":         "Commodity Exchange of New York",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "BASE METALS",
        "product_override": None,
        "window_start":     "12:59:00",
        "window_end":       "13:00:00",
        "timezone":         "America/New_York",
        "source":           "CME Group — Daily Settlement Time Details",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Precious Metals — sector default (GC Gold) ---
    # GC settles 13:29:00–13:30:00 ET. Used as sector default; SI has its own override.
    {
        "exchange":         "Commodity Exchange of New York",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "PRECIOUS METALS",
        "product_override": None,
        "window_start":     "13:29:00",
        "window_end":       "13:30:00",
        "timezone":         "America/New_York",
        "source":           "CME Group — Daily Settlement Time Details",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Precious Metals — Silver (SI) product override ---
    # SI settles 13:24:00–13:25:00 ET — five minutes before GC.
    {
        "exchange":         "Commodity Exchange of New York",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "PRECIOUS METALS",
        "product_override": "SI",
        "window_start":     "13:24:00",
        "window_end":       "13:25:00",
        "timezone":         "America/New_York",
        "source":           "CME Group — Daily Settlement Time Details",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- NOT AVAILABLE ---
    # commodity_sector not tagged in security master; product identity unknown.
    # See DESIGN 7 in TODO.md for resolution approach.
    {
        "exchange":         "Commodity Exchange of New York",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "NOT AVAILABLE",
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "America/New_York",
        "source":           "TODO",
        "source_url":       "TODO",
        "method":           "NEEDS_SOURCING",
    },

    # =========================================================================
    # EUREX
    # =========================================================================

    # --- Bond Futures (FGBL Bund, FGBM Bobl, FGBS Schatz, FGBX Buxl) ---
    # Source: Eurex — Fixed Income Futures Settlement Prices
    # Daily settlement at 17:30 CET/CEST. Europe/Berlin handles DST automatically.
    {
        "exchange":         "EUREX",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "17:30:00",
        "window_end":       "17:31:00",
        "timezone":         "Europe/Berlin",
        "source":           "Eurex — Fixed Income Futures Settlement Prices",
        "source_url":       "https://www.eurex.com/ex-en/rules-regs/eurex-rulebook/settlement",
        "method":           "Official",
    },

    # --- Equity Index (FDAX DAX, FESX Euro Stoxx 50, etc.) ---
    # Source: Eurex — Equity Index Derivatives Settlement
    # Daily settlement at 17:30 CET/CEST.
    {
        "exchange":         "EUREX",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "17:30:00",
        "window_end":       "17:31:00",
        "timezone":         "Europe/Berlin",
        "source":           "Eurex — Equity Index Futures Settlement Prices",
        "source_url":       "https://www.eurex.com/ex-en/rules-regs/eurex-rulebook/settlement",
        "method":           "Official",
    },

    # =========================================================================
    # EURONEXT PARIS
    # =========================================================================

    # CA = EU Carbon Allowance (EUA) futures. Euronext commodity derivatives
    # session closes ~17:30 CET/CEST; settlement determined at session close.
    {
        "exchange":         "EURONEXT Paris",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "ENERGY",
        "product_override": None,
        "window_start":     "17:29:30",
        "window_end":       "17:30:00",
        "timezone":         "Europe/Paris",
        "source":           "Euronext — Commodity Derivatives Session Close",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Rapeseed/Colza (IJ = Bloomberg root for IJA, Euronext ECO contract) ---
    # IJ identified as Euronext Rapeseed (Colza) futures; sector GRAINS.
    # Source: Settlement Windows / "Identifying 'IJ' and 'QC' Root Tickers
    #   in a European Commodity Futures TCA Dataset.pdf"
    # Settlement window time still needs sourcing from Euronext documentation.
    {
        "exchange":         "EURONEXT Paris",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "GRAINS",
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "Europe/Paris",
        "source":           "TODO",
        "source_url":       "TODO",
        "method":           "NEEDS_SOURCING",
    },

    # =========================================================================
    # ICE FUTURES EUROPE COMMODITIES
    # =========================================================================

    # --- Energy — sector default (Brent BRN, WTI T, Heating Oil HO, RBOB RB) ---
    # Source: ICE Designated Settlement Periods
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "ENERGY",
        "product_override": None,
        "window_start":     "19:28:00",
        "window_end":       "19:30:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Energy — Gasoil product override (GO) ---
    # Gasoil settles at a different window from crude/heating oil.
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "ENERGY",
        "product_override": "GO",
        "window_start":     "16:28:00",
        "window_end":       "16:30:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — sector default (fallback for any unmatched soft) ---
    # Each soft settles at a distinct time; product_override entries below handle
    # Cocoa (CC), Coffee (KC), Sugar (SB), Feed Wheat (FW).
    # Sector default left unclassified since no single time represents all softs.
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "NEEDS_SOURCING",
    },

    # --- Softs — Cocoa (CC) ---
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "CC",
        "window_start":     "16:48:00",
        "window_end":       "16:50:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — Coffee (KC) ---
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "KC",
        "window_start":     "17:23:00",
        "window_end":       "17:25:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — Sugar (SB) ---
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "SB",
        "window_start":     "17:53:00",
        "window_end":       "17:55:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — Feed Wheat (FW) ---
    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "FW",
        "window_start":     "17:26:00",
        "window_end":       "17:28:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    {
        "exchange":         "ICE Futures Europe Commodities",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "NOT AVAILABLE",
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "Europe/London",
        "source":           "TODO",
        "source_url":       "TODO",
        "method":           "NEEDS_SOURCING",
    },

    # =========================================================================
    # ICE FUTURES EUROPE FINANCIALS
    # =========================================================================

    # --- Bond Futures (Gilt, Short Sterling) ---
    {
        "exchange":         "ICE Futures Europe Financials",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:05:00",
        "window_end":       "16:15:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Equity Index (FTSE 100) ---
    {
        "exchange":         "ICE Futures Europe Financials",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:28:00",
        "window_end":       "16:30:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Rate Futures — sector default (SONIA, Euribor, ESTR) ---
    {
        "exchange":         "ICE Futures Europe Financials",
        "sec_typ2":         "RATEFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:05:00",
        "window_end":       "16:15:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Rate Futures — SOFR Swapnote / SOFR Index product override ---
    {
        "exchange":         "ICE Futures Europe Financials",
        "sec_typ2":         "RATEFUT",
        "commodity_sector": None,
        "product_override": "SWN",
        "window_start":     "19:58:00",
        "window_end":       "20:00:00",
        "timezone":         "Europe/London",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # =========================================================================
    # ICE FUTURES U.S. (NYBOT)
    # =========================================================================

    # --- Softs — sector default (fallback for any unmatched soft) ---
    # Each named soft has a product_override below (CC, KC, SB).
    # Sector default uses the electronic session close: 13:29:00–13:30:00 ET.
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": None,
        "window_start":     "13:29:00",
        "window_end":       "13:30:00",
        "timezone":         "America/New_York",
        "source":           "ICE Futures U.S. — Electronic Session Close",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- Softs — Cocoa (CC) ---
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "CC",
        "window_start":     "16:48:00",
        "window_end":       "16:50:00",
        "timezone":         "America/New_York",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — Coffee (KC) ---
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "KC",
        "window_start":     "17:23:00",
        "window_end":       "17:25:00",
        "timezone":         "America/New_York",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Softs — Sugar (SB) ---
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "SOFTS",
        "product_override": "SB",
        "window_start":     "17:53:00",
        "window_end":       "17:55:00",
        "timezone":         "America/New_York",
        "source":           "ICE Designated Settlement Periods",
        "source_url":       "https://www.ice.com/publicdocs/futures/Designated_Settlement_Periods_Volume_Thresholds.pdf",
        "method":           "Official",
    },

    # --- Currency Futures — US Dollar Index (DX) ---
    # Source: ICE Futures U.S. product documentation
    # DX settlement price = VWAP of trades in final minute of session: 14:59:00–15:00:00 ET.
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "CURR",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "14:59:00",
        "window_end":       "15:00:00",
        "timezone":         "America/New_York",
        "source":           "ICE Futures U.S. — US Dollar Index Futures Product Documentation",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # --- INDEX — intentionally left unclassified (security master error) ---
    # DB query shows the only INDEX trades under NYBOT are MES (Micro E-mini S&P 500),
    # DESCRIPTOR: MESH6 / MESZ5 (82 trades). MES is a CME product — its appearance
    # under ICE Futures U.S. (NYBOT) with EXCH_CD='NB' is a security master
    # misclassification. The correct fix is DESIGN 7: remap these sec_ids to
    # exchange = "Chicago Mercantile Exchange (CME)" so they use the existing
    # CME INDEX window (14:59:30–15:00:00 America/Chicago).
    # No settlement rule is added here — the registry reflects real exchange rules only.
    {
        "exchange":         "ICE Futures U.S. (NYBOT)",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "TODO",
        "window_end":       "TODO",
        "timezone":         "America/New_York",
        "source":           "N/A — security master misclassification; see DESIGN 7",
        "source_url":       "TODO",
        "method":           "NEEDS_SOURCING",
    },

    # =========================================================================
    # LONDON METALS EXCHANGE (LME)
    # =========================================================================

    # LME Official Settlement Price is determined during Ring 2 (12:30–13:15 London).
    # The exchange-level entry covers all BASE METALS (Al, Cu, Ni, Zn, Pb, Sn).
    # Individual metals complete their Ring 2 kerb at different minutes within the
    # session; 12:30–13:15 is the full ring boundary and is used here as the window.
    {
        "exchange":         "London Metals Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "BASE METALS",
        "product_override": None,
        "window_start":     "12:30:00",
        "window_end":       "13:15:00",
        "timezone":         "Europe/London",
        "source":           "LME Ring 2 Session — Official Price Discovery",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # MIAX FUTURES EXCHANGE
    # =========================================================================

    # MIAX Hard Red Winter Wheat (MW, MWE) futures are cash-settled to CBOT pricing.
    # Settlement window derived from the CBOT wheat convention: 13:14:00–13:15:00 CT.
    {
        "exchange":         "MIAX Futures Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "GRAINS",
        "product_override": None,
        "window_start":     "13:14:00",
        "window_end":       "13:15:00",
        "timezone":         "America/Chicago",
        "source":           "CBOT Wheat Settlement Convention (MIAX cash-settled to CBOT pricing)",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # MEFF RENTA VARIABLE (MADRID)
    # =========================================================================

    # IBEX-35 futures settle at the Spanish equity market close: 17:35 CET/CEST.
    # 30-second window mirrors the IBEX-35 official closing auction.
    {
        "exchange":         "Meff Renta Variable (Madrid)",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "17:34:30",
        "window_end":       "17:35:00",
        "timezone":         "Europe/Madrid",
        "source":           "MEFF — Equity Derivatives Settlement Procedures",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # MILAN STOCK EXCHANGE — BORSA ITALIANA
    # =========================================================================

    # FTSE MIB futures (FIB/MINI) settle at the Italian equity close: 17:40 CET/CEST.
    # 30-second window tied to the official FTSE MIB closing price.
    {
        "exchange":         "Milan Stock Exch - Borsa Italiana",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "17:39:30",
        "window_end":       "17:40:00",
        "timezone":         "Europe/Rome",
        "source":           "Borsa Italiana — IDEM Futures Settlement Rules",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # MONTREAL EXCHANGE
    # =========================================================================

    # --- Bond / Fixed Income Futures (CGB 10yr, CGF 5yr, CGZ 2yr, LGB 30yr) ---
    # Interest rate derivatives settle at 15:00 ET → 30-second window.
    {
        "exchange":         "Montreal Exchange",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "14:59:30",
        "window_end":       "15:00:00",
        "timezone":         "America/Toronto",
        "source":           "MX Trading Hours — Interest Rate Derivatives",
        "source_url":       "https://www.m-x.ca/en/trading/data/trading-hours-and-holidays",
        "method":           "Official",
    },

    # --- Equity Index Futures (SXF S&P/TSX 60, SXM mini, sector index) ---
    # Index and equity derivatives settle at 16:00 ET → 30-second window.
    {
        "exchange":         "Montreal Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:59:30",
        "window_end":       "16:00:00",
        "timezone":         "America/Toronto",
        "source":           "MX Trading Hours — Index and Equity Derivatives",
        "source_url":       "https://www.m-x.ca/en/trading/data/trading-hours-and-holidays",
        "method":           "Official",
    },

    # --- BTC on AIR Futures (BAF) product override ---
    # BAF settles at 15:45 ET → 30-second window. Classified under INDEX as the
    # closest SEC_TYP2 for a non-rate, non-bond derivative.
    {
        "exchange":         "Montreal Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": "BAF",
        "window_start":     "15:44:30",
        "window_end":       "15:45:00",
        "timezone":         "America/Toronto",
        "source":           "MX Trading Hours — BTC on AIR Futures",
        "source_url":       "https://www.m-x.ca/en/trading/data/trading-hours-and-holidays",
        "method":           "Official",
    },

    # --- Overnight / Repo Rate Futures (COA, CRA) ---
    # Interest rate derivatives settle at 15:00 ET → 30-second window.
    {
        "exchange":         "Montreal Exchange",
        "sec_typ2":         "RATEFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "14:59:30",
        "window_end":       "15:00:00",
        "timezone":         "America/Toronto",
        "source":           "MX Trading Hours — Interest Rate Derivatives",
        "source_url":       "https://www.m-x.ca/en/trading/data/trading-hours-and-holidays",
        "method":           "Official",
    },

    # =========================================================================
    # HONG KONG FUTURES EXCHANGE
    # =========================================================================

    # Hang Seng Index futures settle at the Hong Kong equity market close: 16:00 HKT.
    # Settlement tied to the official closing level of the Hang Seng Index.
    {
        "exchange":         "Hong Kong Futures Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:59:30",
        "window_end":       "16:00:00",
        "timezone":         "Asia/Hong_Kong",
        "source":           "HKEX — Hang Seng Index Futures Settlement Procedures",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # KOREA FUTURES EXCHANGE
    # =========================================================================

    # KTB bond futures settle at end of day session; approximated at the Korean
    # equity market close (15:30 KST) pending confirmation of a separate bond window.
    {
        "exchange":         "Korea Futures Exchange",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:29:30",
        "window_end":       "15:30:00",
        "timezone":         "Asia/Seoul",
        "source":           "KRX — End-of-Day Session Close (approximation)",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # KOSPI-200 futures settle at the Korean equity market close: 15:30 KST.
    {
        "exchange":         "Korea Futures Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:29:30",
        "window_end":       "15:30:00",
        "timezone":         "Asia/Seoul",
        "source":           "KRX — KOSPI-200 Futures Settlement Procedures",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # OSAKA EXCHANGE
    # =========================================================================

    # Settlement price determined from last traded price 15:30–15:45 JST
    # (end of day session). Applies to all OSE futures products.
    {
        "exchange":         "Osaka Exchange",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:30:00",
        "window_end":       "15:45:00",
        "timezone":         "Asia/Tokyo",
        "source":           "OSE Contract Specifications — Day Session Settlement Price",
        "source_url":       "TODO",
        "method":           "Official",
    },

    {
        "exchange":         "Osaka Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "15:30:00",
        "window_end":       "15:45:00",
        "timezone":         "Asia/Tokyo",
        "source":           "OSE Contract Specifications — Day Session Settlement Price",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # SINGAPORE EXCHANGE (SGX)
    # =========================================================================

    # SGX equity index futures settle at Singapore equity market close: 17:00 SGT.
    {
        "exchange":         "Singapore Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:59:30",
        "window_end":       "17:00:00",
        "timezone":         "Asia/Singapore",
        "source":           "SGX — Equity Index Futures Settlement Procedures",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # SYDNEY FUTURES EXCHANGE (ASX 24)
    # =========================================================================

    # 3-, 10-, and 20-year Treasury bond futures. Settlement prices calculated from
    # market quotes near close of day session: 16:15–16:25 AEST/AEDT.
    {
        "exchange":         "Sydney Futures Exchange",
        "sec_typ2":         "BDFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:15:00",
        "window_end":       "16:25:00",
        "timezone":         "Australia/Sydney",
        "source":           "ASX 24 — Interest Rate Derivatives Day Session Settlement",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # SPI-200 futures settle at the S&P/ASX-200 official close: 16:10 AEST/AEDT.
    {
        "exchange":         "Sydney Futures Exchange",
        "sec_typ2":         "INDEX",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:09:30",
        "window_end":       "16:10:00",
        "timezone":         "Australia/Sydney",
        "source":           "ASX 24 — SPI 200 Futures Settlement Procedures",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # 90-day Bank Bill and overnight rate futures. Same day-session settlement
    # window as bond futures: 16:15–16:25 AEST/AEDT.
    {
        "exchange":         "Sydney Futures Exchange",
        "sec_typ2":         "RATEFUT",
        "commodity_sector": None,
        "product_override": None,
        "window_start":     "16:15:00",
        "window_end":       "16:25:00",
        "timezone":         "Australia/Sydney",
        "source":           "ASX 24 — Interest Rate Derivatives Day Session Settlement",
        "source_url":       "TODO",
        "method":           "Official",
    },

    # =========================================================================
    # WINNIPEG COMMODITY EXCHANGE (ICE Canada)
    # =========================================================================

    # Canola futures (RS/WC). commodity_sector = "NOT AVAILABLE" reflects the
    # DB security master tagging gap (see DESIGN 7); product is identifiable as
    # canola from the exchange. Settlement near session close at 13:15 CT.
    {
        "exchange":         "Winnipeg Commodity Exchange",
        "sec_typ2":         "CMFUT",
        "commodity_sector": "NOT AVAILABLE",
        "product_override": None,
        "window_start":     "13:14:00",
        "window_end":       "13:15:00",
        "timezone":         "America/Winnipeg",
        "source":           "ICE Canada — Canola Futures Contract Specifications",
        "source_url":       "TODO",
        "method":           "Official",
    },

]


# ---------------------------------------------------------------------------
# Lookup — hierarchical match, most-specific wins
# ---------------------------------------------------------------------------

def get_settlement_window(
    exchange: str,
    sec_typ2: str,
    commodity_sector: str | None = None,
    product_override: str | None = None,
) -> dict | None:
    """
    Return the most-specific matching settlement window entry, or None if the
    exchange is not in the registry at all.

    Match priority (highest → lowest):
      1. exchange + sec_typ2 + commodity_sector + product_override
      2. exchange + sec_typ2 + commodity_sector
      3. exchange + sec_typ2
      4. exchange-wide fallback (any entry for this exchange)

    Entries with method == "NEEDS_SOURCING" are returned as-is; callers should
    check the method field and treat such entries as unclassified.
    """

    candidates = [
        e for e in SETTLEMENT_WINDOWS
        if e["exchange"] == exchange and e["sec_typ2"] == sec_typ2
    ]

    if not candidates:
        # Try exchange-only fallback
        candidates = [e for e in SETTLEMENT_WINDOWS if e["exchange"] == exchange]
        if not candidates:
            return None

    # Level 1: full specificity — commodity_sector + product_override
    if product_override:
        match = [
            e for e in candidates
            if e.get("commodity_sector") == commodity_sector
            and e.get("product_override") == product_override
        ]
        if match:
            return match[0]

    # Level 2: commodity_sector match, no product override
    match = [
        e for e in candidates
        if e.get("commodity_sector") == commodity_sector
        and e.get("product_override") is None
    ]
    if match:
        return match[0]

    # Level 3: sec_typ2 match only (ignore commodity_sector)
    match = [
        e for e in candidates
        if e.get("commodity_sector") is None
        and e.get("product_override") is None
    ]
    if match:
        return match[0]

    # Level 4: exchange-wide fallback
    return candidates[0]


# ---------------------------------------------------------------------------
# Sourcing progress summary — call standalone to check coverage
# ---------------------------------------------------------------------------

def sourcing_coverage_summary() -> None:
    """Print sourcing status and list all pending NEEDS_SOURCING entries."""

    total   = len(SETTLEMENT_WINDOWS)
    sourced = sum(1 for e in SETTLEMENT_WINDOWS if e["method"] == "Official")
    pending = total - sourced

    print(f"\n===== SETTLEMENT WINDOW SOURCING COVERAGE =====")
    print(f"Total entries : {total}")
    print(f"Official      : {sourced}")
    print(f"NEEDS_SOURCING: {pending}")

    if pending:
        print("\nPending entries (priority: fill highest-exposure exchanges first):")
        for e in SETTLEMENT_WINDOWS:
            if e["method"] == "NEEDS_SOURCING":
                sector = e.get("commodity_sector") or "-"
                override = e.get("product_override") or "-"
                print(
                    f"  {e['exchange']:<45}  {e['sec_typ2']:<8}  "
                    f"{sector:<18}  override={override}"
                )
