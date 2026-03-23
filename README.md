# macro-futures-tca

Transaction cost analysis pipeline for macro futures execution. Quantifies slippage relative to daily settlement prices, decomposes execution cost by exchange, product type, and settlement window timing, and runs regression diagnostics at block level.

---

## What It Does

- **Slippage measurement** — weighted-average bps vs daily settlement benchmark across blocks, placements, and fills
- **Spread handling** — collapses calendar spread legs into synthetic rows using correct near/far price conventions; avoids double-counting exposure
- **Settlement window classification** — DST-aware local-time conversion against official exchange windows; four-bucket scheme (Pre-Window, Fully-In-Window, Crosses-Window, Post-Window)
- **Cost decomposition** — separates slippage, commission, and fees; identifies commission-dominant venues
- **Regression diagnostics** — OLS, WLS, and exchange fixed-effects models at block level; condition number monitoring; volatility proxy evaluation
- **Extended analyses** — CUSUM structural break test, bootstrap CIs by size decile, settlement reversal test (adverse selection vs momentum), calendar roll vs outright cost comparison

---

## Project Structure

```
src/
├── db_loader.py          # SQL joins + security master remaps
├── cleaning.py           # Validation and field enforcement
├── roll_filter.py        # Removes roll-pair transactions
├── slippage.py           # Row-level slippage and exposure calculation
├── spreads.py            # Spread collapse + unified dataset builder
├── aggregation.py        # Block-level aggregation + summary functions
├── analytics.py          # Regression models + D-extension analyses
├── settlement_window.py  # Window classification + timing regression
├── visualization.py      # Chart generation
├── reporting.py          # Markdown report generator
├── data_audit.py         # Data quality audit report
├── config.py             # Settlement window registry (53 entries, 19 exchanges)
├── utils.py              # Shared utilities
└── main.py               # Pipeline entry point

data/
├── raw/                  # SQLite database (not included)
└── processed/            # Intermediate outputs (not included)

reports/
├── pipeline_report.md    # Auto-generated on each run (not included)
├── data_audit_report.md  # Data quality report (not included)
└── figures/              # Chart outputs (not included)
```

---

## Data Model

The pipeline expects a SQLite database with five tables:

| Table | Role |
|---|---|
| `trade_archive` | One row per fill; primary execution record |
| `sec_table_details` | Contract metadata (CONTRACT_SIZE, PRICE_FCTR, SEC_TYP2); latest EFF_DT |
| `sec_table_prices` | Daily settlement price per (sec_id, trade_dt) |
| `exchange_rates` | FX rate per (currency, trade_dt); stored as local-per-USD |
| `spread_placements` | Spread leg linkage; SPREAD_LINK_ID IS NOT NULL = spread leg |

**Hierarchy:** `block_id` > `placement_id` > `ots_trn_id`

---

## Key Formulas

| Term | Formula |
|---|---|
| `exposure_usd` | `qty × (CONTRACT_SIZE / PRICE_FCTR) × trn_price ÷ EXCH_RT` |
| `slippage_price` (Buy) | `trn_price − settlement_price` |
| `slippage_price` (Sell) | `settlement_price − trn_price` |
| `slippage_bps` | `(slippage_usd / abs_settlement_exposure_usd) × 10,000` |
| `weighted_avg_bps` | `Σ slippage_usd / Σ abs_settlement_exposure_usd × 10,000` |

Positive slippage = adverse (paid above benchmark for buys; received below for sells).

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place database at data/raw/tra_case_study_database.db

# 3. Run pipeline
python -m src.main
```

Outputs written to `reports/pipeline_report.md` and `reports/figures/`.

---

## Dependencies

```
pandas >= 2.0
numpy >= 1.24
matplotlib >= 3.7
seaborn >= 0.12
statsmodels >= 0.14
scipy >= 1.10
```

---

## Design Decisions

- **Block-level analysis unit** — all regressions operate at block level (~4,000 obs.), not fill level (~30,000), to avoid OLS independence violations from correlated fills within a block
- **Spread collapse before aggregation** — legs netted first; block-level slippage reflects net spread cost rather than sum of two directional legs
- **Settlement windows from official documentation** — not inferred from price data; DST-aware via `zoneinfo.ZoneInfo`
- **bps denominator** — `abs_settlement_exposure_usd` (settlement-price basis) throughout; spread rows rescaled to avoid denominator distortion from small synthetic spread prices
- **Volatility proxy removed** — daily log-return of settlement prices is not meaningful intraday volatility; marginal R² < 0.0005 across all alternatives tested
