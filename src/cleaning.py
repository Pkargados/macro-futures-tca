# This module handles data cleaning

## Import packages

import pandas as pd

## Functions for basic cleaing and validation of the extracted data

def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic type conversions and validation.
    """

    # Convert dates
    df["trade_dt"] = pd.to_datetime(df["trade_dt"])

    df["FIRST_EXECUTION"] = pd.to_datetime(
      df["FIRST_EXECUTION"],
      errors="coerce",
      format="mixed"
      )

    df["LAST_EXECUTION"] = pd.to_datetime(
      df["LAST_EXECUTION"],
      errors="coerce",
      format="mixed"
      )


    df["EXPIRATION_DT"] = pd.to_datetime(df["EXPIRATION_DT"])

    return df

def validate_base_data(df: pd.DataFrame):
    """
    Print key sanity checks.
    """

    print("===== DATA VALIDATION =====")
    print("Total rows:", len(df))

    print("\nMissing settlement prices:",
          df["settlement_price"].isna().sum())

    print("Missing FX rates:",
          df["EXCH_RT"].isna().sum())

    print("\nTrade directions:")
    print(df["TRAN_CODE"].value_counts())

    print("\nCurrencies:")
    print(df["TRADE_CURCY_CD"].unique())

def enforce_required_fields(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["settlement_price", "EXCH_RT"]

    for col in required_cols:
        missing = df[col].isna().sum()
        if missing > 0:
            raise ValueError(f"Missing {missing} values in required column: {col}")

    return df