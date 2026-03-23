# This module handles filtering of roll trades in the base dataset

## Import packages

import pandas as pd

## Function to remove roll trades based on case criteria

def remove_roll_trades(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove roll trades based on case criteria.
    """

    roll_condition_1 = (
        (df["SEC_CLASSIFICATION_CD"] == "COMMDFUT") &
        (df["SPECIAL_INSTRUCTIONS"].str.contains("ROLL", case=False, na=False))
    )

    roll_condition_2 = df["TRADE_TYPE"].isin(["ROLL", "CLOSE_FOR_ROLL"])

    initial_count = len(df)

    df_clean = df[~(roll_condition_1 | roll_condition_2)].copy()

    removed = initial_count - len(df_clean)

    print(f"\nRemoved {removed} roll trades.")

    return df_clean