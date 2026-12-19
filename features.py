import numpy as np
import pandas as pd

PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURE_NAMES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"] + PAY_COLS + BILL_COLS + AMT_COLS


def add_features(df):
    """Clean odd category codes and add behaviour features. Row-wise only, so no leakage."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    limit = df["LIMIT_BAL"].replace(0, np.nan)
    df["util_latest"] = df["BILL_AMT1"] / limit                       # how much of the limit is used
    df["util_mean"] = df[BILL_COLS].mean(axis=1) / limit
    df["pay_ratio_latest"] = df["PAY_AMT1"] / (df["BILL_AMT2"].abs() + 1)   # paid vs previous bill
    df["pay_ratio_mean"] = df[AMT_COLS].sum(axis=1) / (df[BILL_COLS].clip(lower=0).sum(axis=1) + 1)
    df["months_late"] = (df[PAY_COLS] > 0).sum(axis=1)                # months with a delay
    df["max_delay"] = df[PAY_COLS].max(axis=1)
    df["delay_trend"] = df["PAY_0"] - df["PAY_6"]                     # getting worse or better
    df["bill_trend"] = (df["BILL_AMT1"] - df["BILL_AMT6"]) / limit
    return df.replace([np.inf, -np.inf], np.nan)
