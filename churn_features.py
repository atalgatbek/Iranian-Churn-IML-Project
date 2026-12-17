"""Feature engineering from our Week 2/3 notebook, written as one function.

The Pipeline in model.joblib calls make_features() first, so the app can give
the model the raw values a user types (the same columns as in the CSV file).
"""
import numpy as np
import pandas as pd

# The 12 raw inputs the app asks for (Age is not used: it repeats Age Group).
RAW_COLUMNS = [
    "Call Failure", "Complains", "Subscription Length", "Charge Amount",
    "Seconds of Use", "Frequency of use", "Frequency of SMS",
    "Distinct Called Numbers", "Age Group", "Tariff Plan", "Status",
    "Customer Value",
]

# The 18 features the KNN model uses, in the same order as in the notebook.
FEATURES = [
    "Call Failure", "Complains", "Subscription Length", "Charge Amount",
    "Seconds of Use", "Frequency of use", "Distinct Called Numbers",
    "Tariff Plan", "Status", "Customer Value",
    "Age Group_2", "Age Group_3", "Age Group_4", "Age Group_5",
    "failure_rate", "no_calls", "new_customer", "sms_log",
]

# The 9 number features that StandardScaler scales (fit on the training set only).
NUM_FEATURES = [
    "Call Failure", "Subscription Length", "Charge Amount", "Seconds of Use",
    "Frequency of use", "Distinct Called Numbers", "Customer Value",
    "sms_log", "failure_rate",
]


def make_features(X):
    """Raw columns -> the 18 model features (same steps as the notebook)."""
    df = pd.DataFrame(X, columns=RAW_COLUMNS).copy()
    df = df.astype(float)

    # Tariff Plan 1/2 -> 0/1 (1 = contractual), Status 1/2 -> 0/1 (1 = non-active)
    df["Tariff Plan"] = df["Tariff Plan"] - 1
    df["Status"] = df["Status"] - 1

    # One-hot Age Group, drop_first=True (group 1 is the reference group)
    for g in [2, 3, 4, 5]:
        df[f"Age Group_{g}"] = (df["Age Group"] == g).astype(int)

    # New features
    df["failure_rate"] = df["Call Failure"] / df["Frequency of use"].replace(0, 1)
    df["no_calls"] = (df["Frequency of use"] == 0).astype(int)
    df["new_customer"] = (df["Subscription Length"] <= 12).astype(int)
    df["sms_log"] = np.log1p(df["Frequency of SMS"])

    return df[FEATURES]


def keep_feature_order(df):
    """ColumnTransformer puts the scaled columns first. This puts the columns
    back in the notebook order, so KNN breaks distance ties exactly as in the
    notebook (test F1 = 0.800, like in our report)."""
    return df[FEATURES]
